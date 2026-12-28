# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Opt-in causal simulation timeline and virtual placeholder buffer allocator.

This module provides two lightweight host-only tools for simulating multi-lane
schedules and buffer lifetimes without allocating physical device memory or
touching runtime dispatch hot paths:

- ``CausalTimeline`` schedules events in topological record order with
  earliest-start dependency/lane constraints, bubble accounting, critical-path
  reconstruction, exact two-lane overlap calculation, and JSON-serializable
  timing-profile export.
- ``VirtualPlaceholderAllocator`` hands out genuine ``simpler.buffer.Buffer``
  objects backed by deterministic aligned virtual addresses and monotonic
  ``CanonicalIdentity`` values, with capacity/ring-heap enforcement, coalescing
  free-list reuse, double-free rejection, and leak reporting.

``simpler.buffer`` is imported lazily inside ``VirtualPlaceholderAllocator`` so
importing ``simpler.causal_sim`` and using ``CausalTimeline`` requires neither
device libraries nor the ``_task_interface`` extension.
"""

from __future__ import annotations

import bisect
import copy
import importlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .buffer import Buffer, BufferDescriptor, CanonicalIdentity

__all__ = [
    "CausalEvent",
    "CausalTimeline",
    "VirtualPlaceholderAllocator",
]

_UINT64_LIMIT = 1 << 64

_DEVICE_BACKENDS = frozenset({"device_malloc", "vmm_window"})
_HOST_BACKENDS = frozenset({"fork_shm", "fork_cow"})
_SUPPORTED_BACKENDS = _DEVICE_BACKENDS | _HOST_BACKENDS | frozenset({"remote_sidecar"})
_SUPPORTED_ADDRESS_SPACES = frozenset({"device", "host"})
_SUPPORTED_ACCESS_MODES = frozenset({"read", "write", "readwrite"})


def _require_int(value: object, name: str, *, allow_zero: bool = False) -> int:
    """Validate that ``value`` is an exact non-bool integer within bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}, got {value}")
    return value


def _require_non_empty_str(value: object, name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty str, got {value!r}")
    return value


def _validate_placeholder_spec(address_space: str, backend_kind: str, access: str) -> None:
    """Validate the placeholder ``(address_space, backend_kind, access)`` contract."""
    if address_space not in _SUPPORTED_ADDRESS_SPACES:
        raise ValueError(f"address_space must be one of {sorted(_SUPPORTED_ADDRESS_SPACES)}, got {address_space!r}")
    if access not in _SUPPORTED_ACCESS_MODES:
        raise ValueError(f"access must be one of {sorted(_SUPPORTED_ACCESS_MODES)}, got {access!r}")
    if backend_kind not in _SUPPORTED_BACKENDS:
        raise ValueError(f"backend_kind must be one of {sorted(_SUPPORTED_BACKENDS)}, got {backend_kind!r}")
    if backend_kind in _DEVICE_BACKENDS and address_space != "device":
        raise ValueError(f"backend_kind {backend_kind!r} requires address_space='device', got {address_space!r}")
    if backend_kind in _HOST_BACKENDS and address_space != "host":
        raise ValueError(f"backend_kind {backend_kind!r} requires address_space='host', got {address_space!r}")
    if backend_kind == "fork_cow" and access != "read":
        raise ValueError(f"backend_kind 'fork_cow' requires access='read', got {access!r}")


def _validate_json_keys(value: Any) -> None:
    """Reject non-string mapping keys recursively before JSON serialization."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"metadata keys must be str, got {type(key).__name__}")
            _validate_json_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_keys(item)


def _snapshot_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and deep-snapshot JSON-serializable event metadata."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata must be a mapping or None, got {type(metadata).__name__}")
    raw = dict(metadata)
    _validate_json_keys(raw)
    return json.loads(json.dumps(raw, allow_nan=False, sort_keys=True))


@dataclass(frozen=True)
class _AllocationRecord:
    """Live placeholder allocation tracked by ``VirtualPlaceholderAllocator``."""

    identity: CanonicalIdentity
    base: int
    requested_size: int
    aligned_size: int
    tag: str
    ring_heap: bool
    buffer: Buffer
    descriptor: BufferDescriptor


class VirtualPlaceholderAllocator:
    """Deterministic virtual address allocator returning valid ``simpler.buffer.Buffer`` objects.

    Allocations consume no physical host or device memory and issue no ACL or
    driver calls. Addresses are rounded up to ``alignment`` and managed with a
    sorted, coalescing first-fit free list whose tail retracts whenever top
    blocks are freed.
    """

    def __init__(
        self,
        *,
        alignment: int = 512,
        base_address: int = 0x100000000,
        capacity_bytes: int | None = None,
        owner_instance_id: bytes | None = None,
        address_space: str = "device",
        backend_kind: str = "device_malloc",
        access: str = "readwrite",
        ring_heap_capacity_bytes: int | None = None,
    ) -> None:
        """Initialize the placeholder allocator and validate its configuration.

        Args:
            alignment: Power-of-two byte alignment for allocated ranges.
            base_address: Positive aligned starting virtual address.
            capacity_bytes: Optional upper bound on total live aligned bytes.
            owner_instance_id: Optional nonzero 8-byte owner nonce. When omitted,
                a fresh nonce is generated via ``mint_owner_instance_id()``.
            address_space: ``"device"`` or ``"host"``.
            backend_kind: One of ``"device_malloc"``, ``"vmm_window"``,
                ``"fork_shm"``, ``"fork_cow"``, or ``"remote_sidecar"``.
            access: ``"read"``, ``"write"``, or ``"readwrite"``.
            ring_heap_capacity_bytes: Optional upper bound on live aligned bytes
                allocated with ``ring_heap=True``.

        Raises:
            TypeError: If an integer or owner nonce argument has an invalid type.
            ValueError: If alignment, address range, capacity, nonce, or buffer
                descriptor parameters are invalid or incompatible.
        """
        align = _require_int(alignment, "alignment")
        if align & (align - 1) != 0:
            raise ValueError(f"alignment must be a power of two, got {align}")

        base = _require_int(base_address, "base_address")
        if base >= _UINT64_LIMIT:
            raise ValueError(f"base_address must fit in uint64, got {base:#x}")
        if base % align != 0:
            raise ValueError(f"base_address {base:#x} must be aligned to {align} bytes")

        cap: int | None = None
        if capacity_bytes is not None:
            cap = _require_int(capacity_bytes, "capacity_bytes")
            if base + cap > _UINT64_LIMIT:
                raise ValueError(f"base_address ({base:#x}) + capacity_bytes ({cap}) overflows uint64")

        ring_cap: int | None = None
        if ring_heap_capacity_bytes is not None:
            ring_cap = _require_int(ring_heap_capacity_bytes, "ring_heap_capacity_bytes")

        _validate_placeholder_spec(address_space, backend_kind, access)

        # Import lazily so causal_sim stays usable without _task_interface.
        buffer_mod = importlib.import_module(".buffer", __package__)
        nonce = buffer_mod.mint_owner_instance_id() if owner_instance_id is None else owner_instance_id
        self._id_allocator = buffer_mod.LocalEndpointBufferIdentityAllocator(nonce)
        self._buffer_cls = buffer_mod.Buffer

        address_space_map = {
            "device": buffer_mod.AddressSpace.DEVICE,
            "host": buffer_mod.AddressSpace.HOST,
        }
        backend_kind_map = {
            "device_malloc": buffer_mod.BackendKind.DEVICE_MALLOC,
            "vmm_window": buffer_mod.BackendKind.VMM_WINDOW,
            "fork_shm": buffer_mod.BackendKind.FORK_SHM,
            "fork_cow": buffer_mod.BackendKind.FORK_COW,
            "remote_sidecar": buffer_mod.BackendKind.REMOTE_SIDECAR,
        }
        access_map = {
            "read": buffer_mod.AccessMode.READ,
            "write": buffer_mod.AccessMode.WRITE,
            "readwrite": buffer_mod.AccessMode.READWRITE,
        }

        self._alignment = align
        self._base_address = base
        self._next_address = base
        self._capacity_bytes = cap
        self._ring_heap_capacity_bytes = ring_cap
        self._address_space = address_space_map[address_space]
        self._backend_kind = backend_kind_map[backend_kind]
        self._backend_kind_name = backend_kind
        self._access = access_map[access]

        # Disjoint, non-adjacent (start, size) intervals sorted by start address.
        self._free_starts: list[int] = []
        self._free_sizes: list[int] = []
        self._live: dict[CanonicalIdentity, _AllocationRecord] = {}
        self._live_bytes = 0
        self._peak_bytes = 0
        self._ring_heap_live_bytes = 0
        self._ring_heap_peak_bytes = 0
        self._total_allocations = 0
        self._total_frees = 0

    @property
    def alignment(self) -> int:
        """Byte alignment applied to every placeholder allocation."""
        return self._alignment

    @property
    def base_address(self) -> int:
        """Starting virtual address of the placeholder address space."""
        return self._base_address

    @property
    def high_water_address(self) -> int:
        """Current bump cursor beyond all live placeholder intervals."""
        return self._next_address

    @property
    def capacity_bytes(self) -> int | None:
        """Configured upper bound on live aligned bytes, or ``None``."""
        return self._capacity_bytes

    @property
    def ring_heap_capacity_bytes(self) -> int | None:
        """Configured upper bound on live aligned ring-heap bytes, or ``None``."""
        return self._ring_heap_capacity_bytes

    @property
    def live_bytes(self) -> int:
        """Current sum of aligned sizes across all live allocations."""
        return self._live_bytes

    @property
    def peak_bytes(self) -> int:
        """High-water mark of ``live_bytes``."""
        return self._peak_bytes

    @property
    def ring_heap_live_bytes(self) -> int:
        """Current sum of aligned sizes across live ring-heap allocations."""
        return self._ring_heap_live_bytes

    @property
    def ring_heap_peak_bytes(self) -> int:
        """High-water mark of ``ring_heap_live_bytes``."""
        return self._ring_heap_peak_bytes

    @property
    def total_allocations(self) -> int:
        """Total number of successful ``allocate()`` calls."""
        return self._total_allocations

    @property
    def total_frees(self) -> int:
        """Total number of successful ``free()`` calls."""
        return self._total_frees

    @property
    def live_allocations(self) -> int:
        """Number of currently live allocations."""
        return len(self._live)

    def _align_up(self, nbytes: int) -> int:
        mask = self._alignment - 1
        return (nbytes + mask) & ~mask

    def _reserve_address(self, aligned_size: int) -> int:
        """Reserve an aligned virtual interval from the free list or bump cursor."""
        for index, size in enumerate(self._free_sizes):
            if size >= aligned_size:
                addr = self._free_starts[index]
                if size == aligned_size:
                    del self._free_starts[index]
                    del self._free_sizes[index]
                else:
                    self._free_starts[index] = addr + aligned_size
                    self._free_sizes[index] = size - aligned_size
                return addr

        addr = self._next_address
        if addr + aligned_size > _UINT64_LIMIT:
            raise MemoryError(
                f"virtual placeholder address space exhausted: requested {aligned_size} bytes at {addr:#x}"
            )
        self._next_address = addr + aligned_size
        return addr

    def _release_address(self, start: int, size: int) -> None:
        """Return an aligned interval to the free list, coalescing neighbors."""
        idx = bisect.bisect_left(self._free_starts, start)

        # Merge with the preceding interval if adjacent.
        if idx > 0:
            prev_start = self._free_starts[idx - 1]
            prev_size = self._free_sizes[idx - 1]
            if prev_start + prev_size == start:
                idx -= 1
                start = prev_start
                size += prev_size
                self._free_sizes[idx] = size
            else:
                self._free_starts.insert(idx, start)
                self._free_sizes.insert(idx, size)
        else:
            self._free_starts.insert(idx, start)
            self._free_sizes.insert(idx, size)

        # Merge with the following interval if adjacent.
        if idx + 1 < len(self._free_starts) and start + size == self._free_starts[idx + 1]:
            size += self._free_sizes[idx + 1]
            self._free_sizes[idx] = size
            del self._free_starts[idx + 1]
            del self._free_sizes[idx + 1]

        # Retract the bump cursor if the freed block touches the high-water mark.
        if start + size == self._next_address:
            self._next_address = start
            del self._free_starts[idx]
            del self._free_sizes[idx]

    def allocate(self, nbytes: int, *, tag: str = "", ring_heap: bool = False) -> Buffer:
        """Allocate a virtual placeholder ``Buffer`` without touching physical memory.

        Args:
            nbytes: Requested positive logical size in bytes.
            tag: Optional label recorded for leak diagnostics.
            ring_heap: Whether to charge this allocation against
                ``ring_heap_capacity_bytes`` and ring-heap usage statistics.

        Returns:
            A ``simpler.buffer.Buffer`` with a unique monotonic
            ``CanonicalIdentity`` and a valid wire descriptor.

        Raises:
            TypeError: If ``nbytes``, ``tag``, or ``ring_heap`` has an invalid type.
            ValueError: If ``nbytes`` is not positive.
            MemoryError: If total capacity, ring-heap capacity, or uint64 address
                space would be exceeded.
        """
        raw_size = _require_int(nbytes, "nbytes")
        if not isinstance(tag, str):
            raise TypeError(f"tag must be a str, got {type(tag).__name__}")
        if not isinstance(ring_heap, bool):
            raise TypeError(f"ring_heap must be a bool, got {type(ring_heap).__name__}")

        aligned_size = self._align_up(raw_size)
        if self._capacity_bytes is not None and self._live_bytes + aligned_size > self._capacity_bytes:
            raise MemoryError(
                f"virtual placeholder capacity exceeded: requested {aligned_size} bytes "
                f"(raw {raw_size}), live {self._live_bytes}, capacity {self._capacity_bytes}"
            )
        if (
            ring_heap
            and self._ring_heap_capacity_bytes is not None
            and self._ring_heap_live_bytes + aligned_size > self._ring_heap_capacity_bytes
        ):
            raise MemoryError(
                f"virtual placeholder ring-heap capacity exceeded: requested {aligned_size} bytes "
                f"(raw {raw_size}), ring_heap_live {self._ring_heap_live_bytes}, "
                f"ring_heap_capacity {self._ring_heap_capacity_bytes}"
            )

        base = self._reserve_address(aligned_size)
        try:
            identity = self._id_allocator.burn_identity()
            body = b"" if self._backend_kind_name == "remote_sidecar" else base.to_bytes(8, "little")
            buffer = self._buffer_cls(
                identity=identity,
                address_space=self._address_space,
                access=self._access,
                backend_kind=self._backend_kind,
                nbytes=raw_size,
                body=body,
                shm=None,
                base=base,
            )
            descriptor = buffer.to_descriptor()
        except BaseException:
            self._release_address(base, aligned_size)
            raise

        self._live[identity] = _AllocationRecord(
            identity=identity,
            base=base,
            requested_size=raw_size,
            aligned_size=aligned_size,
            tag=tag,
            ring_heap=ring_heap,
            buffer=buffer,
            descriptor=descriptor,
        )
        self._live_bytes += aligned_size
        self._peak_bytes = max(self._peak_bytes, self._live_bytes)
        if ring_heap:
            self._ring_heap_live_bytes += aligned_size
            self._ring_heap_peak_bytes = max(self._ring_heap_peak_bytes, self._ring_heap_live_bytes)
        self._total_allocations += 1
        return buffer

    def free(self, buffer: Buffer) -> None:
        """Release a live placeholder buffer allocated by this allocator.

        Marks ``buffer.closed = True`` and returns its aligned virtual address
        range to the coalescing free list.

        Args:
            buffer: The live ``Buffer`` handle returned by ``allocate()``.

        Raises:
            TypeError: If ``buffer`` is not a ``simpler.buffer.Buffer``.
            ValueError: If ``buffer`` is unknown, belongs to another allocator,
                was already freed, or no longer matches the recorded allocation.
        """
        if not isinstance(buffer, self._buffer_cls):
            raise TypeError(f"free() expects a simpler.buffer.Buffer, got {type(buffer).__name__}")
        record = self._live.get(buffer.identity)
        if record is None:
            if bytes(buffer.identity.owner_instance_id) == self._id_allocator.owner_instance_id:
                raise ValueError(f"placeholder buffer {buffer.identity} was already freed or is not live")
            raise ValueError(f"placeholder buffer {buffer.identity} does not belong to this allocator")
        if (
            buffer is not record.buffer
            or buffer.base != record.base
            or buffer.nbytes != record.requested_size
            or buffer.closed
        ):
            raise ValueError(f"placeholder buffer {buffer.identity} does not match its live allocation record")
        try:
            current_descriptor = buffer.to_descriptor()
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"placeholder buffer {buffer.identity} descriptor no longer validates against its allocation record"
            ) from exc
        if current_descriptor != record.descriptor:
            raise ValueError(
                f"placeholder buffer {buffer.identity} descriptor does not match its live allocation record"
            )

        del self._live[buffer.identity]
        buffer.closed = True
        self._live_bytes -= record.aligned_size
        if record.ring_heap:
            self._ring_heap_live_bytes -= record.aligned_size
        self._total_frees += 1
        self._release_address(record.base, record.aligned_size)

    def snapshot(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable accounting summary."""
        return {
            "alignment": self._alignment,
            "capacity_bytes": self._capacity_bytes,
            "ring_heap_capacity_bytes": self._ring_heap_capacity_bytes,
            "live_bytes": self._live_bytes,
            "peak_bytes": self._peak_bytes,
            "ring_heap_live_bytes": self._ring_heap_live_bytes,
            "ring_heap_peak_bytes": self._ring_heap_peak_bytes,
            "total_allocations": self._total_allocations,
            "total_frees": self._total_frees,
            "live_allocations": len(self._live),
            "leaked_tags": sorted(record.tag for record in self._live.values()),
        }


@dataclass(frozen=True)
class CausalEvent:
    """One scheduled event recorded on a ``CausalTimeline``."""

    task_id: str
    name: str
    lane: str
    start_ns: int
    end_ns: int
    duration_ns: int
    wait_ns: int
    depends_on: tuple[str, ...]
    critical_predecessor: str | None
    phase: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable representation of this event."""
        return {
            "task_id": self.task_id,
            "name": self.name,
            "lane": self.lane,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "duration_ns": self.duration_ns,
            "wait_ns": self.wait_ns,
            "depends_on": list(self.depends_on),
            "critical_predecessor": self.critical_predecessor,
            "phase": self.phase,
            "metadata": copy.deepcopy(self.metadata),
        }


def _merged_busy_intervals(events: Sequence[CausalEvent]) -> list[tuple[int, int]]:
    """Return sorted, merged positive-duration ``(start_ns, end_ns)`` intervals."""
    intervals = sorted((event.start_ns, event.end_ns) for event in events if event.duration_ns > 0)
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            prev_start, prev_end = merged[-1]
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


class CausalTimeline:
    """Earliest-start multi-lane causal DAG timeline.

    Events are recorded in topological order. Each event starts at
    ``max(lane_ready, max_dep_end)``, records any idle wait introduced on its
    lane by cross-lane dependencies, and remembers the predecessor that
    determined its start time for O(path) critical-path reconstruction.
    """

    def __init__(self) -> None:
        """Create an empty timeline."""
        self._events: list[CausalEvent] = []
        self._event_by_id: dict[str, CausalEvent] = {}
        self._events_by_lane: dict[str, list[CausalEvent]] = {}
        self._lane_end: dict[str, int] = {}
        self._lane_last: dict[str, str] = {}
        self._now_ns = 0
        self._next_seq = 0

    @property
    def now_ns(self) -> int:
        """Maximum ``end_ns`` across recorded events, or ``0`` when empty."""
        return self._now_ns

    @property
    def events(self) -> tuple[CausalEvent, ...]:
        """Recorded events in topological insertion order."""
        return tuple(self._events)

    def _preview_task_id(self, task_id: str | None) -> tuple[str, int]:
        if task_id is not None:
            resolved = _require_non_empty_str(task_id, "task_id")
            if resolved in self._event_by_id:
                raise ValueError(f"duplicate task_id {resolved!r}")
            return resolved, self._next_seq
        seq = self._next_seq
        while True:
            candidate = f"t{seq}"
            seq += 1
            if candidate not in self._event_by_id:
                return candidate, seq

    def _resolve_dependencies(self, depends_on: Sequence[str], task_id: str) -> tuple[str, ...]:
        if isinstance(depends_on, (str, bytes)):
            raise TypeError("depends_on must be a sequence of task_id strings, not a bare str or bytes")
        deps: list[str] = []
        seen: set[str] = set()
        for dep in depends_on:
            if not isinstance(dep, str) or dep not in self._event_by_id:
                raise ValueError(f"unknown dependency task_id {dep!r} for task {task_id!r}")
            if dep not in seen:
                seen.add(dep)
                deps.append(dep)
        return tuple(deps)

    def record(
        self,
        name: str,
        *,
        lane: str,
        duration_ns: int,
        depends_on: Sequence[str] = (),
        task_id: str | None = None,
        phase: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Schedule and append one causal event.

        Args:
            name: Non-empty event name.
            lane: Non-empty execution lane identifier.
            duration_ns: Non-negative event duration in nanoseconds.
            depends_on: Task IDs of already-recorded prerequisite events.
            task_id: Optional explicit unique task ID. When omitted, a
                deterministic sequential ID (``"t0"``, ``"t1"``, ...) is used.
            phase: Optional phase label used when summarizing exported profiles.
            metadata: Optional mapping copied into the recorded event.

        Returns:
            The assigned ``task_id``.

        Raises:
            TypeError: If ``duration_ns``, ``depends_on``, ``phase``, or
                ``metadata`` has an invalid type.
            ValueError: If ``name``, ``lane``, or ``task_id`` is empty,
                ``duration_ns`` is negative, ``task_id`` duplicates an existing
                event, or any dependency is not already recorded.
        """
        event_name = _require_non_empty_str(name, "name")
        lane_name = _require_non_empty_str(lane, "lane")
        dur_ns = _require_int(duration_ns, "duration_ns", allow_zero=True)
        if not isinstance(phase, str):
            raise TypeError(f"phase must be a str, got {type(phase).__name__}")
        metadata_snapshot = _snapshot_metadata(metadata)

        resolved_id, next_seq = self._preview_task_id(task_id)
        deps = self._resolve_dependencies(depends_on, resolved_id)

        lane_ready = self._lane_end.get(lane_name, 0)
        lane_prev = self._lane_last.get(lane_name)

        dep_ready = 0
        dep_pred: str | None = None
        for dep in deps:
            dep_end = self._event_by_id[dep].end_ns
            if dep_end > dep_ready or (dep_end == dep_ready and dep_pred is None):
                dep_ready = dep_end
                dep_pred = dep

        start_ns = max(lane_ready, dep_ready)
        wait_ns = start_ns - lane_ready
        if dep_ready >= lane_ready and dep_ready > 0:
            critical_predecessor = dep_pred
        elif lane_ready > 0:
            critical_predecessor = lane_prev
        else:
            critical_predecessor = None
        end_ns = start_ns + dur_ns

        event = CausalEvent(
            task_id=resolved_id,
            name=event_name,
            lane=lane_name,
            start_ns=start_ns,
            end_ns=end_ns,
            duration_ns=dur_ns,
            wait_ns=wait_ns,
            depends_on=deps,
            critical_predecessor=critical_predecessor,
            phase=phase,
            metadata=metadata_snapshot,
        )
        self._next_seq = next_seq
        self._events.append(event)
        self._event_by_id[resolved_id] = event
        self._events_by_lane.setdefault(lane_name, []).append(event)
        self._lane_end[lane_name] = end_ns
        self._lane_last[lane_name] = resolved_id
        self._now_ns = max(self._now_ns, end_ns)
        return resolved_id

    def critical_path(self) -> tuple[str, ...]:
        """Return task IDs along the critical path from root to makespan."""
        if not self._events:
            return ()
        current: CausalEvent | None = max(self._events, key=lambda event: event.end_ns)
        path: list[str] = []
        while current is not None:
            path.append(current.task_id)
            pred_id = current.critical_predecessor
            current = self._event_by_id[pred_id] if pred_id is not None else None
        path.reverse()
        return tuple(path)

    def lane_summary(self) -> dict[str, dict[str, int | float]]:
        """Return per-lane timing and utilization statistics sorted by lane name."""
        makespan = self._now_ns
        summary: dict[str, dict[str, int | float]] = {}
        for lane in sorted(self._events_by_lane):
            lane_events = self._events_by_lane[lane]
            busy_ns = sum(event.duration_ns for event in lane_events)
            wait_ns = sum(event.wait_ns for event in lane_events)
            first_start = min(event.start_ns for event in lane_events)
            last_end = max(event.end_ns for event in lane_events)
            summary[lane] = {
                "busy_ns": busy_ns,
                "wait_ns": wait_ns,
                "span_ns": last_end - first_start,
                "utilization": (busy_ns / makespan) if makespan > 0 else 0.0,
                "task_count": len(lane_events),
            }
        return summary

    def overlap_ns(self, lane_a: str, lane_b: str) -> int:
        """Compute exact busy-interval overlap in nanoseconds between two lanes."""
        events_a = self._events_by_lane.get(lane_a)
        events_b = self._events_by_lane.get(lane_b)
        if not events_a or not events_b:
            return 0
        intervals_a = _merged_busy_intervals(events_a)
        intervals_b = _merged_busy_intervals(events_b)
        i = 0
        j = 0
        overlap = 0
        while i < len(intervals_a) and j < len(intervals_b):
            start_a, end_a = intervals_a[i]
            start_b, end_b = intervals_b[j]
            lo = max(start_a, start_b)
            hi = min(end_a, end_b)
            if hi > lo:
                overlap += hi - lo
            if end_a < end_b:
                i += 1
            else:
                j += 1
        return overlap

    def _phase_summary(self) -> dict[str, dict[str, int]]:
        grouped: dict[str, list[CausalEvent]] = {}
        for event in self._events:
            if event.phase:
                grouped.setdefault(event.phase, []).append(event)
        phases: dict[str, dict[str, int]] = {}
        for phase in sorted(grouped):
            phase_events = grouped[phase]
            start_ns = min(event.start_ns for event in phase_events)
            end_ns = max(event.end_ns for event in phase_events)
            phases[phase] = {
                "task_count": len(phase_events),
                "start_ns": start_ns,
                "end_ns": end_ns,
                "makespan_ns": end_ns - start_ns,
                "busy_ns": sum(event.duration_ns for event in phase_events),
            }
        return phases

    def export_timing_profile(
        self,
        *,
        allocator: VirtualPlaceholderAllocator | None = None,
        step_name: str = "",
    ) -> dict[str, Any]:
        """Export a deterministic JSON-serializable timing profile.

        Args:
            allocator: Optional ``VirtualPlaceholderAllocator`` whose
                ``snapshot()`` is embedded under ``"allocator"``.
            step_name: Optional label for the profiled step.

        Returns:
            A JSON-serializable dictionary summarizing makespan, critical path,
            lanes, phases, events, and optional allocator statistics.
        """
        if not isinstance(step_name, str):
            raise TypeError(f"step_name must be a str, got {type(step_name).__name__}")
        return {
            "schema_version": 1,
            "step_name": step_name,
            "makespan_ns": self._now_ns,
            "total_busy_ns": sum(event.duration_ns for event in self._events),
            "total_wait_ns": sum(event.wait_ns for event in self._events),
            "critical_path": list(self.critical_path()),
            "lanes": self.lane_summary(),
            "phases": self._phase_summary(),
            "events": [event.to_dict() for event in self._events],
            "allocator": allocator.snapshot() if allocator is not None else None,
        }

    def reset(self) -> None:
        """Clear all recorded events and lane state."""
        self._events.clear()
        self._event_by_id.clear()
        self._events_by_lane.clear()
        self._lane_end.clear()
        self._lane_last.clear()
        self._now_ns = 0
        self._next_seq = 0
