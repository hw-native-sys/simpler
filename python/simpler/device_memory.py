# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Memory operations for a selected chip on an initialized Worker."""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .wse_logical_address import l2_address

if TYPE_CHECKING:
    from .buffer import Buffer, CanonicalIdentity, FixedMemoryAddress
    from .task_interface import CallConfig, ChipCallable, TaskArgs
    from .worker import Worker


@dataclass(frozen=True)
class _FixedPlacement:
    core: int
    window: FixedMemoryAddress
    offset: int
    nbytes: int
    reserved: int


@dataclass
class _RunLocalMemory:
    """Temporary fixed allocations owned by one direct chip submission."""

    worker: Worker
    blocks: list[FixedMemoryAddress] = field(default_factory=list)
    on_success: Callable[[], None] | None = None
    # Spans of unallocated window views already in this submission's arguments.
    external_ranges: dict[CanonicalIdentity, list[tuple[int, int]]] = field(default_factory=dict)

    def alloc_local(self, cores, *, shape, dtype):
        return self.worker._alloc_fixed_local(0, cores, None, shape, dtype, owner=self)


@dataclass(frozen=True)
class _LocalProgram:
    """Backend lowering for a chip program with per-invocation local storage."""

    chip: ChipCallable
    bind: Callable[[_RunLocalMemory, TaskArgs, CallConfig], TaskArgs]


@dataclass(frozen=True)
class DynamicDeviceMemory:
    """Allocate and free caller-owned device buffers on one logical chip."""

    _worker: Worker
    _worker_id: int

    def malloc(self, nbytes: int, *, exportable: bool = False) -> Buffer:
        """Allocate a nonnegative byte count. Exportable storage requires a supporting onboard platform."""
        return self._worker._malloc_device_buffer(self._worker_id, nbytes, exportable=exportable)

    def free(self, handle: Buffer) -> None:
        """Release a buffer on its owning chip after its users and export leases retire.

        If VMM cleanup fails, retry with the same buffer or close the Worker.
        """
        self._worker._free_device_buffer(handle, self._worker_id)


@dataclass(frozen=True)
class FixedDeviceMemory:
    """Borrow initialized device windows whose backing is owned by the Worker."""

    _worker: Worker
    _worker_id: int

    @property
    def worker_id(self) -> int:
        """Logical chip selector on the owning Worker, not a native dispatch slot."""
        return self._worker._next_level_id(self._worker_id)

    @property
    def device_id(self) -> int:
        """Physical Device selected by this chip, independent of its logical ID."""
        return self._worker._fixed_memory_source_device(self._worker_id, -1)

    def local_allocations(self) -> dict[CanonicalIdentity, tuple[FixedMemoryAddress, CanonicalIdentity, int, int]]:
        """Snapshot local SRAM by identity: address, window identity, byte offset and reserved bytes.

        Includes alignment padding in the reservation. The snapshot does not pin allocations.
        """
        from .buffer import FixedMemoryAddress  # noqa: PLC0415

        worker = self._worker
        source = self.device_id
        with worker._fixed_memory_lock:
            origins = {
                window.identity: worker._fixed_global_windows.get((source, core))
                for (device, core), window in worker._fixed_sram_windows.items()
                if device == source
            }
            snapshot = {}
            for key, (buffer, origin, offset, size) in worker._fixed_allocations.items():
                if origin not in origins:
                    continue
                # The allocation buffer already includes the native offset; only the logical base needs it.
                base = origins[origin]
                address = FixedMemoryAddress(buffer, _global_base=None if base is None else base + offset)
                snapshot[key] = (address, origin, offset, size)
            return snapshot

    def largest_local_block(self, coreid: int) -> int:
        """Largest aligned byte count currently available to alloc_local, including input reservations."""
        window = self.get_base_addr(coreid=coreid)
        with self._worker._fixed_memory_lock:
            occupied = self._worker._fixed_intervals(window)
        cursor = largest = 0
        for start, end in occupied:
            largest = max(largest, start - cursor)
            cursor = (max(cursor, end) + 127) // 128 * 128
        return max(largest, window.nbytes - cursor) // 128 * 128

    def get_base_addr(
        self, memory: str | None = None, *, coreid: int | None = None, deviceid: int | None = None
    ) -> FixedMemoryAddress:
        """Return the global window or the local application window for coreid."""
        return self._worker._get_fixed_memory_address(self._worker_id, memory, coreid, deviceid)

    def get_global_addr(
        self, memory: str | None = None, *, coreid: int | None = None, deviceid: int | None = None
    ) -> int:
        """Return the group's WSE logical region base without mapping foreign business memory."""
        return self._worker._get_fixed_global_address(self._worker_id, memory, coreid, deviceid)

    def get_l2_addr(self, memory: str | None = None, *, coreid: int | None = None, deviceid: int | None = None) -> int:
        """Return the selected Device's WSE logical region base for URMA operands.

        Both local and remote URMA operands use their owning Device's logical
        addresses. The Device ID selects a directory entry; a remote operand
        additionally requires its group rank. This is an address lookup, not a
        mapping or allocation of remote memory.
        """
        return l2_address(self.get_global_addr(memory, coreid=coreid, deviceid=deviceid))

    def urma_alloc(
        self, memory: str, *, shape, dtype, coreid: int | None = None, offset: int | None = None
    ) -> FixedMemoryAddress:
        """Select ordinary application storage on this Device for URMA.

        SRAM (memory="local") requires coreid and allocates through alloc_local().
        GM (memory="global") requires an explicit byte offset and returns a
        validated ordinary fixed-window view, not a new allocation or a reservation.
        The application plans non-overlapping GM ranges and drains their users before
        reuse. Use the returned handle's l2_addr for local or remote URMA operands;
        the remote owner is selected by group rank. Ordinary Tensor access still
        uses the native address. The owning region must have a WSE logical address
        before any storage is selected or allocated. Batcher GM availability is
        independent of this check and is never exposed by this API.
        """
        if memory == "local":
            if coreid is None or offset is not None:
                raise ValueError("SRAM requires coreid and no offset")
            # A native window can exist without a logical directory entry.
            # Reject before publishing an ordinary allocation that URMA cannot use.
            self.get_l2_addr(memory="local", coreid=coreid)
            (address,) = self.alloc_local([coreid], shape=shape, dtype=dtype)
            return address
        if memory != "global" or coreid is not None or offset is None:
            raise ValueError('specify memory="global" with offset, or memory="local" with coreid')
        if isinstance(offset, bool):
            raise ValueError("GM byte offset must be an integer, not bool")
        shape = tuple(shape)
        if not shape or any(isinstance(size, bool) or operator.index(size) <= 0 for size in shape):
            raise ValueError("GM view requires a nonempty positive Tensor shape")
        offset = operator.index(offset)
        self.get_l2_addr(memory="global")
        address = self.get_base_addr(memory="global") + offset
        # Use exactly the ordinary Tensor view checks for dtype, byte alignment
        # and extent. No new storage identity is published.
        address.tensor(shape, dtype)
        return address

    def urma_free(self, address: FixedMemoryAddress) -> None:
        """Free SRAM via free_local(); GM view release is a checked no-op, not a fence.

        GM backing and identity remain live. The application must drain all
        communicating users before reusing its explicitly placed GM range.
        """
        if not self._worker._release_urma_gm_view(self._worker_id, address):
            self.free_local((address,))

    def alloc_local(self, cores, *, shape, dtype, deviceid: int | None = None) -> tuple[FixedMemoryAddress, ...]:
        """Reserve one aligned, bounded application allocation per Core, atomically.

        The addresses share the source Device's allocation records across views.
        No upload, initialization or task submission occurs here.
        """
        return self._worker._alloc_fixed_local(self._worker_id, cores, deviceid, shape, dtype)

    def free_local(self, addresses) -> None:
        """Revoke complete allocations after every referencing run has retired."""
        self._worker._free_fixed_local(self._worker_id, addresses)

    def bind_input(self, tensor, *, shape, dtype, strides=None):
        """Validate an existing native Tensor and protect its live range without copying."""
        shape = tuple(shape)
        if not shape or any(size <= 0 for size in shape):
            raise ValueError("input shape must be positive")
        if strides is None:
            contiguous, stride = [], 1
            for size in reversed(shape):
                contiguous.append(stride)
                stride *= size
            strides = tuple(reversed(contiguous))
        return self._worker._bind_fixed_input(self._worker_id, tensor, shape, dtype, tuple(strides))


def _fixed_window_request(memory: str | None, coreid: int | None, deviceid: int | None) -> tuple[str, int, int]:
    if memory is None:
        memory = "local" if coreid is not None else "global"
    if memory == "local" and coreid is not None:
        core = operator.index(coreid)
        if isinstance(coreid, bool) or not 0 <= core < 1 << 31:
            raise ValueError("local memory requires a non-negative Core ID")
    elif memory == "global" and coreid is None:
        core = -1
    else:
        raise ValueError('specify memory="local" with coreid, or memory="global" without coreid')
    device = -1 if deviceid is None else operator.index(deviceid)
    if isinstance(deviceid, bool) or device < -1 or device >= 1 << 31 or (deviceid is not None and device < 0):
        raise ValueError("deviceid must be a non-negative physical Device ID")
    return memory, core, device
