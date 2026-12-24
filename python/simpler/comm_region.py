# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private region materialization helpers."""

from __future__ import annotations

import ctypes
import itertools
import threading
from _thread import LockType
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any

from _task_interface import (  # pyright: ignore[reportMissingImports]
    AccessMode,
    BufferDescriptor,
    _host_vmm_copy_from,
    _host_vmm_copy_to,
    _region_counter_notify,
    _region_counter_test,
    _region_counter_wait,
    _worker_host_mapped_region_bind_device,
    _worker_host_mapped_region_close,
    _worker_host_mapped_region_close_owner,
    _worker_host_mapped_region_mapped_base,
)

from .buffer import AddressSpace, BackendKind, Buffer
from .comm_endpoints import (
    DEVICE_AICPU,
    HOST_CPU,
    AdapterKind,
    AdapterProfile,
    AttachmentRole,
    BackendPlan,
    EndpointDeploymentKind,
    EndpointRecord,
    EndpointRegistry,
    EndpointResolveError,
    EndpointResolveReason,
    MemberAttachmentPlan,
    RegionLayoutSpec,
    RegionPartPlan,
    RegionTopologyKind,
    SingleOwnerPlan,
    UnsupportedRegionPlan,
    parse_endpoint_path,
)
from .comm_endpoints import (
    RegionPartKind as PlannedRegionPartKind,
)
from .comm_provider import (
    ProviderRegionDrainUnconfirmed,
    ProviderReleaseResult,
    ProviderReleaseStatus,
    RegionAllocationError,
    RegionAllocationResult,
    RegionAllocationSpec,
    RegionControlError,
    RegionControlErrorKind,
    RegionPartAllocationSpec,
    RegionPartKind,
    RegionPartLocalView,
    _align_up,
    _posix_token_from_descriptor,
    _vmm_shareable_facts,
    validate_independent_local_views,
)
from .comm_provider_control import (
    ALLOCATE_REPLY_BYTES,
    ALLOCATE_REQUEST_HARD_CEILING,
    DelegatedAllocateReply,
    DelegatedAllocateReplyTag,
    DelegatedAllocateRequest,
    encode_request,
    parse_reply,
)

_COUNTER_BASE_ALIGNMENT = 64


class _RegionPartAttachment:
    def __init__(self, part: RegionPartKind, descriptor: BufferDescriptor, native_lease: Any) -> None:
        self.part = RegionPartKind(part)
        self.descriptor = descriptor
        self.native_lease = native_lease
        self.import_owner: str | None = None
        self._closed = False

    @property
    def identity(self):
        return self.descriptor.identity

    def close(self) -> None:
        if self._closed:
            return
        if self.native_lease is None and self.import_owner is not None:
            _worker_host_mapped_region_close_owner(self.import_owner)
        else:
            _close_native_lease(self.native_lease)
        self._closed = True


_GENERATION_COUNTER = itertools.count(1)
_MAX_SIGNED_CHRONO_TIMEOUT_NS = 2**63 - 1
_WAIT_STATUS_TIMEOUT = -1
_WAIT_ERROR_SIGNAL_TIMEOUT = 7
_UINT64_MAX = (1 << 64) - 1
_SESSION_INSTANCE_ID_BYTES = 8


class NotifyOp(IntEnum):
    Set = 0
    Add = 1


class WaitCmp(IntEnum):
    EQ = 0
    NE = 1
    GT = 2
    GE = 3
    LT = 4
    LE = 5


@dataclass(frozen=True)
class SignalTestResult:
    matched: bool
    observed: int


@dataclass(frozen=True)
class RegionPartSpan:
    offset: int
    nbytes: int

    def validate_range(self, offset: int, nbytes: int, label: str) -> None:
        offset = int(offset)
        nbytes = int(nbytes)
        if offset < 0 or nbytes <= 0:
            raise ValueError(f"{label} offset must be non-negative and nbytes must be positive")
        if offset + nbytes > int(self.nbytes):
            raise ValueError(f"{label} range [{offset}, {offset + nbytes}) exceeds part size {int(self.nbytes)}")


class _PinnedBuffer:
    def __init__(self, obj: Any, *, writable: bool = False) -> None:
        self._keepalive: Any = obj
        if isinstance(obj, Buffer):
            if obj.address_space != AddressSpace.HOST:
                raise ValueError("region payload buffer must be host storage, not device storage")
            self.addr = int(obj.base)
            self.nbytes = int(obj.nbytes)
            return

        try:
            view = memoryview(obj)
        except TypeError as exc:
            raise ValueError("region payload buffer must be a contiguous host-accessible byte span") from exc
        if not view.c_contiguous:
            raise ValueError("region payload buffer must be contiguous")
        try:
            byte_view = view if view.itemsize == 1 and view.format in {"B", "b", "c"} else view.cast("B")
        except (TypeError, ValueError) as exc:
            raise ValueError("region payload buffer must be viewable as bytes") from exc
        if writable and byte_view.readonly:
            raise ValueError("region payload read destination must be writable")
        self.nbytes = int(byte_view.nbytes)
        if byte_view.readonly:
            staging = ctypes.create_string_buffer(byte_view.tobytes())
            self._keepalive = staging
            self.addr = ctypes.addressof(staging)
            return
        exported = ctypes.c_char.from_buffer(byte_view)
        self._keepalive = (byte_view, exported)
        self.addr = ctypes.addressof(exported)

    def close(self) -> None:
        self._keepalive = None

    def __enter__(self) -> _PinnedBuffer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class HostVmmCopyAccess:
    def __init__(self, handle: Any) -> None:
        self._handle = handle

    @classmethod
    def from_mapping(cls, mapping: Any) -> HostVmmCopyAccess:
        if isinstance(mapping, _RegionPartAttachment):
            mapping = mapping.native_lease
        return cls(getattr(mapping, "handle", mapping))

    @property
    def handle(self) -> Any:
        return self._handle

    def write_bytes(self, span: RegionPartSpan, offset: int, host_ptr: int, nbytes: int) -> None:
        span.validate_range(offset, nbytes, "region byte write")
        _host_vmm_copy_to(int(self._handle), int(span.offset) + int(offset), int(host_ptr), int(nbytes))

    def read_bytes(self, span: RegionPartSpan, offset: int, host_ptr: int, nbytes: int) -> None:
        span.validate_range(offset, nbytes, "region byte read")
        _host_vmm_copy_from(int(self._handle), int(span.offset) + int(offset), int(host_ptr), int(nbytes))


class PayloadPart:
    def __init__(self, span: RegionPartSpan, access: Any) -> None:
        self._span = span
        self._access = access

    @property
    def span(self) -> RegionPartSpan:
        return self._span

    def write(
        self,
        offset: int,
        host_buffer: Any,
        nbytes: int | None = None,
        *,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._copy(offset, host_buffer, nbytes, read=False, on_error=on_error)

    def read(
        self,
        offset: int,
        host_buffer: Any,
        nbytes: int | None = None,
        *,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._copy(offset, host_buffer, nbytes, read=True, on_error=on_error)

    def _copy(
        self,
        offset: int,
        host_buffer: Any,
        nbytes: int | None,
        *,
        read: bool,
        on_error: Callable[[Exception], None] | None,
    ) -> None:
        with _PinnedBuffer(host_buffer, writable=read) as pinned:
            offset = int(offset)
            size = pinned.nbytes if nbytes is None else int(nbytes)
            self._validate_payload_range(offset, size, pinned.nbytes)
            copy = self._access.read_bytes if read else self._access.write_bytes
            try:
                copy(self._span, offset, pinned.addr, size)
            except Exception as exc:
                if on_error is not None:
                    on_error(exc)
                raise

    def _validate_payload_range(self, offset: int, nbytes: int, buffer_nbytes: int) -> None:
        if int(nbytes) > int(buffer_nbytes):
            raise ValueError(f"region payload nbytes={int(nbytes)} exceeds host buffer size {int(buffer_nbytes)}")
        self._span.validate_range(offset, nbytes, "region payload")


class CounterPart:
    def __init__(self, span: RegionPartSpan, access: Any, handle: Any | None = None) -> None:
        self._span = span
        self._access = access
        resolved_handle = getattr(access, "handle", handle)
        if resolved_handle is None:
            raise ValueError("region counter access requires a native mapped-region handle")
        self._handle = int(resolved_handle)

    @property
    def span(self) -> RegionPartSpan:
        return self._span

    def counter(self, offset: int) -> RegionCounter:
        self._validate_counter_offset(offset)
        return RegionCounter(self, int(offset))

    def notify(self, offset: int, value: int, op: NotifyOp) -> None:
        self._validate_counter_offset(offset)
        op = NotifyOp(op)
        _region_counter_notify(self._handle, self._mapping_offset(offset), int(value), int(op))

    def test(self, offset: int, cmp_value: int, cmp: WaitCmp) -> SignalTestResult:
        self._validate_counter_offset(offset)
        cmp = WaitCmp(cmp)
        matched, observed = _region_counter_test(self._handle, self._mapping_offset(offset), int(cmp_value), int(cmp))
        return SignalTestResult(matched=bool(matched), observed=int(observed))

    def wait(self, offset: int, cmp_value: int, cmp: WaitCmp, timeout: float) -> int:
        self._validate_counter_offset(offset)
        cmp = WaitCmp(cmp)
        if timeout is None or float(timeout) <= 0:
            raise ValueError("region counter wait requires a positive timeout")
        timeout_ns = int(min(float(timeout) * 1_000_000_000, _MAX_SIGNED_CHRONO_TIMEOUT_NS))
        status, error_kind, observed, _matched, message = _region_counter_wait(
            self._handle, self._mapping_offset(offset), int(cmp_value), int(cmp), int(timeout_ns)
        )
        if int(status) == 0:
            return int(observed)
        msg = str(message) if message else "region counter wait timed out"
        if int(status) == _WAIT_STATUS_TIMEOUT and int(error_kind) == _WAIT_ERROR_SIGNAL_TIMEOUT:
            raise TimeoutError(f"{msg}; observed={int(observed)}")
        raise AssertionError(f"unexpected region counter wait result status={int(status)} error_kind={int(error_kind)}")

    def _mapping_offset(self, offset: int) -> int:
        return int(self._span.offset) + int(offset)

    def _validate_counter_offset(self, offset: int) -> None:
        offset = int(offset)
        if offset < 0 or offset % 4 != 0 or offset + 4 > int(self._span.nbytes):
            raise ValueError("region counter offset must be 4-byte aligned and inside the counter range")


class RegionCounter:
    def __init__(self, part: CounterPart, offset: int) -> None:
        self._part = part
        self._offset = int(offset)

    @property
    def offset(self) -> int:
        return self._offset

    def notify(self, value: int, op: NotifyOp = NotifyOp.Set) -> None:
        self._part.notify(self._offset, int(value), op)

    def test(self, cmp_value: int, cmp: WaitCmp) -> SignalTestResult:
        return self._part.test(self._offset, int(cmp_value), cmp)

    def wait(self, cmp_value: int, cmp: WaitCmp, timeout: float) -> int:
        return self._part.wait(self._offset, int(cmp_value), cmp, timeout)


class RegionInstanceState(str, Enum):
    LIVE = "LIVE"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    CLOSE_FAILED = "CLOSE_FAILED"


class WorkerOwnedRegionReason(str, Enum):
    """Why a worker-owned region refuses host data-plane access. Unset means none."""

    RUN_FAILED = "run_failed"
    PEER_RELEASED = "peer_released"
    FATE_UNKNOWN = "fate_unknown"


class RefusalReason(str, Enum):
    UNSUPPORTED_PLAN = "UNSUPPORTED_PLAN"
    NEEDS_DELEGATION = "NEEDS_DELEGATION"
    UNSUPPORTED_MEMBER_SHAPE = "UNSUPPORTED_MEMBER_SHAPE"
    UNSUPPORTED_PROVIDER_DEPLOYMENT = "UNSUPPORTED_PROVIDER_DEPLOYMENT"
    UNSUPPORTED_BACKEND_KIND = "UNSUPPORTED_BACKEND_KIND"
    UNSUPPORTED_ATTACHMENT = "UNSUPPORTED_ATTACHMENT"
    REGISTRY_MISMATCH = "REGISTRY_MISMATCH"
    MPI_SESSION_UNAVAILABLE = "MPI_SESSION_UNAVAILABLE"


class _RegionControlContextError(RuntimeError):
    """This thread has no orchestration or control context for the region."""


class MaterializationError(RuntimeError):
    pass


class MaterializationRefusal(MaterializationError):
    def __init__(self, reason: RefusalReason, message: str) -> None:
        self.reason = reason
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class MaterializationContext:
    worker: Any
    registry: EndpointRegistry
    plan: BackendPlan | UnsupportedRegionPlan
    layout: RegionLayoutSpec
    worker_owned: bool = False


@dataclass(frozen=True)
class SingleOwnerRegionShape:
    provider: EndpointRecord
    consumer: EndpointRecord
    worker_id: int


@dataclass(frozen=True)
class DelegatedSingleOwnerRegionShape:
    provider: EndpointRecord
    consumer: EndpointRecord
    initiator_path: bytes
    provider_path: bytes
    first_hop_child_id: int
    provider_device_id: int
    provider_platform: str

    @property
    def worker_id(self) -> int:
        return int(self.first_hop_child_id)


def _require_session_instance_id(value: object) -> bytes:
    if isinstance(value, memoryview):
        raw = value.tobytes()
    elif isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    else:
        raise MaterializationRefusal(
            RefusalReason.REGISTRY_MISMATCH,
            "session_instance_id must be 8 opaque bytes",
        )
    if len(raw) != _SESSION_INSTANCE_ID_BYTES:
        raise MaterializationRefusal(
            RefusalReason.REGISTRY_MISMATCH,
            "session_instance_id must be 8 opaque bytes",
        )
    return raw


@dataclass
class _RegionReleaseReceipt:
    transaction_id: int
    committed: bool = False
    failed: bool = False


@dataclass
class _MpiRegionReleaseLane:
    lock: LockType = field(default_factory=threading.Lock)
    receipt: _RegionReleaseReceipt | None = None


class _WorkerRegionScope:
    """Identity token for instances this Worker owns, not any one run.

    The token lives and dies with the RegionInstanceRegistry that holds it.
    That registry is constructed once on the Worker and is never replaced.
    """

    __slots__ = ()


class RegionInstanceRegistry:
    """Strong reachability for consumer instances. Not an ID-addressed data path."""

    def __init__(self) -> None:
        self._instances: dict[int, RegionInstance] = {}
        self._run_scopes: dict[int, Any] = {}
        self.worker_scope = _WorkerRegionScope()
        self._delegated_session_instance_id: bytes | None = None
        self._next_delegated_transaction_id: int = 1
        self._delegated_admission_closed: bool = False
        self._delegated_allocate_dispatch_lock = threading.Lock()
        self._mpi_release_lanes: dict[tuple[bytes, bytes], _MpiRegionReleaseLane] = {}
        self._terminal_mpi_release_error: ProviderRegionDrainUnconfirmed | None = None
        self._terminal_mailbox_release_error: ProviderRegionDrainUnconfirmed | None = None

    @property
    def terminal_release_error(self) -> ProviderRegionDrainUnconfirmed | None:
        return self._terminal_mpi_release_error or self._terminal_mailbox_release_error

    def _mpi_release_lane(self, session: bytes, path: bytes) -> _MpiRegionReleaseLane:
        key = (session, path)
        lane = self._mpi_release_lanes.get(key)
        return lane if lane is not None else self._mpi_release_lanes.setdefault(key, _MpiRegionReleaseLane())

    @property
    def delegated_allocation_count(self) -> int:
        """Number of delegated allocation transactions issued, including failed attempts."""
        return self._next_delegated_transaction_id - 1

    def live_worker_owned(self) -> tuple[RegionInstance, ...]:
        """Snapshot worker-owned instances that have been published and remain live."""
        return tuple(instance for instance in self._iter_run(self.worker_scope) if instance.is_live)

    def is_worker_owned(self, instance: RegionInstance) -> bool:
        return self._run_scopes.get(id(instance)) is self.worker_scope

    def close_delegated_admission(self) -> None:
        self._delegated_admission_closed = True

    def track(self, instance: RegionInstance, run_scope: Any) -> None:
        key = id(instance)
        if key in self._instances:
            raise MaterializationError("region instance is already tracked")
        self._instances[key] = instance
        self._run_scopes[key] = run_scope

    def _require_tracked(self, instance: RegionInstance) -> None:
        if id(instance) not in self._instances:
            raise MaterializationError("region instance must be tracked before delegated dispatch")

    @contextmanager
    def _delegated_allocate_dispatch(
        self, *, registry: object, expected_registry_epoch: int
    ) -> Iterator[tuple[bytes, int]]:
        with self._delegated_allocate_dispatch_lock:
            session = _require_session_instance_id(getattr(registry, "session_instance_id", None))
            if self._delegated_session_instance_id is None:
                self._delegated_session_instance_id = session
            elif self._delegated_session_instance_id != session:
                raise MaterializationRefusal(
                    RefusalReason.REGISTRY_MISMATCH,
                    "delegated allocate observed a different session nonce on this Worker incarnation",
                )
            if int(getattr(registry, "registry_epoch", -1)) != int(expected_registry_epoch):
                raise MaterializationRefusal(
                    RefusalReason.REGISTRY_MISMATCH,
                    "delegated allocate observed a registry epoch mismatch",
                )
            if self._delegated_admission_closed or self._next_delegated_transaction_id > _UINT64_MAX:
                self._delegated_admission_closed = True
                raise MaterializationError("delegated transaction id space is exhausted")
            transaction_id = int(self._next_delegated_transaction_id)
            if transaction_id < 1:
                self._delegated_admission_closed = True
                raise MaterializationError("delegated transaction_id 0 is illegal")
            self._next_delegated_transaction_id = transaction_id + 1
            if self._next_delegated_transaction_id > _UINT64_MAX:
                self._delegated_admission_closed = True
            yield session, transaction_id

    def close(self, instance: RegionInstance) -> None:
        try:
            instance._close_owned(poison_on_error=True)
        finally:
            self._settle(instance)

    def cleanup_run(self, run_scope: Any) -> None:
        if not self._instances:
            return
        errors: list[BaseException] = []
        for instance in self._iter_run(run_scope):
            if instance._close_attempted or instance._state in (
                RegionInstanceState.CLOSED,
                RegionInstanceState.CLOSE_FAILED,
            ):
                self._settle(instance)
                continue
            try:
                self.close(instance)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
        if errors:
            raise errors[0]

    def sweep(self) -> None:
        errors: list[BaseException] = []
        for instance in tuple(self._instances.values()):
            if instance._has_retryable_cleanup() or (
                not instance._close_attempted
                and instance._state not in (RegionInstanceState.CLOSED, RegionInstanceState.CLOSE_FAILED)
            ):
                try:
                    instance._close_owned(poison_on_error=True, retry_cleanup=True)
                except BaseException as exc:  # noqa: BLE001
                    # A terminal reply cannot be re-driven. Its failure remains
                    # recorded for transport teardown after every retryable debt clears.
                    if not instance._provider_release_failed or not isinstance(exc, ProviderRegionDrainUnconfirmed):
                        errors.append(exc)
            if not instance._has_retryable_cleanup():
                self._retire(id(instance))
        if errors:
            raise errors[0]

    def record_data_plane_failure(self, run_scope: Any, resource_id: int, error: BaseException) -> RegionInstance:
        resource_id = int(resource_id)
        matches = [
            instance
            for instance in self._iter_run_or_worker(run_scope)
            if int(instance.provider_resource_id) == resource_id
        ]
        if not matches:
            raise MaterializationError(f"no region instance for resource {resource_id}")
        if len(matches) > 1:
            raise MaterializationError(f"duplicate region instances for resource {resource_id}")
        instance = matches[0]
        instance.record_data_plane_error(error)
        return instance

    def worker_owned_instance_for_endpoint(self, device_id: int, provider_resource_id: int) -> RegionInstance:
        """Return the one worker-owned instance for this device and provider resource.

        Per-orch instances are not scanned. No match raises
        ``no region instance for resource ...``. More than one match raises
        ``duplicate region instances for resource ...``.
        """
        device = int(device_id)
        resource_id = int(provider_resource_id)
        matches = [
            instance
            for instance in self._iter_run(self.worker_scope)
            if int(instance.provider_resource_id) == resource_id
            and instance.provider_device_id is not None
            and int(instance.provider_device_id) == device
        ]
        if not matches:
            raise MaterializationError(f"no region instance for resource {resource_id}")
        if len(matches) > 1:
            raise MaterializationError(f"duplicate region instances for resource {resource_id}")
        return matches[0]

    def record_data_plane_failure_by_allocation_identity(
        self,
        run_scope: object,
        session_instance_id: bytes,
        transaction_id: int,
        error: BaseException,
    ) -> RegionInstance:
        session = bytes(session_instance_id)
        transaction = int(transaction_id)
        matches: list[RegionInstance] = []
        for instance in self._iter_run_or_worker(run_scope):
            try:
                identity = instance._allocation_identity
            except MaterializationError:
                continue
            if identity == (session, transaction):
                matches.append(instance)
        if not matches:
            raise MaterializationError("no region instance for allocation identity")
        if len(matches) > 1:
            raise MaterializationError("duplicate region instances for allocation identity")
        instance = matches[0]
        instance.record_data_plane_error(error)
        return instance

    def _iter_run_or_worker(self, run_scope: Any) -> tuple[RegionInstance, ...]:
        if run_scope is self.worker_scope:
            return self._iter_run(run_scope)
        return self._iter_run(run_scope) + self._iter_run(self.worker_scope)

    def _iter_run(self, run_scope: Any) -> tuple[RegionInstance, ...]:
        return tuple(instance for key, instance in self._instances.items() if self._run_scopes[key] is run_scope)

    def _settle(self, instance: RegionInstance) -> None:
        if id(instance) not in self._instances:
            return
        if instance._retains_cleanup_only_reachability():
            return
        self._retire(id(instance))

    def _retire(self, key: int) -> None:
        self._instances.pop(key, None)
        self._run_scopes.pop(key, None)


class RegionInstance:
    def __init__(self, ctx: MaterializationContext, shape: SingleOwnerRegionShape) -> None:
        self.plan = ctx.plan
        self.layout = ctx.layout
        self.provider = shape.provider
        self.consumer = shape.consumer
        self.worker_id = int(shape.worker_id)
        self._mpi_provider = self.worker_id in getattr(ctx.worker, "_mpi_direct_worker_ids", ())
        self.generation = next(_GENERATION_COUNTER)
        self.diagnostic_label = (
            f"{self.consumer.path} {self.consumer.deployment.value} -> "
            f"{self.provider.path} {self.provider.deployment.value} "
            f"payload={int(self.layout.payload_bytes)} counter={int(self.layout.counter_bytes)}"
        )
        self._worker = ctx.worker
        self._payload_attachment: _RegionPartAttachment | None = None
        self._counter_attachment: _RegionPartAttachment | None = None
        self._payload_part: PayloadPart | None = None
        self._counter_part: CounterPart | None = None
        self._payload_local_view: RegionPartLocalView | None = None
        self._counter_local_view: RegionPartLocalView | None = None
        self._provider_resource_id = 0
        self._delegated_session_instance_id: bytes | None = None
        self._delegated_transaction_id: int = 0
        self._delegated_provider_path: bytes | None = None
        self._delegated_allocation_committed: bool = False
        self._release_receipt: _RegionReleaseReceipt | None = None
        self._delegated_provider_device_id: int | None = None
        self._state: RegionInstanceState | None = None
        self._cleanup_error: BaseException | None = None
        self._close_attempted = False
        self._ever_live = False
        self._data_plane_error: BaseException | None = None
        self._unusable_reason: WorkerOwnedRegionReason | None = None

    @property
    def state(self) -> RegionInstanceState:
        if self._state is None:
            raise MaterializationError("region instance is not published")
        return self._state

    @property
    def provider_resource_id(self) -> int:
        return int(self._provider_resource_id)

    @property
    def _allocation_identity(self) -> tuple[bytes, int]:
        session = self._delegated_session_instance_id
        if not isinstance(session, (bytes, bytearray)) or len(bytes(session)) != _SESSION_INSTANCE_ID_BYTES:
            raise MaterializationError("region allocation identity is incomplete")
        transaction_id = self._delegated_transaction_id
        if type(transaction_id) is not int or transaction_id < 1 or transaction_id > _UINT64_MAX:
            raise MaterializationError("region allocation identity is incomplete")
        return bytes(session), int(transaction_id)

    @property
    def data_plane_error(self) -> BaseException | None:
        return self._data_plane_error

    @property
    def unusable_reason(self) -> WorkerOwnedRegionReason | None:
        return self._unusable_reason

    @property
    def provider_device_id(self) -> int | None:
        return self._delegated_provider_device_id

    @property
    def is_live(self) -> bool:
        return self._state is RegionInstanceState.LIVE

    def record_data_plane_error(self, error: BaseException) -> None:
        if self._data_plane_error is None:
            self._data_plane_error = error

    def note_run_failed(self, error: BaseException | None = None) -> None:
        """Record that the previous run failed, unless a more specific reason is already set."""
        if error is not None:
            self.record_data_plane_error(error)
        if self._unusable_reason is None:
            self._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED

    def note_peer_released(self) -> None:
        """Record that the chip child released both parts. Overwrites run_failed, not fate_unknown."""
        if self._unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN:
            return
        self._unusable_reason = WorkerOwnedRegionReason.PEER_RELEASED

    def note_fate_unknown(self) -> None:
        """Record that the device-memory fate is unknown. Overwrites run_failed, not peer_released."""
        if self._unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED:
            return
        self._unusable_reason = WorkerOwnedRegionReason.FATE_UNKNOWN

    def local_view(self, part: RegionPartKind) -> RegionPartLocalView | None:
        if self._state is not RegionInstanceState.LIVE:
            return None
        selected = RegionPartKind(part)
        if selected is RegionPartKind.PAYLOAD:
            return self._payload_local_view
        if selected is RegionPartKind.COUNTER:
            return self._counter_local_view
        raise ValueError("region part must be PAYLOAD or COUNTER")

    @classmethod
    def planned(
        cls, ctx: MaterializationContext, shape: SingleOwnerRegionShape | DelegatedSingleOwnerRegionShape
    ) -> RegionInstance:
        if isinstance(shape, DelegatedSingleOwnerRegionShape):
            instance = cls(
                ctx,
                SingleOwnerRegionShape(
                    provider=shape.provider,
                    consumer=shape.consumer,
                    worker_id=int(shape.first_hop_child_id),
                ),
            )
            instance._delegated_provider_device_id = int(shape.provider_device_id)
            return instance
        return cls(ctx, shape)

    def payload_write(self, offset: int, host_buffer: Any, nbytes: int | None = None) -> None:
        self._ensure_live()
        self._worker._require_region_control_context("region_instance.payload_write", self)
        payload_part = self._payload_part
        assert payload_part is not None
        payload_part.write(offset, host_buffer, nbytes, on_error=self.record_data_plane_error)

    def payload_read(self, offset: int, host_buffer: Any, nbytes: int | None = None) -> None:
        self._ensure_live()
        self._worker._require_region_control_context("region_instance.payload_read", self)
        payload_part = self._payload_part
        assert payload_part is not None
        payload_part.read(offset, host_buffer, nbytes, on_error=self.record_data_plane_error)

    def counter(self, offset: int):
        self._ensure_live()
        self._worker._require_region_control_context("region_instance.counter", self)
        counter_part = self._counter_part
        assert counter_part is not None
        return counter_part.counter(offset)

    def close(self) -> None:
        if self._state is RegionInstanceState.CLOSED:
            return
        if self._state is RegionInstanceState.CLOSE_FAILED and self._cleanup_error is not None:
            raise self._cleanup_error
        if (
            self._state is None
            and self._provider_resource_id == 0
            and self._payload_attachment is None
            and self._counter_attachment is None
        ):
            self._state = RegionInstanceState.CLOSED
            self._worker._region_instance_registry._settle(self)
            return
        self._worker._require_region_control_before_submit("region_instance.close", self)
        self._worker._region_instance_registry.close(self)

    def _bind_delegated_identity(self, session_instance_id: bytes, transaction_id: int, provider_path: bytes) -> None:
        self._worker._region_instance_registry._require_tracked(self)
        session = _require_session_instance_id(session_instance_id)
        if type(transaction_id) is not int or transaction_id < 1 or transaction_id > _UINT64_MAX:
            raise MaterializationError("delegated transaction_id 0 is illegal")
        path = bytes(provider_path)
        if not path:
            raise MaterializationError("delegated provider path must be non-empty")
        if self._delegated_session_instance_id is not None or self._delegated_transaction_id != 0:
            raise MaterializationError("delegated identity is already bound")
        self._delegated_session_instance_id = session
        self._delegated_transaction_id = transaction_id
        self._delegated_provider_path = path
        self._release_receipt = _RegionReleaseReceipt(transaction_id)

    @property
    def _delegated_release_edge(self) -> bool:
        # A departed peer cannot handle a release. Host mappings still need normal close and retry.
        if self._unusable_reason in (WorkerOwnedRegionReason.PEER_RELEASED, WorkerOwnedRegionReason.FATE_UNKNOWN):
            return False
        return (
            self._delegated_allocation_committed
            and not self._provider_release_committed
            and not self._provider_release_failed
        )

    @property
    def _provider_release_failed(self) -> bool:
        return self._release_receipt is not None and self._release_receipt.failed

    @property
    def _provider_release_committed(self) -> bool:
        return self._release_receipt is not None and self._release_receipt.committed

    def _commit_delegated_allocation(self, provider_resource_id: int) -> None:
        resource_id = int(provider_resource_id)
        if resource_id <= 0:
            raise MaterializationError("ALLOCATED requires a nonzero provider resource id")
        if self._delegated_session_instance_id is None or self._delegated_transaction_id < 1:
            raise MaterializationError("delegated identity must be bound before ALLOCATED commit")
        if self._delegated_provider_path is None:
            raise MaterializationError("delegated provider path must be bound before ALLOCATED commit")
        self._provider_resource_id = resource_id
        self._delegated_allocation_committed = True

    def _recover_mpi_allocation(self, reply: bytes | bytearray | memoryview, registry: EndpointRegistry) -> None:
        # An interrupt can arrive after the reply was published but before the
        # release obligation was recorded. Never infer ownership from a request.
        try:
            outcome = parse_reply(reply).decode_outcome()
            if (
                isinstance(outcome, DelegatedAllocateReply)
                and outcome.tag is DelegatedAllocateReplyTag.ALLOCATED
                and outcome.session_instance_id == self._delegated_session_instance_id
                and outcome.transaction_id == self._delegated_transaction_id
                and outcome.result is not None
            ):
                _validate_allocation_owner(outcome.result, registry, self.provider)
                self._commit_delegated_allocation(outcome.result.provider_resource_id)
        except (RegionControlError, RuntimeError, ValueError):
            # Malformed or foreign replies cannot authorize a release.
            return

    def _abort_materialization(self, cause: BaseException) -> None:
        close_error: BaseException | None = None
        try:
            self._close_owned(poison_on_error=False)
        except BaseException as exc:  # noqa: BLE001
            close_error = exc
        provider_create_debt = isinstance(cause, RegionAllocationError) and bool(cause.cleanup_debt_remaining)
        must_poison = provider_create_debt or close_error is not None
        if not must_poison:
            if self._state is not RegionInstanceState.CLOSE_FAILED:
                self._state = RegionInstanceState.CLOSED
            return
        if close_error is not None and close_error.__cause__ is None:
            close_error.__cause__ = cause
        if close_error is not None:
            from .worker import attach_exception_note  # noqa: PLC0415

            attach_exception_note(cause, f"region rollback cleanup failed: {close_error}")
            self._cleanup_error = close_error
        self._state = RegionInstanceState.CLOSE_FAILED
        poison = self._worker._record_unreclaimable(
            f"region instance: committed allocation could not be published on worker {self.worker_id}; "
            "no further work is admitted",
            close_error or cause,
        )
        if self._cleanup_error is None:
            self._cleanup_error = poison

    def _has_pending_mappings(self) -> bool:
        return self._payload_attachment is not None or self._counter_attachment is not None

    def _has_retryable_cleanup(self) -> bool:
        return self._has_pending_mappings() or self._delegated_release_edge

    def _close_mapping_leases(self) -> list[BaseException]:
        errors: list[BaseException] = []
        for name in ("_payload_attachment", "_counter_attachment"):
            attachment = getattr(self, name)
            if attachment is None:
                continue
            try:
                attachment.close()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            else:
                setattr(self, name, None)
        return errors

    def _release_provider_resource(self) -> BaseException | None:
        if self._delegated_release_edge:
            return self._release_delegated_resource()
        return None

    def _release_delegated_resource(self) -> BaseException | None:
        if (
            self._delegated_session_instance_id is None
            or self._delegated_transaction_id < 1
            or self._delegated_provider_path is None
        ):
            return RuntimeError("delegated release edge is missing identity")
        dispatcher = getattr(self._worker, "_dispatch_delegated_release", None)
        if not callable(dispatcher):
            return RuntimeError("delegated release requires Worker dispatch")
        lane = (
            self._worker._region_instance_registry._mpi_release_lane(
                self._delegated_session_instance_id, self._delegated_provider_path
            )
            if self._mpi_provider
            else None
        )
        with lane.lock if lane is not None else nullcontext():
            if lane is None and self._worker._region_instance_registry.is_worker_owned(self):
                self._worker._check_region_provider(self)
            if not self._delegated_release_edge:
                return None
            prior = lane.receipt if lane is not None else None
            options = {"acknowledged_transaction_id": prior.transaction_id} if prior and prior.committed else {}
            try:
                result = dispatcher(
                    session_instance_id=self._delegated_session_instance_id,
                    transaction_id=self._delegated_transaction_id,
                    provider_path=self._delegated_provider_path,
                    **options,
                )
            except BaseException as exc:  # noqa: BLE001
                if lane is None:
                    # The legacy mailbox child may exit on a task failure.
                    # Preserve the dispatch error and never replay this one-shot
                    # release. Only a provider reply can set a terminal verdict.
                    receipt = self._release_receipt
                    assert receipt is not None
                    receipt.failed = True
                elif isinstance(exc, Exception):
                    failure = self._worker._mpi_delegated_route_failure(self._delegated_provider_path)
                    if failure is not None:
                        return self._record_terminal_release(failure)
                return exc
            return self._interpret_provider_release(result, lane)

    def _interpret_provider_release(self, result: object, lane: _MpiRegionReleaseLane | None) -> BaseException | None:
        status = getattr(result, "status", None)
        if status in (ProviderReleaseStatus.RELEASED, ProviderReleaseStatus.ALREADY_GONE):
            receipt = self._release_receipt
            assert receipt is not None
            if lane is not None:
                if getattr(result, "provider_resource_id", None) != self._provider_resource_id:
                    return self._record_terminal_release("reply resource id does not match the allocation")
                lane.receipt = receipt
            # One state change both completes Host cleanup and makes the receipt
            # eligible for acknowledgement by the next release.
            receipt.committed = True
            return None
        if status is ProviderReleaseStatus.CLEANUP_INCOMPLETE:
            if isinstance(result, ProviderReleaseResult) and result.has_unconfirmed_release:
                return self._record_terminal_release("the provider release was issued but its outcome is unknown")
            if self._mpi_provider:
                return RuntimeError(
                    f"region instance: provider cleanup incomplete for resource {self._provider_resource_id}"
                )
        detail = getattr(result, "error_kind", None) or getattr(result, "tag", None) or status
        return self._record_terminal_release(getattr(detail, "name", "invalid provider reply"))

    def _record_terminal_release(self, detail: str) -> ProviderRegionDrainUnconfirmed:
        receipt = self._release_receipt
        assert receipt is not None
        error = ProviderRegionDrainUnconfirmed(
            f"region instance: provider release unconfirmed for transaction {receipt.transaction_id}, "
            f"resource {self._provider_resource_id}, worker {self.worker_id}: {detail}"
        )
        registry = self._worker._region_instance_registry
        if self._mpi_provider:
            if registry._terminal_mpi_release_error is None:
                registry._terminal_mpi_release_error = error
        elif registry._terminal_mailbox_release_error is None:
            registry._terminal_mailbox_release_error = error
        receipt.failed = True
        return error

    def _close_owned(
        self,
        *,
        poison_on_error: bool,
        retry_cleanup: bool = False,
    ) -> None:
        if self._state is RegionInstanceState.CLOSED:
            return
        if self._close_attempted and not (retry_cleanup and self._has_retryable_cleanup()):
            if self._cleanup_error is not None:
                raise self._cleanup_error
            return
        self._close_attempted = True
        self._state = RegionInstanceState.CLOSING
        errors = self._close_mapping_leases()
        if not errors:
            release_error = self._release_provider_resource()
            if release_error is None:
                self._cleanup_error = None
                self._state = RegionInstanceState.CLOSED
                return
            errors.append(release_error)
        self._cleanup_error = errors[0]
        self._state = RegionInstanceState.CLOSE_FAILED
        if poison_on_error:
            self._worker._record_unreclaimable(
                f"region instance: resource {self._provider_resource_id} on worker {self.worker_id} "
                "could not be fully reclaimed; no further work is admitted",
                self._cleanup_error,
            )
        raise self._cleanup_error

    def _fail_terminal(self, error: BaseException) -> None:
        self._cleanup_error = error
        self._state = RegionInstanceState.CLOSE_FAILED

    def _retains_cleanup_only_reachability(self) -> bool:
        if self._state is RegionInstanceState.CLOSED:
            return False
        if self._state is RegionInstanceState.CLOSE_FAILED:
            return not (self._ever_live and self._provider_release_committed)
        return True

    def _ensure_live(self) -> None:
        if self._state is not RegionInstanceState.LIVE:
            label = "unpublished" if self._state is None else self._state.value
            raise MaterializationError(f"region instance is not live: {label}")


def project_region_allocation_spec(plan: object, layout: object) -> RegionAllocationSpec:
    if not isinstance(plan, BackendPlan):
        raise TypeError("project_region_allocation_spec requires a BackendPlan")
    if not isinstance(layout, RegionLayoutSpec):
        raise TypeError("project_region_allocation_spec requires a RegionLayoutSpec")
    return RegionAllocationSpec(
        payload=RegionPartAllocationSpec(
            planned_backing_kind=plan.payload.backend_kind,
            logical_bytes=int(layout.payload_bytes),
        ),
        counter=RegionPartAllocationSpec(
            planned_backing_kind=plan.counter.backend_kind,
            logical_bytes=int(layout.counter_bytes),
        ),
    )


def validate_single_owner_region_shape(ctx: MaterializationContext) -> DelegatedSingleOwnerRegionShape:
    _validate_registry_matches_worker(ctx)
    plan = ctx.plan
    if isinstance(plan, UnsupportedRegionPlan):
        raise MaterializationRefusal(RefusalReason.UNSUPPORTED_PLAN, plan.message)
    if not isinstance(plan, BackendPlan):
        raise MaterializationRefusal(RefusalReason.UNSUPPORTED_PLAN, "materializer expects a BackendPlan")
    if not isinstance(plan.topology_plan, SingleOwnerPlan):
        raise MaterializationRefusal(RefusalReason.UNSUPPORTED_PLAN, "Only SingleOwner region plans are supported")
    root_path = f"L{int(ctx.registry.root_level)}"
    provider = _record_for(ctx, plan.topology_plan.provider_endpoint)
    if provider.deployment is not DEVICE_AICPU:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_PROVIDER_DEPLOYMENT,
            "Only DEVICE_AICPU providers are supported for worker-chip regions",
        )
    member_records = tuple(_record_for(ctx, member) for member in plan.ordered_members)
    if len(member_records) != 2:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
            "Only one host consumer and one device provider are supported",
        )
    host_consumers = [member for member in member_records if member.deployment is HOST_CPU]
    if len(host_consumers) != 1 or host_consumers[0].path != root_path:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
            "The current registry-root HOST_CPU endpoint must be the only consumer",
        )
    consumer = host_consumers[0]
    if provider.identity not in plan.ordered_members or consumer.identity not in plan.ordered_members:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
            "Ordered members must contain the provider and consumer endpoints",
        )
    if not ctx.registry.same_node(provider, consumer):
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
            "Worker-chip region materialization only supports local endpoints",
        )
    if plan.payload.part is not PlannedRegionPartKind.PAYLOAD or plan.counter.part is not PlannedRegionPartKind.COUNTER:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_ATTACHMENT,
            "Region plan must specify PAYLOAD in the payload slot and COUNTER in the counter slot",
        )
    _validate_part(plan.payload, provider, consumer)
    _validate_part(plan.counter, provider, consumer)
    first_hop_child_id, provider_device_id, provider_platform = _resolve_delegated_provider_route(
        ctx.worker, provider.path
    )
    return DelegatedSingleOwnerRegionShape(
        provider=provider,
        consumer=consumer,
        initiator_path=consumer.path.encode("ascii"),
        provider_path=provider.path.encode("ascii"),
        first_hop_child_id=first_hop_child_id,
        provider_device_id=provider_device_id,
        provider_platform=provider_platform,
    )


def _resolve_delegated_provider_route(worker: Any, provider_path: str) -> tuple[int, int, str]:
    root_level = int(getattr(worker, "level", -1))
    try:
        parsed = parse_endpoint_path(provider_path, root_level=root_level)
    except ValueError as exc:
        raise MaterializationRefusal(
            RefusalReason.NEEDS_DELEGATION,
            "provider is not a descendant of the current registry root",
        ) from exc
    if len(parsed.segments) < 2:
        raise MaterializationRefusal(
            RefusalReason.NEEDS_DELEGATION,
            "provider is not a descendant of the current registry root",
        )
    hop = parsed.segments[1]
    if hop.index is None:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
            "first hop must include a child index",
        )
    first_hop_child_id = int(hop.index)
    session = getattr(worker, "_mpi_direct_session", None)
    if session is not None and first_hop_child_id in getattr(worker, "_mpi_direct_worker_ids", ()):
        parent_rank = session.parent_rank
        for segment in parsed.segments[1:]:
            spec = next(
                (
                    child
                    for child in session.topology.children_of(parent_rank)
                    if child.worker_id == segment.index and child.level == segment.level
                ),
                None,
            )
            if spec is None:
                break
            parent_rank = spec.rank
        else:
            if spec is not None and spec.level == 2:
                return first_hop_child_id, int(spec.device_ids[0]), spec.platform
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_MEMBER_SHAPE, "the declared MPI provider must be an L2 rank"
        )
    if root_level == 3:
        if len(parsed.segments) != 2 or hop.level != 2:
            raise MaterializationRefusal(RefusalReason.NEEDS_DELEGATION, "provider is not a local L3/L2 endpoint")
        device_ids = list(worker._config.get("device_ids", []))
        if first_hop_child_id < 0 or first_hop_child_id >= len(device_ids):
            raise MaterializationRefusal(
                RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
                f"provider worker_id {first_hop_child_id} is outside the current L3 device list",
            )
        return first_hop_child_id, int(device_ids[first_hop_child_id]), str(worker._config.get("platform", ""))
    children = {
        int(worker_id): child
        for worker_id, child in zip(
            getattr(worker, "_next_level_worker_ids", ()),
            getattr(worker, "_next_level_workers", ()),
        )
    }
    child = children.get(first_hop_child_id)
    if child is None:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
            f"first-hop child {first_hop_child_id} is not in the current Worker tree",
        )
    child_root = f"L{int(child.level)}"
    remainder = [child_root]
    for segment in parsed.segments[2:]:
        if segment.index is None:
            raise MaterializationRefusal(
                RefusalReason.UNSUPPORTED_MEMBER_SHAPE,
                "child provider path segments must include an index",
            )
        remainder.append(f"L{int(segment.level)}[{int(segment.index)}]")
    _ignored_child_hop, provider_device_id, provider_platform = _resolve_delegated_provider_route(
        child, "/".join(remainder)
    )
    return first_hop_child_id, provider_device_id, provider_platform


def _deployment_kind(record: EndpointRecord) -> EndpointDeploymentKind:
    mapping = {
        HOST_CPU: EndpointDeploymentKind.HOST_CPU,
        DEVICE_AICPU: EndpointDeploymentKind.DEVICE_AICPU,
    }
    try:
        return mapping[record.deployment]
    except KeyError as exc:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_PROVIDER_DEPLOYMENT,
            f"unsupported endpoint deployment {record.deployment.value}",
        ) from exc


def _consumer_adapter(part: RegionPartPlan, consumer: EndpointRecord) -> tuple[AdapterKind, AdapterProfile]:
    matches = [
        attachment
        for attachment in part.attachments
        if attachment.member == consumer.identity and attachment.role is AttachmentRole.CONSUMER
    ]
    if len(matches) != 1 or matches[0].adapter_kind is None or matches[0].adapter_profile is None:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_ATTACHMENT,
            "single-owner first shape requires a consumer adapter on each part",
        )
    return matches[0].adapter_kind, matches[0].adapter_profile


def _delegated_allocate_request(
    shape: DelegatedSingleOwnerRegionShape,
    plan: BackendPlan,
    layout: RegionLayoutSpec,
    session_instance_id: bytes,
    transaction_id: int,
    host_retained: bool = False,
) -> DelegatedAllocateRequest:
    payload_kind, payload_profile = _consumer_adapter(plan.payload, shape.consumer)
    counter_kind, counter_profile = _consumer_adapter(plan.counter, shape.consumer)
    return DelegatedAllocateRequest(
        session_instance_id=session_instance_id,
        transaction_id=transaction_id,
        initiator_path=shape.initiator_path,
        provider_path=shape.provider_path,
        payload_logical_bytes=int(layout.payload_bytes),
        counter_logical_bytes=int(layout.counter_bytes),
        topology=RegionTopologyKind.SINGLE_OWNER,
        initiator_deployment=_deployment_kind(shape.consumer),
        provider_deployment=_deployment_kind(shape.provider),
        payload_backend_kind=plan.payload.backend_kind,
        counter_backend_kind=plan.counter.backend_kind,
        payload_consumer_adapter_kind=payload_kind,
        payload_consumer_adapter_profile=payload_profile,
        counter_consumer_adapter_kind=counter_kind,
        counter_consumer_adapter_profile=counter_profile,
        host_retained=bool(host_retained),
    )


def materialize_region_instance(ctx: MaterializationContext) -> RegionInstance:  # noqa: PLR0912
    shape = validate_single_owner_region_shape(ctx)
    spec = project_region_allocation_spec(ctx.plan, ctx.layout)
    instance = RegionInstance.planned(ctx, shape)
    if ctx.worker_owned:
        ctx.worker._region_instance_registry.track(instance, ctx.worker._region_instance_registry.worker_scope)
    else:
        resources = getattr(ctx.worker, "_building_run_resources", None)
        ctx.worker._region_instance_registry.track(instance, resources)
        if resources is not None:
            resources.requires_ordered_cleanup = True
    allocator_state = ctx.registry._buffer_identity_allocator_state(shape.provider)
    if allocator_state is not True:
        instance._state = RegionInstanceState.CLOSED
        ctx.worker._region_instance_registry._settle(instance)
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_PROVIDER_DEPLOYMENT,
            "Provider endpoint does not have a Buffer identity allocator",
        )
    dispatcher = getattr(ctx.worker, "_dispatch_delegated_allocate", None)
    if not callable(dispatcher):
        ctx.worker._region_instance_registry._settle(instance)
        raise MaterializationError("delegated allocate requires Worker dispatch")
    reply_payload = None
    try:
        with ctx.worker._region_instance_registry._delegated_allocate_dispatch(
            registry=ctx.registry,
            expected_registry_epoch=int(ctx.registry.registry_epoch),
        ) as (session_instance_id, transaction_id):
            instance._bind_delegated_identity(session_instance_id, transaction_id, shape.provider_path)
            if not isinstance(ctx.plan, BackendPlan):
                raise MaterializationRefusal(
                    RefusalReason.UNSUPPORTED_PLAN, "materialized region requires a BackendPlan"
                )
            request = _delegated_allocate_request(
                shape, ctx.plan, ctx.layout, session_instance_id, transaction_id, host_retained=ctx.worker_owned
            )
            staged = encode_request(request, staged_capacity=max(ALLOCATE_REQUEST_HARD_CEILING, ALLOCATE_REPLY_BYTES))
            _validate_registry_matches_worker(ctx)
            map_counter = request.counter_consumer_adapter_profile is AdapterProfile.HOST_SVM_MAP
            if map_counter and shape.provider_platform == "a2a3":
                # Prepare the importing context before the provider maps the counter GM.
                _worker_host_mapped_region_bind_device(shape.provider_device_id)
            reply_payload = staged
            raw_reply = dispatcher(memoryview(staged))
            if isinstance(raw_reply, (bytes, bytearray, memoryview)):
                reply_payload = raw_reply
            outcome = parse_reply(reply_payload).decode_outcome()
        if isinstance(outcome, DelegatedAllocateReply) and outcome.tag is DelegatedAllocateReplyTag.ALLOCATED:
            import_options = {}
            if not instance._mpi_provider:
                expected_backend = ctx.worker._provider_import_backend_kind()
            else:
                expected_backend = ctx.worker._provider_import_backend_kind(shape.provider_platform)
                import_options["expected_backend_kind"] = expected_backend
            try:
                if outcome.result is None or outcome.payload_view is None or outcome.counter_view is None:
                    raise MaterializationError("delegated ALLOCATED reply is missing result or local views")
                _validate_allocation_owner(outcome.result, ctx.registry, instance.provider)
                if instance._mpi_provider:
                    # The route has matched the reply to this transaction. A rejected
                    # layout still needs RELEASE because MPI shutdown skips active regions.
                    instance._commit_delegated_allocation(outcome.result.provider_resource_id)
                validate_committed_region_allocation(
                    ctx.plan,
                    spec,
                    outcome.result,
                    outcome.payload_view,
                    outcome.counter_view,
                    expected_backend_kind=expected_backend,
                    expected_device_id=int(shape.provider_device_id),
                )
            except BaseException as exc:
                ctx.worker._latch_delegated_session_fatal(exc)
                raise
            if not instance._mpi_provider:
                instance._commit_delegated_allocation(outcome.result.provider_resource_id)
            _validate_registry_matches_worker(ctx)
            for name, part, descriptor in (
                ("_payload_attachment", RegionPartKind.PAYLOAD, outcome.result.export_descriptor.payload),
                ("_counter_attachment", RegionPartKind.COUNTER, outcome.result.export_descriptor.counter),
            ):
                attachment = _RegionPartAttachment(part, descriptor, None)
                setattr(instance, name, attachment)
                # The native registry can still locate the mapping if Python is interrupted
                # between the import committing and assignment of the returned handle.
                attachment.import_owner = (
                    f"{ctx.worker._owner_id}/region/{session_instance_id.hex()}/{transaction_id}/{int(part)}"
                )
                try:
                    attachment.native_lease = ctx.worker._import_region_part_lease(
                        instance.worker_id,
                        instance._provider_resource_id,
                        descriptor,
                        part=part,
                        expected_device_id=int(shape.provider_device_id),
                        import_owner=attachment.import_owner,
                        map_counter=part is RegionPartKind.COUNTER and map_counter,
                        **import_options,
                    )
                except BaseException as exc:
                    pending = getattr(exc, "_region_mapping_handle", None)
                    if pending is not None:
                        attachment.native_lease = pending
                    raise
                _validate_imported_lease(
                    descriptor, attachment.native_lease, part=part, expected_backend_kind=expected_backend
                )
            _validate_registry_matches_worker(ctx)
            payload_attachment = instance._payload_attachment
            counter_attachment = instance._counter_attachment
            assert payload_attachment is not None and counter_attachment is not None
            instance._payload_part = PayloadPart(
                RegionPartSpan(offset=0, nbytes=int(spec.payload.logical_bytes)),
                _select_host_vmm_copy_access(
                    ctx.plan.payload, instance.provider, instance.consumer, payload_attachment
                ),
            )
            counter_mapping = counter_attachment.native_lease
            instance._counter_part = CounterPart(
                RegionPartSpan(offset=0, nbytes=int(spec.counter.logical_bytes)),
                None,
                handle=getattr(counter_mapping, "handle", counter_mapping),
            )
            instance._payload_local_view = outcome.payload_view
            instance._counter_local_view = outcome.counter_view
            instance._ever_live = True
            instance._state = RegionInstanceState.LIVE
            return instance
        if isinstance(outcome, DelegatedAllocateReply) and outcome.tag is DelegatedAllocateReplyTag.ERROR:
            if outcome.error is None:
                missing = RegionControlError(
                    RegionControlErrorKind.INTERNAL_INVARIANT,
                    "delegated allocate ERROR is missing its typed error",
                )
                ctx.worker._latch_delegated_session_fatal(missing)
                raise missing
            raise outcome.error
        unexpected = RegionControlError(
            RegionControlErrorKind.INTERNAL_INVARIANT,
            "delegated allocate returned an unexpected reply tag",
        )
        ctx.worker._latch_delegated_session_fatal(unexpected)
        raise unexpected
    except BaseException as exc:
        if instance._state is None:
            if instance._mpi_provider and not instance._delegated_allocation_committed and reply_payload is not None:
                instance._recover_mpi_allocation(reply_payload, ctx.registry)
            instance._abort_materialization(exc)
        ctx.worker._region_instance_registry._settle(instance)
        raise


def _close_native_lease(lease: Any) -> None:
    if lease is None:
        return
    closer = getattr(lease, "close", None)
    if closer is not None:
        closer()
        return
    _worker_host_mapped_region_close(int(lease))


def _require_imported_lease_base(lease: Any) -> int:
    try:
        mapped = getattr(lease, "mapped_base", None)
        if mapped is not None:
            return int(mapped)
        handle = getattr(lease, "handle", lease)
        return int(_worker_host_mapped_region_mapped_base(int(handle)))
    except Exception as exc:
        raise MaterializationError("COUNTER imported mapping base is unavailable") from exc


def _validate_imported_lease(
    descriptor: BufferDescriptor,
    lease: Any,
    *,
    part: RegionPartKind,
    expected_backend_kind: BackendKind,
) -> None:
    if descriptor.backend_kind is not expected_backend_kind:
        raise RuntimeError("imported lease backend does not match the current execution environment")
    if RegionPartKind(part) is not RegionPartKind.COUNTER:
        return
    base = _require_imported_lease_base(lease)
    if base % _COUNTER_BASE_ALIGNMENT != 0:
        raise MaterializationError("COUNTER mapped base must be 64-byte aligned")


def _require_legal_actual_lowering(
    descriptor: BufferDescriptor,
    *,
    planned: BackendKind,
    expected_actual: BackendKind,
    part_name: str,
) -> None:
    if planned is not BackendKind.VMM_SHAREABLE:
        raise RuntimeError(f"committed {part_name} planned backing does not match the admitted plan")
    if descriptor.backend_kind is not expected_actual:
        raise RuntimeError("committed actual backend is not the legal lowering of the admitted plan")
    if expected_actual is BackendKind.POSIX_SHM and descriptor.address_space is not AddressSpace.HOST:
        raise RuntimeError("SIM POSIX_SHM descriptors must use HOST address space")
    if expected_actual is BackendKind.VMM_SHAREABLE and descriptor.address_space is not AddressSpace.DEVICE:
        raise RuntimeError("ONBOARD VMM_SHAREABLE descriptors must use DEVICE address space")


def _require_exact_provider_owner(
    descriptor: BufferDescriptor,
    registry: EndpointRegistry,
    admitted_provider: EndpointRecord,
) -> None:
    try:
        owner = registry.owner_endpoint(bytes(descriptor.identity.owner_instance_id))
    except EndpointResolveError as exc:
        raise RuntimeError("BufferDescriptor owner is not the admitted Provider") from exc
    if owner.identity != admitted_provider.identity:
        raise RuntimeError("BufferDescriptor owner is not the admitted Provider")


def _validate_allocation_owner(
    result: RegionAllocationResult, registry: EndpointRegistry, admitted_provider: EndpointRecord
) -> None:
    payload = result.export_descriptor.payload
    counter = result.export_descriptor.counter
    if not isinstance(payload, BufferDescriptor) or not isinstance(counter, BufferDescriptor):
        raise RuntimeError("committed export descriptors must be BufferDescriptor")
    if bytes(payload.identity.owner_instance_id) != bytes(counter.identity.owner_instance_id):
        raise RuntimeError("PAYLOAD and COUNTER must share one owner nonce")
    _require_exact_provider_owner(payload, registry, admitted_provider)


def validate_committed_region_allocation(  # noqa: PLR0912
    plan: BackendPlan,
    spec: RegionAllocationSpec,
    result: RegionAllocationResult,
    payload_view: RegionPartLocalView,
    counter_view: RegionPartLocalView,
    *,
    expected_backend_kind: BackendKind,
    expected_device_id: int | None,
) -> None:
    payload = result.export_descriptor.payload
    counter = result.export_descriptor.counter
    if payload.access is not AccessMode.READWRITE or counter.access is not AccessMode.READWRITE:
        raise RuntimeError("region BufferDescriptors must be READWRITE")
    if int(payload.identity.generation) != 1 or int(counter.identity.generation) != 1:
        raise RuntimeError("region BufferDescriptor generation must be 1")
    if payload.identity == counter.identity:
        raise RuntimeError("PAYLOAD and COUNTER identities must differ")
    if plan.payload.backend_kind is not spec.payload.planned_backing_kind:
        raise RuntimeError("committed PAYLOAD planned backing does not match the admitted spec")
    if plan.counter.backend_kind is not spec.counter.planned_backing_kind:
        raise RuntimeError("committed COUNTER planned backing does not match the admitted spec")
    _require_legal_actual_lowering(
        payload,
        planned=plan.payload.backend_kind,
        expected_actual=expected_backend_kind,
        part_name="PAYLOAD",
    )
    _require_legal_actual_lowering(
        counter,
        planned=plan.counter.backend_kind,
        expected_actual=expected_backend_kind,
        part_name="COUNTER",
    )
    if int(payload.nbytes) != int(spec.payload.logical_bytes):
        raise RuntimeError("committed PAYLOAD logical_bytes do not match the admitted spec")
    if int(counter.nbytes) != int(spec.counter.logical_bytes):
        raise RuntimeError("committed COUNTER logical_bytes do not match the admitted spec")
    if expected_backend_kind is BackendKind.POSIX_SHM:
        if _posix_token_from_descriptor(payload) == _posix_token_from_descriptor(counter):
            raise RuntimeError("POSIX shm tokens must be distinct")
    elif expected_backend_kind is BackendKind.VMM_SHAREABLE:
        payload_device, payload_handle, _payload_mapping = _vmm_shareable_facts(payload)
        counter_device, counter_handle, counter_mapping = _vmm_shareable_facts(counter)
        if int(payload_handle) == int(counter_handle):
            raise RuntimeError("committed VMM shareable handles must be distinct")
        if expected_device_id is not None and (
            int(payload_device) != int(expected_device_id) or int(counter_device) != int(expected_device_id)
        ):
            raise RuntimeError("committed VMM device_id is outside this worker's device namespace")
        if int(counter_mapping) < _align_up(int(counter.nbytes), _COUNTER_BASE_ALIGNMENT):
            raise RuntimeError("COUNTER VMM mapping_bytes must cover 64-byte alignment")
    if payload_view.part is not RegionPartKind.PAYLOAD or counter_view.part is not RegionPartKind.COUNTER:
        raise RuntimeError("committed local views must be PAYLOAD then COUNTER")
    if int(payload_view.logical_bytes) != int(spec.payload.logical_bytes):
        raise RuntimeError("committed PAYLOAD local view bytes do not match the admitted spec")
    if int(counter_view.logical_bytes) != int(spec.counter.logical_bytes):
        raise RuntimeError("committed COUNTER local view bytes do not match the admitted spec")
    try:
        validate_independent_local_views(payload_view, counter_view)
    except ValueError as exc:
        raise RuntimeError(str(exc) or "committed local views are not independent") from exc


def _record_for(ctx: MaterializationContext, endpoint: Any) -> EndpointRecord:
    try:
        return ctx.registry.record_for(endpoint)
    except ValueError as exc:
        raise MaterializationRefusal(RefusalReason.REGISTRY_MISMATCH, str(exc)) from exc


def _select_host_vmm_copy_access(
    part: RegionPartPlan,
    provider: EndpointRecord,
    consumer: EndpointRecord,
    mapping: Any,
) -> HostVmmCopyAccess:
    _validate_part(part, provider, consumer)
    return HostVmmCopyAccess.from_mapping(mapping)


def _validate_registry_matches_worker(ctx: MaterializationContext) -> None:
    worker_instance_id = getattr(ctx.worker, "_owner_instance_id", None)
    worker_epoch = getattr(ctx.worker, "_endpoint_registry_epoch", None)
    if worker_instance_id != ctx.registry.session_instance_id or worker_epoch != ctx.registry.registry_epoch:
        raise MaterializationRefusal(
            RefusalReason.REGISTRY_MISMATCH,
            "Region materialization requires a registry from the current worker endpoint epoch",
        )
    validator = getattr(ctx.worker, "_validate_endpoint_registry", None)
    if callable(validator):
        try:
            members = (
                tuple(ctx.registry._record_for(identity) for identity in ctx.plan.ordered_members)
                if isinstance(ctx.plan, BackendPlan)
                else ()
            )
            validator(ctx.registry, members)
        except EndpointResolveError as error:
            reason = (
                RefusalReason.MPI_SESSION_UNAVAILABLE
                if error.reason is EndpointResolveReason.MPI_SESSION_UNAVAILABLE
                else RefusalReason.REGISTRY_MISMATCH
            )
            raise MaterializationRefusal(reason, str(error)) from error
        except ValueError as error:
            raise MaterializationRefusal(RefusalReason.REGISTRY_MISMATCH, str(error)) from error


def _validate_part(part: RegionPartPlan, provider: EndpointRecord, consumer: EndpointRecord) -> None:
    if part.backend_kind is not BackendKind.VMM_SHAREABLE:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_BACKEND_KIND,
            "Only VMM_SHAREABLE-backed worker-chip region parts are supported",
        )
    attachments = {attachment.member: attachment for attachment in part.attachments}
    if len(attachments) != len(part.attachments) or set(attachments) != {provider.identity, consumer.identity}:
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_ATTACHMENT,
            "Part attachments must match exactly the provider and host consumer",
        )
    _validate_provider_attachment(attachments[provider.identity])
    _validate_consumer_attachment(attachments[consumer.identity], part.part)


def _validate_provider_attachment(attachment: MemberAttachmentPlan) -> None:
    if (
        attachment.role is not AttachmentRole.PROVIDER
        or attachment.adapter_kind is not None
        or attachment.adapter_profile is not None
    ):
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_ATTACHMENT,
            "Provider attachment must be a bare PROVIDER attachment",
        )


def _validate_consumer_attachment(attachment: MemberAttachmentPlan, part: PlannedRegionPartKind) -> None:
    adapter = (attachment.adapter_kind, attachment.adapter_profile)
    host_copy = (AdapterKind.OWNER_DELEGATED_COPY, AdapterProfile.HOST_VMM_COPY)
    counter_map = (AdapterKind.DIRECT_MAP, AdapterProfile.HOST_SVM_MAP)
    if attachment.role is not AttachmentRole.CONSUMER or not (
        adapter == host_copy or (part is PlannedRegionPartKind.COUNTER and adapter == counter_map)
    ):
        raise MaterializationRefusal(
            RefusalReason.UNSUPPORTED_ATTACHMENT,
            f"Unsupported Host {part.value} attachment {adapter}",
        )
