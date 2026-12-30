# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Owner/consumer side of the Buffer ABI.

The three wire types — ``CanonicalIdentity``, ``BufferDescriptor`` and ``Tensor`` — are the C++
structs of ``buffer.h`` bound directly, so there is one definition of the layout and one validator
(``validate_tensor``) behind every boundary that builds or decodes one. This module re-exports them
and adds what is inherently host-side: ``Buffer``, which owns a POSIX shm, the constructors that wrap
a backing as one, and ``ImportRegistry``, the consumer's map-once cache. Transporting a ``Tensor``
is the TaskArgs mailbox blob's job and lives in ``task_args.h``, not here.

``CanonicalIdentity`` is fixed-length (opaque ``owner_instance_id`` + ``buffer_id`` + ``generation``)
so hashing and comparison cannot read past it whatever arrives on the wire. The owning worker's tree
path is **not** part of the identity: it is interned to a diagnostic ``owner_worker_path_id`` whose
side table lives only in the owning process.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import operator
import os
import struct
import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cache
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Literal, Protocol

from _task_interface import (  # pyright: ignore[reportMissingImports]
    OWNER_INSTANCE_ID_BYTES,
    AccessMode,
    AddressSpace,
    BackendKind,
    BufferDescriptor,
    CanonicalIdentity,
    DataType,
    Tensor,
    TensorArgType,
    TensorTransfer,
    _ImportBinding,
    _RegisteredImports,
    _StorageReceipt,
    read_args_from_blob,
)

from ._host_exports import HostMemfd, HostSharedMemory
from ._shared_memory import SharedMemoryAttachment
from .comm_domain import HostBufferMapping
from .comm_endpoints import (
    DEVICE_AICORE,
    DEVICE_AICPU,
    HOST_CPU,
    AdapterKind,
    AdapterProfile,
    BufferAccessQuery,
    DefaultRegionAccessService,
    EndpointDeployment,
    RegionAccessReasonCode,
    buffer_adapter_candidates,
)
from .host_ddr import HostMappingRegistry
from .wse_logical_address import l2_address, offset_global_address

__all__ = [
    "AccessMode",
    "AddressSpace",
    "TensorTransfer",
    "BackendKind",
    "Buffer",
    "BufferLocation",
    "HostTensorView",
    "FixedMemoryAddress",
    "BufferCapability",
    "BufferDescriptor",
    "CanonicalIdentity",
    "ImportContext",
    "ImportRegistry",
    "ImportedBuffer",
    "MappedArg",
    "MappedArgs",
    "Tensor",
    "buffer_reference",
    "capabilities_for_adapter",
    "create_host_shared_buffer",
    "host_ptr_nbytes",
    "intern_worker_path",
    "mint_owner_instance_id",
    "re_export",
    "remote_backing_identity",
    "remote_sidecar_tensor",
    "worker_path_for_id",
    "wrap_device_malloc",
    "wrap_fork_inherited",
    "wrap_vmm_window",
]


# Owner-side residency for the diagnostic worker path. Ids are process-local and meaningful only in
# the owning process: a consumer that cannot resolve one renders it as "<path#N>". Nothing routes,
# gates or keys on a path, so an unresolvable id is never an error. Id 0 means "no path".
_PATH_BY_ID: dict[int, str] = {0: ""}
_ID_BY_PATH: dict[str, int] = {"": 0}


def intern_worker_path(path: str) -> int:
    """The diagnostic id for ``path`` in this process, assigning one on first sight."""
    pid = _ID_BY_PATH.get(path)
    if pid is None:
        pid = len(_ID_BY_PATH)
        _ID_BY_PATH[path] = pid
        _PATH_BY_ID[pid] = path
    return pid


def worker_path_for_id(path_id: int) -> str:
    """``path_id`` rendered for humans; an id minted in another process has no local text."""
    return _PATH_BY_ID.get(int(path_id), f"<path#{int(path_id)}>")


# `owner_worker_path` is resolved through this module's intern table, which is process-local, so it
# hangs off the bound descriptor here rather than in the binding.
BufferDescriptor.owner_worker_path = property(
    lambda self: worker_path_for_id(self.owner_worker_path_id),
    doc="The owning worker's tree path, for diagnostics only; ``<path#N>`` when minted elsewhere.",
)


def mint_owner_instance_id() -> bytes:
    """A fresh opaque nonce, unique per owner incarnation (defends identity against ABA).

    Must stay a full-width random draw. It is the only thing separating two Workers' buffer_id spaces,
    so a structured value (timestamp/pid) would hand the same identity to two Workers constructed in
    one process within one second — a routine pattern (an L4 and its L3 built back to back).
    """
    return os.urandom(OWNER_INSTANCE_ID_BYTES)


_UINT64_MAX = (1 << 64) - 1


class BufferIdentityExhaustedError(RuntimeError):
    """The owner's uint64 buffer-id space cannot mint another identity."""


def _require_allocator_owner_nonce(nonce: object) -> bytes:
    if not isinstance(nonce, (bytes, bytearray)):
        raise TypeError("owner_instance_id must be bytes")
    value = bytes(nonce)
    if len(value) != 8 or value == b"\x00" * 8:
        raise ValueError("owner_instance_id must be a nonzero 8-byte nonce")
    return value


class EndpointBufferIdentityAllocator(Protocol):
    @property
    def owner_instance_id(self) -> bytes: ...

    def burn_identity(self) -> CanonicalIdentity: ...


class LocalEndpointBufferIdentityAllocator:
    """Thread-safe owner-scoped canonical Buffer identity allocator."""

    def __init__(self, owner_instance_id: bytes) -> None:
        self._owner_instance_id = _require_allocator_owner_nonce(owner_instance_id)
        self._lock = threading.Lock()
        self._next_buffer_id = 1

    @property
    def owner_instance_id(self) -> bytes:
        return self._owner_instance_id

    def burn_identity(self) -> CanonicalIdentity:
        with self._lock:
            buffer_id = self._next_buffer_id
            if buffer_id > _UINT64_MAX:
                raise BufferIdentityExhaustedError("buffer identity space exhausted")
            self._next_buffer_id = buffer_id + 1
        return CanonicalIdentity(self._owner_instance_id, buffer_id, 1)


def _shm_base_addr(shm: SharedMemory) -> int:
    """Mapped base address of ``shm``; valid until ``shm.close()``."""
    view = shm.buf
    assert view is not None
    exporter = ctypes.c_char.from_buffer(view)
    addr = ctypes.addressof(exporter)
    del exporter
    return addr


@dataclass(frozen=True)
class BufferLocation:
    """A live, process-local device context issued by ``Worker.device_location``.

    The context incarnation is opaque. A device ordinal alone is not a location;
    a location from another Worker or a forked process cannot authorize an address.
    """

    _source: _DeviceBufferSource = field(repr=False)

    @property
    def address_space(self) -> AddressSpace:
        return AddressSpace.DEVICE

    @property
    def device_id(self) -> int:
        return self._source.device_id


@dataclass
class _NativeRegistration:
    worker: Any
    capsule: object
    identity: CanonicalIdentity | None = None


@dataclass
class _SourceBufferRecord:
    snapshot: Buffer
    uses: int = 0
    native_worker: weakref.ReferenceType | None = None
    receipt: _StorageReceipt | None = None
    rollback: bool = False

    def live(self) -> bool:
        return self.receipt is None or (not self.rollback and self.receipt.live)


class _DeviceBufferSource:
    """Source registrations and accepted uses, independent of consumer import caches."""

    def __init__(self, allocator: EndpointBufferIdentityAllocator, device_id: int, alive: Callable[[], bool]):
        self.device_id = device_id
        self._allocator = allocator
        self._alive = alive
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._records: dict[CanonicalIdentity, _SourceBufferRecord] = {}

    def _check_process(self) -> None:
        # A mutex inherited while locked cannot be acquired in the forked child.
        if os.getpid() != self._pid:
            raise ValueError("Buffer source does not belong to this process")

    def _check_context(self) -> None:
        self._check_process()
        if not self._alive():
            raise ValueError("Buffer location is not a live device context in this process")

    def wrap(
        self, address: int, nbytes: int, access: AccessMode, *, native_owner: _NativeRegistration | None = None
    ) -> Buffer:
        self._check_process()
        if any(isinstance(value, bool) for value in (address, nbytes)):
            raise TypeError("Buffer.wrap requires integer address and nbytes")
        address, nbytes = operator.index(address), operator.index(nbytes)
        if address <= 0 or nbytes <= 0 or address + nbytes > 1 << 64:
            raise ValueError("Buffer.wrap requires a nonempty uint64 address range")
        if access not in (AccessMode.READ, AccessMode.WRITE, AccessMode.READWRITE):
            raise ValueError("Buffer.wrap requires a valid access grant")
        with self._lock:
            self._check_context()
            for record in tuple(self._records.values()):
                other = record.snapshot
                if address < other.base + other.nbytes and other.base < address + nbytes:
                    if record.receipt is not None:
                        if record.rollback and not record.uses and native_owner is not None and record.receipt.live:
                            record.receipt.release(native_owner.worker._chip_worker)
                        if record.receipt.inactive:
                            del self._records[other.identity]
                            continue
                    raise ValueError("Buffer.wrap range overlaps a live Buffer; derive another Tensor view")
            identity = self._allocator.burn_identity()
            handle = wrap_device_malloc(
                address,
                nbytes,
                bytes(identity.owner_instance_id),
                int(identity.buffer_id),
                generation=int(identity.generation),
                access=access,
            )
            snapshot = replace(handle)
            snapshot.freeze_descriptor()
            record = _SourceBufferRecord(snapshot)
            handle._source_registration = (self, identity)
            if native_owner is None:
                self._records[identity] = record
                return handle
            worker = native_owner.worker
            record.native_worker = weakref.ref(worker)
            receipt = record.receipt = _StorageReceipt()
            record.rollback = True
            try:
                self._records[identity] = record
                worker._chip_worker._adopt_device_storage(native_owner.capsule, address, nbytes, receipt)
                # Publish the rollback key before unlocking can interrupt handle delivery.
                native_owner.identity = identity
                record.rollback = False
                return handle
            except BaseException as primary:
                if native_owner.identity is not None:
                    raise
                record.rollback = True
                try:
                    if receipt.live:
                        receipt.release(worker._chip_worker)
                except BaseException as cleanup:
                    raise primary from cleanup
                if receipt.inactive:
                    self._records.pop(identity, None)
                raise

    def validate(self, identity: CanonicalIdentity, descriptor: BufferDescriptor) -> None:
        self._check_process()
        with self._lock:
            self._check_context()
            record = self._records.get(identity)
            if record is None or not record.live():
                raise ValueError("Buffer source registration is released")
            if descriptor != record.snapshot.to_descriptor():
                raise ValueError("Buffer descriptor does not match its source registration")

    def acquire(self, args: Any, attached: set[CanonicalIdentity]) -> list[Buffer]:
        """Validate every named source before reserving any; no backing bytes are read."""
        self._check_process()
        with self._lock:
            self._check_context()
            found = {}
            for index in range(args.tensor_count()):
                desc = args.tensor(index).buffer
                record = self._records.get(desc.identity)
                if record is None or not record.live():
                    if record is not None or desc.identity in attached:
                        raise ValueError("Buffer source registration is released")
                    continue
                if desc != record.snapshot.to_descriptor():
                    raise ValueError("Buffer descriptor does not match its source registration")
                found[desc.identity] = record
            for record in found.values():
                record.uses += 1
            return [record.snapshot for record in found.values()]

    def release(self, identities: Iterable[CanonicalIdentity]) -> None:
        self._check_process()
        with self._lock:
            for identity in identities:
                self._records[identity].uses -= 1

    def live(self, identity: CanonicalIdentity) -> bool:
        self._check_process()
        with self._lock:
            record = self._records.get(identity)
            return record is not None and record.live()

    def rollback_registration(self, identity: CanonicalIdentity) -> None:
        self._check_process()
        with self._lock:
            record = self._records.get(identity)
            if record is None:
                return
            record.rollback = True
        # Reacquire a valid Worker lease outside the source lock. A refused
        # close leaves the registration unavailable until an overlapping retry.
        self.close(identity)

    def close(self, identity: CanonicalIdentity) -> None:
        self._check_process()
        with self._lock:
            record = self._records.get(identity)
            if record is None:
                return
            if record.uses:
                raise RuntimeError("Buffer has in-flight or unproven device uses; close is not a device fence")
            if record.native_worker is None:
                del self._records[identity]
                return
            worker = record.native_worker()
        # Take the lifecycle lease before the source lock, as submission does.
        # A new use or a concurrent close may have won in between.
        if worker is None:
            raise RuntimeError("Native storage Worker is no longer available")
        with worker._operation_lease("release_device_storage"), self._lock:
            if identity not in self._records:
                return
            self._check_context()
            if record.uses:
                raise RuntimeError("Buffer has in-flight or unproven device uses; close is not a device fence")
            assert record.receipt is not None
            record.receipt.release(worker._chip_worker)
            del self._records[identity]


class _HostBufferRegistry:
    """Local Host DDR owners share the Worker's live table and lock without retaining the Worker."""

    def __init__(self, lock, live: dict[CanonicalIdentity, Buffer]):
        self._lock = lock
        self._live = live

    def register(self, buffer: Buffer) -> None:
        with self._lock:
            buffer._host_registration = _HostRegistration(weakref.ref(self), buffer.identity, weakref.ref(buffer))
            self._live[buffer.identity] = buffer

    def owns(self, host: _HostRegistration, buffer: Buffer, identity: CanonicalIdentity) -> bool:
        if host.registry() is not self or not host.is_original(buffer) or host.identity != identity:
            return False
        # After direct close the original handle may still owe import cleanup.
        with self._lock:
            return self._live.get(identity) is buffer or (buffer.closed and buffer.shm is None)

    def retire(self, buffer: Buffer, identity: CanonicalIdentity) -> None:
        with self._lock:
            if self._live.get(identity) is buffer:
                del self._live[identity]


@dataclass(eq=False)
class _HostRegistration:
    registry: weakref.ReferenceType[_HostBufferRegistry]
    identity: CanonicalIdentity
    handle: weakref.ReferenceType[Buffer]
    pid: int = field(default_factory=os.getpid, init=False)
    closed_directly: bool = False
    imports_released: bool = False

    def is_original(self, buffer: Buffer) -> bool:
        # A closed handle has dropped both the mapping and its shared memory.
        if self.pid != os.getpid():
            raise ValueError("Host Buffer belongs to another process")
        return self.handle() is buffer


@dataclass
class Buffer:
    """A backing handle: owns shared host memory or names registered device storage."""

    identity: CanonicalIdentity
    address_space: AddressSpace
    access: AccessMode
    backend_kind: BackendKind
    nbytes: int
    body: bytes = b""
    owner_worker_path_id: int = 0
    shm: SharedMemory | SharedMemoryAttachment | None = None
    base: int = 0
    # Public logical ID on the owning parent. Only its private registry snapshot
    # records the dense slot used for dispatch, copy and release.
    owner_worker_id: int = 0
    closed: bool = False
    # Owner-side only: whether the backing's name has actually been removed. Distinct from `closed`,
    # which is the derivation gate — a close() whose unlink raised leaves this false so a retry
    # attempts the unlink again.
    unlinked: bool = False
    _remote_ref: tuple[int, int] | None = field(default=None, compare=False, repr=False)
    _owner_slot: int = field(default=0, compare=False, repr=False)
    # Set only on a Buffer whose descriptor fields are final for the rest of its life — private
    # handles such as `_DeviceBufferSource` snapshots, `Worker._record_device_alloc`, and
    # `Worker.make_tensor_arg`. `init=False` keeps `replace()` from carrying it onto a copy, so a
    # handle a caller still holds derives a fresh descriptor on every call and a field it changes
    # stays visible to the provenance comparison that rejects it.
    _descriptor: BufferDescriptor | None = field(default=None, init=False, compare=False, repr=False)
    _fork_storages: weakref.WeakValueDictionary | None = field(default=None, init=False, compare=False, repr=False)
    _fork_owner: Any = field(default=None, init=False, compare=False, repr=False)
    _fork_file: tuple[bytes, bytes, int] | None = field(default=None, init=False, compare=False, repr=False)

    _source_registration: tuple[_DeviceBufferSource, CanonicalIdentity] | None = field(
        default=None, init=False, compare=False, repr=False
    )

    _host_registration: _HostRegistration | None = field(default=None, init=False, compare=False, repr=False)
    _release_mpi_imports: Any = field(default=None, init=False, compare=False, repr=False)
    _host_lock: Any = field(default_factory=threading.RLock, init=False, compare=False, repr=False)

    _mapping_registration: tuple[HostMappingRegistry, CanonicalIdentity] | None = field(
        default=None, init=False, compare=False, repr=False
    )

    def host_view(self) -> memoryview:
        """Export Host bytes. Release this view (and its derivatives) before closing storage.

        The export retains the underlying mapping; close refuses while exports exist.
        CPU writes must finish before submitting readers of mapped device views.
        """
        with self._pin_host_mapping() as view:
            if self.access not in (AccessMode.READ, AccessMode.READWRITE):
                raise ValueError("host_view requires a readable Host grant")
            return view.toreadonly() if self.access == AccessMode.READ else view[:]

    def _host_window_backing(self):
        """Resolve a whole read/write Host allocation. Only its owner can lend it."""
        with self._host_lock:
            shm = self.shm
            if (
                self.closed
                or self.address_space != AddressSpace.HOST
                or self.access != AccessMode.READWRITE
                or not isinstance(shm, HostSharedMemory)
                or self.nbytes != shm.size
            ):
                raise ValueError("window_buffers require whole, live read/write Host Buffers")
            if isinstance(shm, HostMemfd):
                fd = shm.fileno()
                name = b""
                valid = self.backend_kind == BackendKind.SHARED_FD_SLICE and self.body == struct.pack(
                    "<IIQ", os.getpid(), fd, 0
                )
            else:
                fd = shm._fd
                name = shm.name.encode()
                valid = self.backend_kind == BackendKind.POSIX_SHM and self.body == name
            if not valid:
                raise ValueError("window_buffers require the original Host Buffer backing")
            info = os.fstat(fd)
            return name, fd, info.st_dev, info.st_ino

    def _pin_host_mapping(self) -> memoryview:
        """Pin local storage for a caller that has checked its transfer direction."""
        if self.shm is not None and hasattr(self.shm, "_check_pid"):
            self.shm._check_pid()
        with self._host_lock:
            if self.closed or self.address_space != AddressSpace.HOST or self.shm is None:
                raise ValueError("host_view requires live local Host storage")
            if not 0 <= self.nbytes <= self.shm.size:
                raise ValueError("Host buffer extent exceeds local storage")
            memory = self.shm.buf
            if memory is None:
                raise ValueError("host_view requires live local Host storage")
            return memory[: self.nbytes]

    @classmethod
    def wrap(
        cls, *, address: int, nbytes: int, location: BufferLocation, access: AccessMode = AccessMode.READWRITE
    ) -> Buffer:
        """Register caller-owned device storage without attaching it to a consumer.

        The caller guarantees the real device, capacity, stable address and allocation
        lifetime through every use and recovery. No allocation owner is retained.
        Only local device contexts are supported; HOST and remote wrapping are refused.
        ``close()`` revokes this registration without freeing the address.
        """
        if not isinstance(location, BufferLocation) or not isinstance(location._source, _DeviceBufferSource):
            raise TypeError("Buffer.wrap requires a live BufferLocation from a device context")
        return location._source.wrap(address, nbytes, access)

    def freeze_descriptor(self) -> None:
        """Derive the descriptor once and answer every later `to_descriptor()` from it.

        Valid only on a Buffer no other reference can reach: a field changed afterwards would not
        reach the descriptor.
        """
        self._descriptor = self.to_descriptor()

    def to_descriptor(self) -> BufferDescriptor:
        """The wire descriptor for this backing — what a consumer needs to resolve it."""
        if self.closed:
            raise ValueError(f"Buffer: cannot derive a descriptor from a released buffer ({self.identity})")
        if self._descriptor is not None:
            return self._descriptor
        descriptor = BufferDescriptor(
            identity=self.identity,
            address_space=self.address_space,
            owner_worker_path_id=self.owner_worker_path_id,
            access=self.access,
            backend_kind=self.backend_kind,
            nbytes=self.nbytes,
            body=self.body,
        )
        if self._source_registration is not None:
            source, identity = self._source_registration
            source.validate(identity, descriptor)
        return descriptor

    def tensor(
        self,
        shapes: Iterable[int],
        dtype: int | DataType,
        strides: Iterable[int] | None = None,
        byte_offset: int = 0,
    ) -> Tensor:
        """Compatibility forwarding to ``Tensor(self, shapes=shapes, dtype=dtype, ...)``.

        ``shapes`` and ``strides`` are each consumed once, so any iterable of ints will do.
        ``strides`` default to contiguous (row-major) — ``buffer.tensor(shape, dtype)`` names the
        whole buffer as a contiguous view; pass explicit element strides for a strided view.
        ``byte_offset`` must be a multiple of the dtype size (checked at construction).
        ``dtype`` accepts a ``DataType`` enum or its int value.
        Transfer requests belong to ``TaskArgs.add_tensor(..., transfer=...)``.
        """
        # Tensor(Buffer, ...) rejects None for shapes/dtype and non-uint64_t byte_offset in
        # nanobind before calling to_descriptor(), while strides=None is valid. Guard those
        # exact conditions (and exact Buffer type) here so invalid arguments and Buffer
        # subclasses preserve Tensor(self, ...) error/validation semantics, while keeping
        # valid-argument Buffer calls on the direct BufferDescriptor.tensor() fast path.
        if (
            type(self) is Buffer
            and shapes is not None
            and dtype is not None
            and type(byte_offset) is int
            and 0 <= byte_offset <= 0xFFFFFFFFFFFFFFFF
        ):
            return self.to_descriptor().tensor(shapes, dtype, strides, byte_offset)
        return Tensor(self, shapes=shapes, dtype=dtype, strides=strides, byte_offset=byte_offset)

    def close(self) -> None:
        """Release owned backing after exports and accepted uses have retired.

        A failed unregister retains the sealed backing for cleanup retry. A busy
        refusal leaves healthy storage available; close is not a device fence.
        """
        host = self._close_backing(direct=True)
        if host is not None and (registry := host.registry()) is not None:
            registry.retire(self, host.identity)

    def _close_backing(self, *, direct: bool = False) -> _HostRegistration | None:
        """A direct close may retry retirement, but must not bypass a Worker's pending import cleanup."""
        host = self._host_registration
        if host is not None and not host.is_original(self):
            raise ValueError("Host Buffer close requires the original handle")
        if isinstance(self.shm, HostBufferMapping):
            raise ValueError("Host domain buffers borrow shared memory; use domain.release()")
        registration = self._mapping_registration
        admission = contextlib.nullcontext()
        if registration is not None:
            registration[0]._check_pid()
            admission = registration[0].release_admission()
        if (check_pid := getattr(self.shm, "_check_pid", None)) is not None:
            check_pid()
        # Distributed admission precedes the Buffer lock: an active callback may
        # need host_view() before it can leave the submission serializer.
        with admission, self._host_lock:
            if host is not None and self.closed and self.shm is None:
                return host if host.closed_directly else None
            if registration is not self._mapping_registration:
                raise RuntimeError("Host registration changed during close; retry after submission")
            if self._mapping_registration is not None:
                registry, identity = self._mapping_registration
                registry.check_unused(identity)
            if self.shm is not None and hasattr(self.shm, "seal"):
                self.shm.seal()
            if self._mapping_registration is not None:
                registry.close(identity)
            if self._release_mpi_imports is not None:
                self._release_mpi_imports(self.identity)
                self._release_mpi_imports = None
            if self._source_registration is not None:
                source, identity = self._source_registration
                source.close(identity)
            self.closed = True
            shm = self.shm
            if shm is None:
                return None
            try:
                shm.close()
            finally:
                if not self.unlinked and not isinstance(shm, SharedMemoryAttachment):
                    shm.unlink()
                    self.unlinked = True
            if host is not None:
                host.closed_directly = direct
                self._mapping_registration = None
            self.shm = None
        return host


@contextmanager
def _owned_host_release(buffer_ref):
    buffer = buffer_ref()
    if buffer is None:
        yield
        return
    with buffer._host_lock:
        if buffer._mapping_registration is not None:
            registry, identity = buffer._mapping_registration
            registry.check_unregistered(identity)
        yield


def create_host_fd_buffer(
    identity: CanonicalIdentity, nbytes: int, access: AccessMode = AccessMode.READWRITE, fd: int | None = None
) -> Buffer:
    """Create an owner or a forwarding rank's independent reference to the same anonymous file."""
    if nbytes <= 0:
        raise ValueError("Host FD size must be positive")
    shm = HostMemfd(nbytes, fd)
    try:
        buffer = Buffer(
            identity=identity,
            address_space=AddressSpace.HOST,
            access=access,
            backend_kind=BackendKind.SHARED_FD_SLICE,
            nbytes=nbytes,
            body=struct.pack("<IIQ", os.getpid(), shm.fileno(), 0),
            shm=shm,
            base=_shm_base_addr(shm),
            unlinked=True,
        )
        buffer_ref = weakref.ref(buffer)
        shm._release_guard = lambda: _owned_host_release(buffer_ref)
        return buffer
    except BaseException:
        shm.close()
        raise


def create_host_shared_buffer(
    nbytes: int,
    owner_instance_id: bytes,
    buffer_id: int,
    owner_worker_path: str = "",
    generation: int = 1,
    access: AccessMode = AccessMode.READWRITE,
) -> Buffer:
    """Allocate a POSIX-shm host backing and wrap it as an owner ``Buffer`` (backend POSIX_SHM).

    The backend body is the shm name (UTF-8); the consumer maps it by name in ``ImportRegistry``.
    """
    if nbytes <= 0:
        raise ValueError(f"create_host_shared_buffer: nbytes must be positive, got {nbytes}")
    shm = HostSharedMemory(create=True, size=nbytes)
    identity = CanonicalIdentity(owner_instance_id, buffer_id, generation)
    buffer = Buffer(
        identity=identity,
        owner_worker_path_id=intern_worker_path(owner_worker_path),
        address_space=AddressSpace.HOST,
        access=access,
        backend_kind=BackendKind.POSIX_SHM,
        nbytes=nbytes,
        body=shm.name.encode("utf-8"),
        shm=shm,
        base=_shm_base_addr(shm),
    )
    buffer_ref = weakref.ref(buffer)
    shm._release_guard = lambda: _owned_host_release(buffer_ref)
    return buffer


@dataclass(frozen=True)
class FixedMemoryAddress:
    """Byte address within a platform-owned window. The owning Worker retains its backing."""

    _window: Buffer = field(repr=False)
    _offset: int = 0
    _global_base: int | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._window.closed:
            raise ValueError("fixed memory window is closed")
        if not 0 <= self._offset <= self._window.nbytes:
            raise ValueError("address exceeds the fixed memory window")

    @property
    def identity(self) -> CanonicalIdentity:
        """The window's registered identity, shared by every byte offset."""
        return self._window.identity

    @property
    def base(self) -> int:
        """The address on the owning device."""
        return self._window.base + self._relative_offset(0)

    @property
    def global_addr(self) -> int:
        """The 64-bit WSE inter-Device logical address, not a native pointer."""
        offset = self._relative_offset(0)
        if self._global_base is None:
            raise NotImplementedError("this fixed memory window has no WSE global address")
        return offset_global_address(self._global_base, offset, self._window.nbytes)

    @property
    def l2_addr(self) -> int:
        """The owning Device's WSE logical address for URMA operands, not a native pointer."""
        return l2_address(self.global_addr)

    @property
    def nbytes(self) -> int:
        """Number of bytes from this address to the end of the window."""
        return self._window.nbytes - self._relative_offset(0)

    def _relative_offset(self, byte_offset: int) -> int:
        if self._window.closed:
            raise ValueError("fixed memory window is closed")
        offset = operator.index(byte_offset)
        if offset < 0 or offset > self._window.nbytes - self._offset:
            raise ValueError("byte offset exceeds the fixed memory window")
        return self._offset + offset

    def __add__(self, byte_offset: int) -> FixedMemoryAddress:
        return FixedMemoryAddress(self._window, self._relative_offset(byte_offset), self._global_base)

    def tensor(
        self,
        shapes: Iterable[int],
        dtype: int | DataType,
        strides: Iterable[int] | None = None,
        byte_offset: int = 0,
    ) -> Tensor:
        """Construct a Tensor with the whole backing descriptor and the accumulated byte offset."""
        return self._window.tensor(shapes, dtype, strides, self._relative_offset(byte_offset))


def re_export(source: BufferDescriptor) -> Buffer:
    """Forward a local descriptor with its original identity, bounds and access.

    The forwarding handle has no local mapping. The compute leaf materializes
    the backing lazily. Direct MPI Host imports register their windows separately.
    """
    return Buffer(
        identity=source.identity,
        owner_worker_path_id=source.owner_worker_path_id,
        address_space=source.address_space,
        access=source.access,
        backend_kind=source.backend_kind,
        nbytes=source.nbytes,
        body=source.body,
        shm=None,
        base=0,
    )


def _wrap_heap_allocation(
    address: int, descriptor: BufferDescriptor | None, identity: CanonicalIdentity, owner_worker_path: str
) -> Buffer:
    if descriptor is None:
        return wrap_fork_inherited(
            0,
            0,
            bytes(identity.owner_instance_id),
            int(identity.buffer_id),
            owner_worker_path,
            generation=int(identity.generation),
            access=AccessMode.READWRITE,
            backend_kind=BackendKind.FORK_SHM,
        )
    handle = re_export(descriptor)
    handle.base = address
    handle.owner_worker_path_id = intern_worker_path(owner_worker_path)
    return handle


def buffer_reference(
    backing: Buffer | BufferDescriptor, *, owner_worker_id: int = 0, remote_ref: tuple[int, int] | None = None
) -> Buffer:
    """Name an existing backing without an endpoint address or allocation ownership."""
    descriptor = backing.to_descriptor() if isinstance(backing, Buffer) else backing
    return Buffer(
        identity=descriptor.identity,
        address_space=descriptor.address_space,
        access=descriptor.access,
        backend_kind=BackendKind.REMOTE_SIDECAR,
        nbytes=descriptor.nbytes,
        owner_worker_id=owner_worker_id,
        _remote_ref=remote_ref,
    )


def remote_backing_identity(owner_worker_id: int, buffer_id: int, generation: int) -> CanonicalIdentity:
    """The protocol-derived identity of an ordinary remote allocation.

    The owning worker's ID supplies the nonce for the L4 placeholder and
    the scheduler's view of a peer allocation. Each imported mapping can
    have a separate local identity and access grant.
    """
    oid = int(owner_worker_id).to_bytes(OWNER_INSTANCE_ID_BYTES, "little")
    # A HOST_INLINE placeholder has no backing and so no generation of its own; 0 is the reserved
    # "uninitialized" value a decoder rejects, so it carries the initial generation instead.
    return CanonicalIdentity(oid, int(buffer_id), int(generation) or 1)


def remote_sidecar_tensor(
    shapes: tuple[int, ...],
    dtype: int,
    nbytes: int,
    owner_worker_id: int,
    buffer_id: int,
    generation: int,
    address_space: AddressSpace,
    byte_offset: int = 0,
) -> Tensor:
    """Build a ``REMOTE_SIDECAR`` ``Tensor`` for a task arg destined for a remote worker.

    An arg passed L4→remote-L3 cannot be materialized from a local backing — the data lives on another
    machine and travels via the remote transport. Its descriptor therefore carries ``backend_kind =
    REMOTE_SIDECAR`` (a consumer decode-rejects a local materialize; the authoritative remote
    descriptor rides in the per-task RemoteTaskArgsSidecar). The identity encodes the remote buffer
    (``owner_worker_id`` folded into the opaque nonce, plus ``buffer_id`` / ``generation``) so
    dependency inference and routing stay stable across the hop.

    For an imported window, ``nbytes`` is its exclusive end and ``byte_offset`` is the view origin.
    Both are measured from the start of the owner's allocation. The sidecar carries the view range.

    This placeholder is what the remote L3 wire carries verbatim as the task's per-argument record.
    """
    descriptor = BufferDescriptor(
        identity=remote_backing_identity(owner_worker_id, buffer_id, generation),
        owner_worker_path_id=intern_worker_path(f"remote/{owner_worker_id}"),
        address_space=address_space,
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.REMOTE_SIDECAR,
        nbytes=nbytes,
        body=b"",
    )
    return descriptor.tensor(shapes, int(dtype), None, byte_offset)


def wrap_fork_inherited(
    data_ptr: int,
    nbytes: int,
    owner_instance_id: bytes,
    buffer_id: int,
    owner_worker_path: str = "",
    generation: int = 1,
    access: AccessMode = AccessMode.READ,
    backend_kind: BackendKind = BackendKind.FORK_COW,
) -> Buffer:
    """Wrap a Host address as a ``Buffer`` for its owner or forked children.

    ``OWNER_HOST`` is local to the owning process. Direct L2 can use it in process and Direct MPI
    stages its bytes. A forked child cannot import this address.

    Memory allocated before the children were forked is present in every child at the *same* virtual
    address; the backend body is that base VA (u64 LE) and the consumer materializes to the same VA
    with no mapping and no copy. ``backend_kind`` states which mmap the caller actually holds, and is
    a classification the caller must make rather than something inferred from ``access``:

    * ``FORK_SHM`` — ``MAP_SHARED`` (e.g. a ``torch.Tensor.share_memory_()``): a child's writes land
      in the pages the parent reads, so it can serve as an OUTPUT. Any ``access`` is legal.
    * ``FORK_COW`` — plain ``MAP_PRIVATE``: copy-on-write, so a child's first write splits the page
      into a private copy the parent never sees. ``access`` must be ``READ``; the descriptor's
      validator rejects anything else.

    The two are not interchangeable and neither implies an ``access``: a ``MAP_SHARED`` backing
    granted READ only is a legal, expressible combination.
    """
    identity = CanonicalIdentity(owner_instance_id, buffer_id, generation)
    return Buffer(
        identity=identity,
        owner_worker_path_id=intern_worker_path(owner_worker_path),
        address_space=AddressSpace.HOST,
        access=access,
        backend_kind=backend_kind,
        nbytes=nbytes,
        body=int(data_ptr).to_bytes(8, "little"),
        shm=None,
        base=int(data_ptr),
    )


def host_ptr_nbytes(obj: Any) -> tuple[int, int]:
    """Host address + byte length of a copy_to/copy_from buffer, without importing torch.

    A torch tensor is read via its ``data_ptr`` / ``numel`` / ``element_size`` (duck-typed); any other
    object goes through the buffer protocol and must be writable so its backing address is stable for
    the duration of the synchronous copy.
    """
    if hasattr(obj, "data_ptr") and hasattr(obj, "numel") and hasattr(obj, "element_size"):
        return int(obj.data_ptr()), int(obj.numel()) * int(obj.element_size())
    mv = memoryview(obj)
    if mv.readonly:
        raise TypeError("copy_to/copy_from host buffer must be a torch tensor or a writable buffer")
    return ctypes.addressof((ctypes.c_char * mv.nbytes).from_buffer(obj)), mv.nbytes


def wrap_device_malloc(
    device_ptr: int,
    nbytes: int,
    owner_instance_id: bytes,
    buffer_id: int,
    owner_worker_path: str = "",
    generation: int = 1,
    access: AccessMode = AccessMode.READWRITE,
    owner_worker_id: int = 0,
) -> Buffer:
    """Wrap a device pointer (from a worker device malloc) as a ``DEVICE_MALLOC`` ``Buffer``.

    The backend body is the device pointer (u64 LE); the consumer materializes to that pointer with no
    mapping. The pointer is valid only on the chip that allocated it, so a tensor over this buffer must be
    dispatched only to that chip (a topology invariant, as for the former ``child_memory`` tensor).
    ``owner_worker_id`` records which next-level worker the backing lives on for free/copy provenance.
    """
    identity = CanonicalIdentity(owner_instance_id, buffer_id, generation)
    return Buffer(
        identity=identity,
        owner_worker_path_id=intern_worker_path(owner_worker_path),
        address_space=AddressSpace.DEVICE,
        access=access,
        backend_kind=BackendKind.DEVICE_MALLOC,
        nbytes=nbytes,
        body=int(device_ptr).to_bytes(8, "little"),
        shm=None,
        base=int(device_ptr),
        owner_worker_id=int(owner_worker_id),
    )


def wrap_vmm_window(
    device_ptr: int,
    nbytes: int,
    owner_instance_id: bytes,
    buffer_id: int,
    owner_worker_path: str = "",
    generation: int = 1,
    access: AccessMode = AccessMode.READWRITE,
    owner_worker_id: int = 0,
) -> Buffer:
    """Wrap an address in a comm-domain or fixed device window as a ``VMM_WINDOW`` buffer.

    The owner rank selects the chip that resolves a tensor backed by this device VA. A comm domain
    reclaims its slices at ``release_domain``. The Worker closes its fixed device windows on teardown.
    """
    identity = CanonicalIdentity(owner_instance_id, buffer_id, generation)
    return Buffer(
        identity=identity,
        owner_worker_path_id=intern_worker_path(owner_worker_path),
        address_space=AddressSpace.DEVICE,
        access=access,
        backend_kind=BackendKind.VMM_WINDOW,
        nbytes=nbytes,
        body=int(device_ptr).to_bytes(8, "little"),
        shm=None,
        base=int(device_ptr),
        owner_worker_id=int(owner_worker_id),
    )


def _wrap_vmm_shareable(
    device_ptr: int,
    nbytes: int,
    device_id: int,
    mapping_bytes: int,
    shareable_handle: int,
    identity: CanonicalIdentity,
    owner_worker_path: str = "",
    owner_worker_id: int = 0,
) -> Buffer:
    """Wrap an already-exported shareable VMM mapping as a Region-private ``VMM_SHAREABLE`` ``Buffer``.

    ``identity`` is the caller-supplied canonical identity; this helper does not mint a nonce or
    buffer id. The body is the 24-byte overlay ``device_id``, reserved 0, ``shareable_handle``,
    ``mapping_bytes``. ``nbytes`` is the logical footprint and is not replaced by the mapping span.
    ``shm`` stays ``None``: physical VMM release stays with the caller. ``device_ptr`` is the
    provider-local base and may be 0.
    """
    body = (
        int(device_id).to_bytes(4, "little", signed=True)
        + (0).to_bytes(4, "little")
        + int(shareable_handle).to_bytes(8, "little")
        + int(mapping_bytes).to_bytes(8, "little")
    )
    return Buffer(
        identity=identity,
        owner_worker_path_id=intern_worker_path(owner_worker_path),
        address_space=AddressSpace.DEVICE,
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.VMM_SHAREABLE,
        nbytes=int(nbytes),
        body=body,
        shm=None,
        base=int(device_ptr),
        owner_worker_id=int(owner_worker_id),
    )


def _descriptor_delta(a: BufferDescriptor, b: BufferDescriptor) -> str:
    """The fields on which two descriptors differ, as ``name: old -> new``.

    A whole ``repr`` of both would carry a 32-byte body twice for what is usually a one-field
    disagreement, and the reader still has to diff them by eye.
    """
    fields = (
        ("nbytes", a.nbytes, b.nbytes),
        ("access", a.access, b.access),
        ("backend_kind", a.backend_kind, b.backend_kind),
        ("address_space", a.address_space, b.address_space),
        ("owner_worker_path_id", a.owner_worker_path_id, b.owner_worker_path_id),
        ("body", a.body, b.body),
    )
    diff = [f"{name}: {old!r} -> {new!r}" for name, old, new in fields if old != new]
    return ", ".join(diff) if diff else "no field differs"


class BufferCapability(str, Enum):
    """An operation an endpoint is allowed to perform on an attached backing.

    This is intentionally distinct from :class:`~simpler.comm_endpoints.AdapterKind`: the latter
    names the mechanism used to attach, while this type records the resulting access rights.  One
    adapter can afford several rights and the same right can be afforded by several mechanisms.

    Load and store are separate rights because a backing can afford one without the other: a
    ``FORK_COW`` backing is dereferenceable in the child, yet a store there splits into a private
    copy the owner never sees, which is why its descriptor carries ``AccessMode.READ``.
    """

    DIRECT_LOAD = "DIRECT_LOAD"
    DIRECT_STORE = "DIRECT_STORE"
    COPY_TO = "COPY_TO"
    COPY_FROM = "COPY_FROM"
    DEVICE_PEER_ACCESS = "DEVICE_PEER_ACCESS"


# The rights that write to the backing, and the ones that read it. `AccessMode` withholds one
# group or the other, so every capability belongs to exactly one of them (`DEVICE_PEER_ACCESS`
# names a device-side attachment rather than a direction, so it survives either restriction).
_WRITE_CAPABILITIES = frozenset({BufferCapability.DIRECT_STORE, BufferCapability.COPY_TO})
_READ_CAPABILITIES = frozenset({BufferCapability.DIRECT_LOAD, BufferCapability.COPY_FROM})

_CAPABILITIES_BY_ADAPTER: dict[AdapterKind, frozenset[BufferCapability]] = {
    AdapterKind.DIRECT_MAP: frozenset(
        {
            BufferCapability.DIRECT_LOAD,
            BufferCapability.DIRECT_STORE,
            BufferCapability.COPY_TO,
            BufferCapability.COPY_FROM,
        }
    ),
    AdapterKind.DEVICE_PEER: frozenset(
        {
            BufferCapability.DEVICE_PEER_ACCESS,
            BufferCapability.COPY_TO,
            BufferCapability.COPY_FROM,
        }
    ),
    AdapterKind.OWNER_DELEGATED_COPY: frozenset({BufferCapability.COPY_TO, BufferCapability.COPY_FROM}),
    # These mechanisms create/use a different backing or describe an operation, so they do not
    # grant an attachment capability on the source backing.
    AdapterKind.EXPLICIT_TRANSFER: frozenset(),
    AdapterKind.COLLECTIVE: frozenset(),
}


def capabilities_for_adapter(
    kind: AdapterKind | str, access: AccessMode | int | None = None
) -> frozenset[BufferCapability]:
    """Return the access rights afforded by ``kind``, narrowed to what ``access`` permits.

    The mechanism sets the ceiling and the backing's own ``AccessMode`` lowers it: a mechanism
    that could dereference both ways still grants no write right over a READ backing.  Passing no
    ``access`` asks for the mechanism's ceiling alone.

    Unknown values fail closed with an empty set.  That is important at this boundary: a new
    adapter must not silently acquire direct access until its capability mapping is deliberate.
    """

    try:
        normalized = AdapterKind(kind)
    except (TypeError, ValueError):
        return frozenset()
    granted = _CAPABILITIES_BY_ADAPTER.get(normalized, frozenset())
    if access is None:
        return granted
    try:
        mode = AccessMode(access)
    except (TypeError, ValueError):
        return frozenset()
    if mode is AccessMode.READ:
        return granted - _WRITE_CAPABILITIES
    if mode is AccessMode.WRITE:
        return granted - _READ_CAPABILITIES
    return granted


_BUFFER_ACCESS_SERVICE = DefaultRegionAccessService()


def select_adapter(
    desc: BufferDescriptor, context: ImportContext, *, where: str = "ImportRegistry"
) -> tuple[AdapterKind, AdapterProfile]:
    """The mechanism ``context``'s endpoint reaches ``desc``'s backing by -- mapping or not.

    ``where`` names the operation a refusal is reported against. Both evaluation moments raise from
    here, so without it every refusal would claim to come from the import registry, including the
    ones an owner-side ``Worker.copy_to`` / ``copy_from`` raises before any import exists.

    This is the per-Tensor caller of the same ``buffer_adapter_candidates`` and
    ``RegionAccessService`` judgment used by region planning. Connectivity is local because
    transport has already happened, while deployment comes from the ``ImportContext`` the owner
    handed down.

    **Not being able to map a backing is not the same as not being allowed to touch it.** A host
    endpoint cannot hold a device VA, but the Worker that owns the chip can still reach that
    backing by asking the chip to copy -- which is what ``Worker.copy_to`` / ``copy_from`` do. So a
    device backing at a host endpoint resolves to ``OWNER_DELEGATED_COPY`` when this endpoint has a
    delegation channel to its owner, and is refused only when it has none (a SUB child, or another
    Worker's backing entirely). ``materialize`` is what narrows this to the mapping subset, because
    a local base is what *it* has to return -- the narrowing belongs there and not here.

    The owner-nonce check is Worker-grained, not chip-grained (see ``ImportContext``): it cannot by
    itself tell apart two chips forked from the same multi-device Worker. The exact-chip half is
    the dispatch guard's (``Worker._child_prov_check_dispatch_locked``, which compares the private
    registered snapshot's ``_owner_slot``); this is the backstop for a path that arrives
    without one.
    """
    if desc.address_space == AddressSpace.DEVICE:
        # Concrete-Buffer authorization precedes the shared physical judgment. The nonce is the
        # child-side backstop; owner-side dispatch separately proves the exact worker and sends the
        # registered descriptor.
        if context.device_owner_instance_id != bytes(desc.identity.owner_instance_id):
            raise _refuse(
                where,
                RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION,
                f"DEVICE backing ({desc.identity}) belongs to a Worker this endpoint is unrelated "
                f"to: it is neither one of that Worker's chips nor the owner of them",
            )

    query = BufferAccessQuery(
        backend_kind=desc.backend_kind,
        # HOST buffers are mapped by this process's host-side materializer even when it is
        # preparing args for a device endpoint. DEVICE buffers use the endpoint deployment from
        # the fork-time context. This preserves the distinction between materializing a local shm
        # name here and planning a POSIX_SHM attachment for an AICPU/AICore endpoint.
        consumer_deployment=context.deployment if desc.address_space == AddressSpace.DEVICE else HOST_CPU,
        same_node=True,
        # A device descriptor reaching a device materializer has already passed the owner-side
        # exact-worker check. Region planning sets this false for consumer attachments, which is
        # what distinguishes DEVICE_LOCAL from a same-node DEVICE_PEER over the same backend.
        same_endpoint=(
            context.host_owner_instance_id == bytes(desc.identity.owner_instance_id)
            if desc.backend_kind == BackendKind.OWNER_HOST
            else desc.address_space == AddressSpace.DEVICE and context.deployment in (DEVICE_AICORE, DEVICE_AICPU)
        ),
        fork_inherited=context.fork_inherited,
        host_file_attached=_host_file_attached(desc, context),
    )
    candidate, last_decision = _adapter_for_query(query)
    if candidate is not None:
        return candidate.kind, candidate.profile
    if last_decision is not None and last_decision.diagnostics is not None:
        raise _refuse(
            where, last_decision.diagnostics.reason_code, last_decision.reason or "Buffer access is unsupported"
        )
    raise _refuse(
        where,
        RegionAccessReasonCode.STATIC_UNSUPPORTED,
        f"no adapter candidate for backend {desc.backend_kind!r} ({desc.identity})",
    )


@cache
def _adapter_for_query(query: BufferAccessQuery):
    """Reuse the default service's decision for a fixed endpoint relation.

    Only enum and boolean facts enter this query. Owner and file checks still run for
    every new import, and neither an address nor an allocation identity is retained.
    """
    last_decision = None
    for candidate in buffer_adapter_candidates(query):
        decision = _BUFFER_ACCESS_SERVICE.evaluate_buffer_access(query, candidate)
        if decision.supported:
            return candidate, decision
        last_decision = decision
    return None, last_decision


def _refuse(where: str, code: RegionAccessReasonCode, message: str) -> ValueError:
    """A refusal tagged with ``where`` it was raised and the reason vocabulary the planner reports.

    Every refusal on this path carries a reason code, so a caller can tell an endpoint-relation
    verdict from an unsupported backing without parsing prose, and so both evaluation moments of the
    capability judgment answer in the same terms. ``where`` keeps the two moments distinguishable:
    the same judgment refuses an import and an owner-side copy, and only one of them is a registry.
    """
    return ValueError(f"{where}: [{code.value}] {message}")


def _resolve_body_as_va(desc: BufferDescriptor) -> tuple[int, SharedMemory | None]:
    """The body is the base pointer (u64 LE), already valid in this process — no mapping.

    FORK_SHM / FORK_COW: a host VA inherited across the fork, so the child already holds the same
    address (they differ in write semantics, not in how they resolve). DEVICE_MALLOC / VMM_WINDOW:
    a device pointer valid on the chip that allocated / carved it (the tensor must only reach that
    chip — a topology invariant). ``select_adapter`` enforces the owning-Worker half of that; the
    exact-chip half for a Worker with several chips is submit-time's job, not this cache's.
    """
    return int.from_bytes(desc.body[:8], "little"), None


def _host_file_attached(desc: BufferDescriptor, context: ImportContext) -> bool:
    if desc.backend_kind is not BackendKind.SHARED_FD_SLICE:
        return False
    body = bytes(desc.body)
    pid = int.from_bytes(body[:4], "little")
    fd = int.from_bytes(body[4:8], "little")
    if pid == os.getpid():
        return True
    return _has_inherited_host_fd(context, bytes(desc.identity.owner_instance_id), pid, fd)


def _has_inherited_host_fd(context: ImportContext, owner: bytes, pid: int, fd: int) -> bool:
    return any(
        owner == expected and producer == pid and fd in fds for expected, producer, fds in context.shared_heap_files
    )


def _shared_mapping_key(desc: BufferDescriptor) -> tuple[bytes, int, int]:
    body = bytes(desc.body)
    return (
        bytes(desc.identity.owner_instance_id),
        int.from_bytes(body[:4], "little"),
        int.from_bytes(body[4:8], "little"),
    )


def _shm_name(desc: BufferDescriptor) -> str:
    name = desc.body[:-8] if desc.backend_kind == BackendKind.POSIX_SHM_WINDOW else desc.body
    return name.decode("utf-8")


def _shm_base(desc: BufferDescriptor, shm: SharedMemoryAttachment) -> int:
    end = desc.window_origin + desc.nbytes
    if end > shm.size:
        raise ValueError(
            f"ImportRegistry: shm object {shm.name!r} is {shm.size} bytes, short of the {end} its descriptor claims"
        )
    return shm.address + desc.window_origin


def _import_host_window(slot, size, imports):
    """Give this domain its own mapping, independent of task and temporary FD imports."""
    name, key, dev, ino = slot
    expected = (dev, ino, size)
    if name[0]:
        return SharedMemoryAttachment.from_name(name.rstrip(b"\0").decode("ascii"), expected=expected)
    if imports is not None and key.strip(b"\0"):
        source = imports[key]
        _, fd, _, _ = source._host_window_backing()
        return SharedMemoryAttachment(fd, expected=expected)
    return None


def _resolve_host_shm_map(desc: BufferDescriptor) -> tuple[int, SharedMemoryAttachment]:
    """Map the named POSIX shm object into this process."""
    name = _shm_name(desc)
    try:
        # An MPI importer has its own resource tracker. Only the creating process may unlink.
        shm = SharedMemoryAttachment.from_name(name)
    except FileNotFoundError as exc:
        # The owner unlinks on release, so a missing name is the expected shape of "this identity
        # was released", not a corrupt descriptor. Naming both the identity and that reading
        # separates it from a genuinely bad name at a glance.
        raise FileNotFoundError(
            f"ImportRegistry: shm object {name!r} for {desc.identity} does not exist — its "
            f"owner has released the buffer, or it was never created"
        ) from exc
    try:
        return _shm_base(desc, shm), shm
    except ValueError:
        shm.close()
        raise


# One resolver per mechanism, so a mechanism shared by several backends is carried out once.
_RESOLVERS: dict[
    AdapterProfile, Callable[[BufferDescriptor], tuple[int, SharedMemory | SharedMemoryAttachment | None]]
] = {
    AdapterProfile.OWNER_HOST_VA: _resolve_body_as_va,
    AdapterProfile.FORK_INHERITED_VA: _resolve_body_as_va,
    AdapterProfile.DEVICE_LOCAL: _resolve_body_as_va,
    AdapterProfile.HOST_SHM_MAP: _resolve_host_shm_map,
}


_HostFormat = Literal["b", "B", "h", "H", "i", "I", "q", "Q", "f"]
_HOST_FORMATS: dict[int, _HostFormat] = {
    DataType.INT8.value: "b",
    DataType.UINT8.value: "B",
    DataType.INT16.value: "h",
    DataType.UINT16.value: "H",
    DataType.INT32.value: "i",
    DataType.UINT32.value: "I",
    DataType.INT64.value: "q",
    DataType.UINT64.value: "Q",
    DataType.FLOAT32.value: "f",
}


def _host_tensor_format(tensor: Tensor) -> _HostFormat:
    fmt = _HOST_FORMATS.get(tensor.dtype)
    if fmt is None:
        raise ValueError("Host access requires an integer or FLOAT32 tensor")
    return fmt


def _host_element_offset(tensor: Tensor, indices: tuple[int, ...], itemsize: int) -> int:
    if not isinstance(indices, tuple):
        raise TypeError("tensor indices must be a tuple")
    if len(indices) != tensor.ndims:
        raise IndexError(f"expected {tensor.ndims} tensor indices")
    offset = tensor.byte_offset
    for index, size, stride in zip(indices, tensor.shapes, tensor.strides):
        if isinstance(index, bool):
            raise TypeError("tensor indices must be integers")
        index = operator.index(index)
        if not -size <= index < size:
            raise IndexError("tensor index out of range")
        offset += (index % size) * stride * itemsize
    return offset


def _pack_host_element(fmt: str, value: int | float) -> bytes:
    # Convert before acquiring the mapping. A failed pack_into can overwrite bytes.
    if isinstance(value, bool):
        raise TypeError("a boolean is not a tensor element value")
    if fmt == "f":
        if not isinstance(value, (int, float)):
            raise TypeError("FLOAT32 requires an int or float")
        return struct.pack("=f", float(value))
    if isinstance(value, float):
        raise TypeError("integer tensor requires an integer")
    integer = operator.index(value)
    try:
        return struct.pack(fmt, integer)
    except struct.error as exc:
        raise OverflowError("integer out of range for tensor dtype") from exc


def _host_tensor_view(tensor: Tensor, storage: memoryview) -> memoryview | HostTensorView:
    """Apply a validated Tensor layout to the bytes of its local Buffer grant."""
    fmt = _host_tensor_format(tensor)
    if storage.nbytes < tensor.buffer.nbytes:
        raise ValueError("host_view backing is smaller than the buffer descriptor")
    if tensor.ndims == 1:
        # Slice the byte span before casting. The backing can contain trailing
        # bytes that do not form a whole element of this tensor's dtype.
        stride = tensor.strides[0]
        span = 1 + (tensor.shapes[0] - 1) * stride
        start = tensor.byte_offset
        end = start + span * struct.calcsize(fmt)
        # Fork-inherited ctypes exports use '<c'. Normalize to bytes first.
        return storage.cast("B")[start:end].cast(fmt)[::stride].toreadonly()
    return HostTensorView(tensor, storage, fmt)


class HostTensorView(contextlib.AbstractContextManager):
    """Read-only multidimensional Host input. Tensor indexing preserves arbitrary strides."""

    def __init__(self, tensor: Tensor, storage: memoryview, fmt: str):
        self._tensor = tensor
        self.format = fmt
        self.itemsize = struct.calcsize(fmt)
        self.shape = tensor.shapes
        self.strides = tuple(step * self.itemsize for step in tensor.strides)
        if math.prod(self.shape) * self.itemsize > sys.maxsize:
            raise ValueError("host_view logical size exceeds Python buffer limits")
        self._storage = storage.toreadonly()

    @property
    def readonly(self) -> bool:
        return self._storage.readonly

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key):
        # Tensor slicing validates the indices and computes the new byte
        # offset. A scalar access leaves the last axis for memoryview.
        if isinstance(key, tuple) and len(key) == self._tensor.ndims and all(isinstance(i, int) for i in key):
            with self[key[:-1]] as row:
                return row[key[-1]]
        return _host_tensor_view(self._tensor[key], self._storage)

    def tolist(self) -> list:
        return [self[i].tolist() for i in range(len(self))]

    def release(self) -> None:
        self._storage.release()

    def __exit__(self, *_exc) -> None:
        self.release()


@dataclass(init=False)
class ImportedBuffer(_ImportBinding):
    """A buffer materialized into the consumer's address space: identity -> local base.

    ``profile`` names the materialization mechanism and ``capabilities`` names the operations this
    endpoint may perform through it.  They are deliberately separate from the wire
    ``BackendKind`` and from ``AdapterKind``: a backend is a producer-side representation, while a
    profile is the consumer-side mechanism and capabilities are the resulting access rights.
    """

    identity: CanonicalIdentity
    base: int = field()
    nbytes: int
    address_space: AddressSpace = field()
    shm: SharedMemory | SharedMemoryAttachment | None
    # Identity does not include the extent, grant, or backend body. Keep the original
    # descriptor alongside the address to detect a conflicting re-import.
    descriptor: BufferDescriptor | None = field()
    profile: AdapterProfile | None
    capabilities: frozenset[BufferCapability]
    mapping_offset: int
    mapping_key: tuple[bytes, int, int] | None
    staged_view: memoryview | None

    def __init__(  # noqa: PLR0913 -- preserve the public dataclass constructor
        self,
        identity: CanonicalIdentity,
        base: int,
        nbytes: int,
        address_space: AddressSpace = AddressSpace.HOST,
        shm: SharedMemory | SharedMemoryAttachment | None = None,
        descriptor: BufferDescriptor | None = None,
        profile: AdapterProfile | None = None,
        capabilities: frozenset[BufferCapability] = frozenset(),
        mapping_offset: int = 0,
        mapping_key: tuple[bytes, int, int] | None = None,
        staged_view: memoryview | None = None,
    ) -> None:
        _ImportBinding.__init__(self, base, address_space, descriptor)
        self.identity = identity
        self.nbytes = nbytes
        self.shm = shm
        self.profile = profile
        self.capabilities = capabilities
        self.mapping_offset = mapping_offset
        self.mapping_key = mapping_key
        self.staged_view = staged_view

    def __copy__(self) -> ImportedBuffer:
        return replace(self)

    def _host_view(self, byte_offset: int = 0) -> memoryview:
        """Export the granted bytes of a materialized Host mapping at a view offset."""
        if self.staged_view is not None:
            base = self.staged_view
        elif self.shm is not None:
            base = self.shm.buf
            assert base is not None
            if self.mapping_key is not None or (
                self.descriptor is not None and self.descriptor.backend_kind == BackendKind.POSIX_SHM_WINDOW
            ):
                base = base[self.mapping_offset : self.mapping_offset + self.nbytes]
        else:
            # FORK_SHM / FORK_COW: no shm object — the base is a host VA inherited across the
            # fork, so wrap that range directly.
            base = memoryview((ctypes.c_char * self.nbytes).from_address(self.base))
        view = base[byte_offset:]
        if self.descriptor is not None and self.descriptor.access == AccessMode.READ:
            return view.toreadonly()
        return view


@dataclass
class MappedArg:
    """A Python compute (sub-worker) task arg: a ``Tensor`` materialized into this process, exposing a
    ``buffer`` at the view origin plus the view geometry. The callable computes with e.g.
    ``torch.frombuffer(arg.buffer, dtype=<from arg.dtype>, count=prod(arg.shapes))`` — reads/writes
    for a shared-backed argument are visible to its owner. Staged arguments use a private
    copy whose writable views reach the parent on successful completion. Failed tasks discard
    staged writes. An INPUT exposes a read-only view even on a writable backing. The descriptor
    also restricts access when its ``access`` is
    ``AccessMode.READ``, where ``buffer`` is a read-only view (a ``FORK_COW`` backing's writes are
    invisible to the owner and are the reason ``access`` is forced to ``READ`` for it).
    """

    imported: ImportedBuffer
    byte_offset: int
    shapes: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: int  # DataType value
    tag: TensorArgType

    @property
    def buffer(self) -> memoryview:
        """A memoryview over the mapped backing at this view's origin (``byte_offset``); read-only
        for INPUT or when the descriptor grants only ``AccessMode.READ``."""
        view = self.imported._host_view(self.byte_offset)
        return view.toreadonly() if self.tag == TensorArgType.INPUT else view


class MappedArgs(Sequence):
    """A Python sub-worker's task args: the mapped tensor args plus the scalar args.

    Indexes and iterates as the tensor ``MappedArg`` list (``args[i].buffer``, ``len(args)``) — the
    common compute-leaf access — and additionally exposes the blob's scalars via ``scalar_count()`` /
    ``scalar(i)`` (uint64, in submission order), mirroring the owner-side ``TaskArgs`` scalar API.
    """

    __slots__ = ("_scalars", "_tensors")

    def __init__(self, tensors: list[MappedArg], scalars: tuple[int, ...]) -> None:
        self._tensors = list(tensors)
        self._scalars = tuple(int(s) for s in scalars)

    def __getitem__(self, i):
        return self._tensors[i]

    def __len__(self) -> int:
        return len(self._tensors)

    def tensor_count(self) -> int:
        return len(self._tensors)

    def scalar_count(self) -> int:
        return len(self._scalars)

    def scalar(self, i: int) -> int:
        return self._scalars[i]


@dataclass(frozen=True)
class ImportContext:
    """Which Worker's device memory this endpoint is related to, and how.

    ``device_owner_instance_id`` names that Worker; ``deployment`` says which side of it this
    endpoint sits on, and those two answer every DEVICE-backing question ``select_adapter`` asks:

    ===================  =================  =========================================
    endpoint             deployment          relation to a Buffer carrying that nonce
    ===================  =================  =========================================
    chip child           DEVICE_AICPU        it IS one of that Worker's chips -> DIRECT_MAP
    the Worker itself    HOST_CPU            it OWNS those chips -> OWNER_DELEGATED_COPY
    Python SUB child     HOST_CPU (no nonce) no relation at all -> refused
    ===================  =================  =========================================

    The two host rows are distinguished by the nonce: neither can hold a device VA, and only the
    owning Worker can still reach the Buffer by driving the chip's control mailbox. A nonce that
    does not match names a different Worker's device memory and is refused from every endpoint.

    This is Worker-grained, not chip-grained: the nonce is minted once per Worker incarnation (in
    ``Worker.init()``), not once per chip, so a Worker with several ``device_ids`` gives all its
    chip children the same one — the wire ``BufferDescriptor`` has no field that distinguishes
    siblings (``owner_worker_id`` is owner-side free/copy provenance, never serialized). A backing
    minted for chip 0 therefore also passes here on sibling chip 1. The exact-chip half is
    ``Worker._child_prov_check_dispatch_locked``, which compares the private registered snapshot's
    ``_owner_slot`` against the submitted target and holds that authorization through native
    submit. The chip-side nonce check is a backstop, not a replacement for the exact-worker gate.

    DEVICE-backing refusals are tagged ``RegionAccessReasonCode.UNSUPPORTED_ENDPOINT_RELATION``
    (``comm_endpoints.py``) — the same reason code the domain-scoped
    ``EndpointRegistry``/``RegionAccessService`` engine reports for the same question at
    region-planning time. The two mechanisms share only that vocabulary, not a live registry
    object: this context is built inside forked child processes (and at L2's same-process
    lazy-materialize point), both of which run before ``EndpointRegistry.from_snapshot()``'s
    ``_require_ready_for_region_planning()`` precondition can be assumed to hold. That registry's
    topology snapshot also carries no per-chip Buffer ownership field, so it could not close the
    Worker-grained-not-chip-grained limit above even where it is reachable. ``deployment`` is the
    shared physical-query input; it is not a second endpoint capability table.
    """

    deployment: EndpointDeployment
    device_owner_instance_id: bytes | None = None
    fork_inherited: bool = True
    shared_heap_files: tuple[tuple[bytes, int, tuple[int, ...]], ...] = ()
    mailbox: bool = False
    # Only the in-process materializer has the Host owner nonce. A forked chip
    # shares its device owner with its parent but cannot write the parent's private pages.
    host_owner_instance_id: bytes | None = None

    def borrows_mailbox_storage(self, desc: BufferDescriptor) -> bool:
        """Inherited addresses and registered heap files outlive each individual task."""
        return self.mailbox and (
            desc.backend_kind == BackendKind.FORK_SHM
            or (
                desc.backend_kind == BackendKind.SHARED_FD_SLICE
                and _has_inherited_host_fd(self, *_shared_mapping_key(desc))
            )
        )


class _MailboxImportScope:
    """Serialize one argument batch and discard its borrowed identities on every exit."""

    def __init__(self):
        self._mutex = threading.Lock()
        self.loans = _RegisteredImports()

    def __enter__(self):
        self._mutex.acquire()

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.loans.clear()
        finally:
            self._mutex.release()


class ImportRegistry:
    """Per-consumer-endpoint lazy import cache: materialize a ``Tensor``'s embedded descriptor to a
    local base on first receipt (map-once), keyed by canonical identity.

    A consumer calls ``materialize`` for each tensor's embedded descriptor as it arrives; the first
    sight of an identity maps its backing into this process, later sights reuse the cached base
    (a bumped generation is a distinct identity, materialized fresh). Keyed by the canonical identity
    itself so lookups are exact — never a numeric-range guess, and never split by the wire padding
    the identity's equality and hashing deliberately ignore.

    Mailbox consumers borrow inherited shared addresses for the invocation. They cache
    registered heap files by file, so a new slice needs no persistent identity entry.

    Map-once is a cache, not a trust boundary: a cache hit re-checks that the incoming descriptor
    still describes the backing that was mapped, so one identity can never come to mean two things.
    """

    def __init__(self, context: ImportContext) -> None:
        self._by_identity = _RegisteredImports()
        scope = _MailboxImportScope() if context.mailbox else None
        self._lock = scope if scope is not None else threading.Lock()
        self._loans = scope.loans if scope is not None else None
        self._context = context
        # FORK_SHM has the same access query for every Host descriptor on this endpoint.
        # Share the task's loan table with native binding only for the inherited VA adapter.
        self._fork_loans = None
        if scope is not None:
            adapter, _ = _adapter_for_query(
                BufferAccessQuery(BackendKind.FORK_SHM, HOST_CPU, same_node=True, fork_inherited=context.fork_inherited)
            )
            if adapter is not None and adapter.profile is AdapterProfile.FORK_INHERITED_VA:
                self._fork_loans = scope.loans
        self._heap_files: dict[tuple[bytes, int, int], SharedMemoryAttachment] = {}
        self.host_mappings: HostMappingRegistry | None = None
        self._shared_backings: dict[tuple[bytes, int, int], SharedMemoryAttachment] = {}
        self._mapping_uses: dict[tuple[bytes, int, int], int] = {}

    def materialize(self, desc: BufferDescriptor) -> ImportedBuffer:
        """Map ``desc``'s backing into this process on first sight of its identity; reuse the
        cached ImportedBuffer thereafter (map-once).

        Takes the descriptor, never its bytes: every producer of one — an owner's ``to_descriptor()``,
        a re-export, an element pulled out of a received TaskArgs — hands over the bound type, and
        there is no Python path from raw bytes to a descriptor at all, which is what keeps
        ``validate_buffer_descriptor`` a gate rather than a habit.

        Windows of one named allocation share its mapping. Each materialization keeps its own
        validated byte range and access grant. A conflicting backing is rejected.

        Selection is the capability judgment: ``select_adapter`` either names the mechanism that
        reaches this backing from this endpoint or refuses. A shared-file slice uses a cached
        mapping of the whole backing and adds its offset. Other descriptors use the selected
        resolver. Materialization requires a local address, so it refuses addressless mechanisms.
        """
        with self._lock:
            return self._materialize_locked(desc)

    def _materialize_locked(self, desc: BufferDescriptor) -> ImportedBuffer:
        key = desc.identity
        cached = self._by_identity.get(key)
        if cached is None and self._loans:
            cached = self._loans.get(key)
        if cached is not None:
            # Field-wise, so wire padding and the unused tail of `body` do not make one backing look
            # like two. The mapping that exists wins: it is the one already handed out, and callers
            # may hold addresses into it.
            if cached.descriptor is not None and cached.descriptor != desc:
                if (
                    desc.backend_kind == cached.descriptor.backend_kind == BackendKind.POSIX_SHM_WINDOW
                    and isinstance(cached.shm, SharedMemoryAttachment)
                    and cached.shm.name == _shm_name(desc)
                ):
                    return replace(
                        cached,
                        base=_shm_base(desc, cached.shm),
                        mapping_offset=desc.window_origin,
                        nbytes=desc.nbytes,
                        descriptor=desc,
                        capabilities=capabilities_for_adapter(AdapterKind.DIRECT_MAP, desc.access),
                    )
                raise ValueError(
                    f"ImportRegistry: identity {desc.identity} is already materialized from a "
                    f"different descriptor ({_descriptor_delta(cached.descriptor, desc)}); one "
                    f"identity names one backing, so the mapping already handed out is kept and "
                    f"this is refused"
                )
            return cached
        kind, profile = select_adapter(desc, self._context)
        resolver = _RESOLVERS.get(profile)
        if resolver is None:
            raise _refuse(
                "ImportRegistry",
                RegionAccessReasonCode.NO_IMPLEMENTED_DIRECT_MAP_PROBE,
                f"{desc.identity} is reachable from this endpoint by {kind.value} ({profile.value}), "
                f"which produces no local address; materialize returns a mapping, so ask "
                f"`select_adapter` what this endpoint may do and issue the operation through the "
                f"backing's owner",
            )
        mapping_key = None
        mapping_offset = desc.window_origin
        borrowed = self._context.borrows_mailbox_storage(desc)
        if desc.backend_kind is BackendKind.SHARED_FD_SLICE:
            mapping_offset = int.from_bytes(bytes(desc.body)[8:16], "little")
            mapping_key = _shared_mapping_key(desc)
            fd = mapping_key[2]
            # A ring has a fixed file for the endpoint lifetime. Overlapping
            # dispatches can still use other slices when this task finishes.
            files = self._heap_files if borrowed else self._shared_backings
            shm = files.get(mapping_key)
            created = shm is None
            if shm is None:
                owner, pid, fd = mapping_key
                if pid == os.getpid() or _has_inherited_host_fd(self._context, owner, pid, fd):
                    shm = SharedMemoryAttachment(fd)
                else:
                    backing_fd = os.open(f"/proc/{pid}/fd/{fd}", os.O_RDWR | os.O_CLOEXEC)
                    try:
                        shm = SharedMemoryAttachment(backing_fd)
                    finally:
                        os.close(backing_fd)
            if mapping_offset > shm.size or desc.nbytes > shm.size - mapping_offset:
                if created:
                    shm.close()
                raise ValueError(
                    f"ImportRegistry: heap fd {fd} is {shm.size} bytes, short of the descriptor span "
                    f"offset={mapping_offset}, nbytes={desc.nbytes}"
                )
            base = shm.address + mapping_offset
            files[mapping_key] = shm
            if not borrowed:
                self._mapping_uses[mapping_key] = self._mapping_uses.get(mapping_key, 0) + 1
        else:
            base, shm = resolver(desc)
        imported = ImportedBuffer(
            desc.identity,
            base,
            desc.nbytes,
            desc.address_space,
            shm,
            desc,
            profile,
            capabilities_for_adapter(kind, desc.access),
            mapping_offset,
            mapping_key,
        )
        # Check repeated mailbox identities within this task only. MPI
        # window imports can have different process-local addresses.
        cache = self._loans if borrowed else self._by_identity
        if cache is not None and desc.backend_kind != BackendKind.FORK_SHM_WINDOW:
            cache[key] = imported
        return imported

    def _resolve_argument_locked(self, tensor, transfer) -> tuple[int, int, int]:
        if transfer == TensorTransfer.MAP:
            if self.host_mappings is None:
                raise ValueError("MAP requires a prepared device endpoint")
            base, space = self.host_mappings.resolve(tensor)
            return base, space, int(TensorTransfer.NONE)
        if (
            isinstance(self.host_mappings, HostMappingRegistry)
            and tensor.buffer.backend_kind == BackendKind.SHARED_FD_SLICE
        ):
            host_base = self.host_mappings.resolve_host_fd(tensor)
            if host_base is not None:
                return host_base, int(AddressSpace.HOST), int(transfer)
        imported = self._materialize_locked(tensor.buffer)
        return imported.base, int(imported.address_space), int(transfer)

    def materialize_args(self, args) -> list[tuple[int, int, int]]:
        """Resolve each invocation argument without changing canonical backing identity."""
        with self._lock:
            return [self._resolve_argument_locked(args.tensor(i), args.transfer(i)) for i in range(args.tensor_count())]

    def _materialize_chip_args(self, args, *, wse=False):
        with self._lock:
            return self._by_identity.materialize(
                args, self.host_mappings is not None, self._resolve_argument_locked, wse, self._fork_loans
            )

    def mapped_args_from_blob(self, blob_ptr: int, capacity: int) -> MappedArgs:
        """Materialize a task-args blob into a Python compute callable's args: every tensor becomes a
        MappedArg (map-once, buffer at the view origin) and the blob's scalars ride alongside. This is
        the compute-leaf map (a sub-worker reads/writes), distinct from pure forwarding (re-export,
        which never maps).
        """
        args = read_args_from_blob(blob_ptr, capacity)
        if args._callable_refs():
            raise ValueError("SubWorker tasks cannot receive handle arguments")
        tensors = []
        with self._lock:
            for i in range(args.tensor_count()):
                t = args.tensor(i)
                if args.transfer(i) == TensorTransfer.MAP:
                    raise ValueError("MAP cannot be forwarded to Host compute leaves")
                if t.buffer.address_space == AddressSpace.DEVICE:
                    # Depth behind the submit-time endpoint check: this process is a host compute leaf, so
                    # a device address here would be handed to torch as a host pointer.
                    raise ValueError(
                        f"sub-worker argument {i} is a DEVICE-space tensor "
                        f"({t.buffer.backend_kind.name}); it cannot be mapped into a host process"
                    )
                imported = self._materialize_locked(t.buffer)
                tensors.append(MappedArg(imported, t.byte_offset, t.shapes, t.strides, t.dtype, args.tag(i)))
        return MappedArgs(tensors, tuple(args.scalar(i) for i in range(args.scalar_count())))

    def require(
        self,
        identity: CanonicalIdentity,
        need: BufferCapability | str | None = None,
    ) -> ImportedBuffer:
        """The already-materialized import for ``identity``, optionally requiring one capability.

        This is a pure lookup: it never maps as a side effect, so an identity this endpoint has not
        materialized raises ``KeyError``. Missing identity and insufficient capability are
        intentionally different failures so callers can choose between materializing the backing and
        selecting a different operation adapter.
        """

        with self._lock:
            imported = self._by_identity.get(identity)
        if imported is None:
            raise KeyError(f"ImportRegistry: no buffer registered for {identity}")
        if need is None:
            return imported
        try:
            capability = BufferCapability(need)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ImportRegistry: unknown buffer capability {need!r}") from exc
        if capability not in imported.capabilities:
            raise ValueError(
                f"ImportRegistry: identity {identity} materialized with profile "
                f"{imported.profile!r} does not grant {capability.value}"
            )
        return imported

    def unregister(self, identity: CanonicalIdentity) -> None:
        """Drop ``identity``'s mapping if this endpoint made one; a no-op otherwise.

        Consumer-side only — unlinking belongs to the owning Worker, so this never destroys a
        backing, only this endpoint's own view of it. The owner broadcasts this on
        ``release_buffer()`` so a long-lived endpoint does not keep every backing it ever saw
        mapped for its entire lifetime; best-effort by design, since an endpoint that never
        materialized ``identity`` has nothing to drop.

        The entry is dropped only once its mapping is really gone. ``close()`` on a mapping whose
        consumer still holds a derived ``memoryview`` raises ``BufferError``, and an entry dropped
        before that point is a mapping nothing can reach to retry — so the raise leaves the entry
        in place for this registry's own ``close()`` to attempt again.
        """
        with self._lock:
            self._unregister_locked(identity)

    def _unregister_locked(self, identity: CanonicalIdentity) -> None:
        if self.host_mappings is not None:
            self.host_mappings.check_unregistered(identity)
        imported = self._by_identity.get(identity)
        if imported is None:
            return
        if imported.shm is not None:
            key = imported.mapping_key
            if key is None:
                imported.shm.close()
            elif self._mapping_uses[key] == 1:
                imported.shm.close()
                del self._shared_backings[key]
                del self._mapping_uses[key]
            else:
                self._mapping_uses[key] -= 1
        del self._by_identity[identity]

    def close(self) -> None:
        """Close every mapping this endpoint made. Consumer-side only — unlinking belongs to the
        owning Worker, so this never destroys a backing.

        Every mapping is attempted, and only the ones that closed are dropped: one endpoint holding
        an exported view must not strand every mapping behind it in the iteration order. The first
        error is raised once the sweep is done, so a caller still learns the endpoint leaked rather
        than seeing a silent success.
        """
        errors: list[BaseException] = []
        with self._lock:
            if self.host_mappings is not None:
                self.host_mappings.require_closed()
            for identity in list(self._by_identity):
                try:
                    self._unregister_locked(identity)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
            for key, mapping in list(self._heap_files.items()):
                try:
                    mapping.close()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                else:
                    del self._heap_files[key]
        if errors:
            raise errors[0]
