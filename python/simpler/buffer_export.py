# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""IPC and Fabric V2 sharing with explicit consumer leases and caller-owned synchronization."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import _task_interface as _native
from _task_interface import _decode_buffer_descriptor_wire, _encode_buffer_descriptor_wire

if TYPE_CHECKING:
    from .buffer import Buffer, BufferDescriptor, Tensor

# The owner returns a local VA by mailbox or a buffer ID and generation by MPI.
_BASE = struct.Struct("<Q")
_MPI_REFERENCE = struct.Struct("<QQ")
_SHARE = struct.Struct("<BIqQQ128s")  # kind, device, SuperPoD, logical and mapped bytes, handle
_MPI_ALLOCATION_SIZE = _MPI_REFERENCE.size + _SHARE.size
_CONTROL_FRAME = struct.Struct(f"<4Q{_BASE.size + _SHARE.size - 32}x")  # mailbox replies overwrite the request
_REMOTE_EXPORT_RETIRE = struct.Struct("<QB")
_MPI_LEASE_REQUEST = struct.Struct("<QQQB")  # buffer ID, generation, token, retain
# Native compute borrows use pipeline-slot IDs; external leases occupy the high-bit namespace.
_EXTERNAL_BORROW_TOKEN_BASE = 1 << 63


class _ControlOp(IntEnum):
    ALLOCATE = 0
    RETAIN = 1
    RELEASE = 2
    ALLOCATE_FABRIC = 3


class _HandleType(IntEnum):
    IPC = 1
    FABRIC = 2


class _ExternalExportsActive(RuntimeError):
    """Closing would discard the channel needed to retire live exports."""


@dataclass(frozen=True)
class _AllocationInfo:
    base: int
    shareable_handle: int = field(repr=False)
    mapping_bytes: int
    device_id: int
    cleanup: Buffer | None = None
    superpod_id: int = -1
    fabric_handle: bytes = field(default=b"", repr=False)


def _pack_share(device: int, pod: int, nbytes: int, mapped: int, ipc: int, fabric: bytes) -> bytes:
    if pod == -1:
        if fabric:
            raise ValueError("unexpected Fabric handle on IPC export")
        return _SHARE.pack(_HandleType.IPC, device, pod, nbytes, mapped, ipc.to_bytes(8, "little"))
    if len(fabric) != 128 or ipc or not 0 <= pod < 0xFFFFFFFF:
        raise ValueError("invalid Fabric handle or SuperPoD ID")
    return _SHARE.pack(_HandleType.FABRIC, device, pod, nbytes, mapped, fabric)


def _unpack_share(payload: bytes, nbytes: int) -> _AllocationInfo:
    kind, device, pod, logical, mapped, handle = _SHARE.unpack(payload)
    if logical != nbytes or not 0 < logical <= mapped:
        raise ValueError("shared allocation size mismatch")
    if kind == _HandleType.IPC and pod == -1 and not any(handle[8:]):
        return _AllocationInfo(0, int.from_bytes(handle[:8], "little"), mapped, device)
    if kind == _HandleType.FABRIC and 0 <= pod < 0xFFFFFFFF:
        return _AllocationInfo(0, 0, mapped, device, superpod_id=pod, fabric_handle=handle)
    raise ValueError("invalid shared allocation handle type or metadata")


def _pack_allocation(buffer_id: int, generation: int, info: _AllocationInfo, nbytes: int) -> bytes:
    return _MPI_REFERENCE.pack(buffer_id, generation) + _pack_share(
        info.device_id, info.superpod_id, nbytes, info.mapping_bytes, info.shareable_handle, info.fabric_handle
    )


@dataclass(frozen=True)
class BufferExport:
    """One consumer lease over the descriptor's backing identity and logical extent.

    The controller holds the source Worker alive and confirms release only after the
    consumer has drained external accesses, unregistered resources and unmapped the buffer.
    Neither Fabric nor IPC checks the importing PID. Treat the handle as a secret
    and send it only to trusted peers. Fabric peers must share a SuperPoD. IPC
    requires the same host and device.
    Reuse one consumer mapping per backing; a second import is subject to CANN constraints.
    """

    descriptor: bytes
    token: int
    device_id: int
    shareable_handle: int = field(repr=False)
    mapping_bytes: int
    superpod_id: int = -1
    fabric_handle: bytes = field(default=b"", repr=False)

    @property
    def handle_type(self) -> str:
        return "fabric" if self.superpod_id != -1 else "ipc"

    @property
    def logical_bytes(self) -> int:
        return _decode_buffer_descriptor_wire(self.descriptor).nbytes


@dataclass(frozen=True)
class DomainWindowExport:
    """Lease over one retained A3 Fabric communication window on its owner host."""

    owner_instance_id: bytes
    domain_id: int
    generation: int
    domain_rank: int
    token: int
    device_id: int
    fabric_handle: bytes
    mapping_bytes: int
    nbytes: int


@dataclass
class _ExportLease:
    """Controller-local confirmation state for one outstanding export."""

    exported: BufferExport
    retain_confirmed: bool = False
    retiring: bool = False
    # The original token pins the allocation on the chip until all domain consumers retire.
    domain_consumers: dict = field(default_factory=dict)


class BufferExportError(RuntimeError):
    """An unconfirmed RETAIN; release_export(exported) confirms and retires it."""

    def __init__(self, exported: BufferExport) -> None:
        super().__init__(
            f"Buffer export {exported.token} is unconfirmed; retain the Worker until release_export succeeds"
        )
        self.exported = exported


class BufferImportError(RuntimeError):
    """A failed import whose mapping must be explicitly closed before releasing its export."""

    def __init__(self, mapping: _VmmMapping) -> None:
        super().__init__("Buffer import cleanup is incomplete; close error.mapping in its importing ACL context")
        self.mapping = mapping


def _handle_command(chip: _native._ChipWorker, payload: bytes | memoryview) -> bytes:
    operation, base, size, token = _CONTROL_FRAME.unpack(payload)
    if operation in (_ControlOp.ALLOCATE, _ControlOp.ALLOCATE_FABRIC):
        allocation = chip._malloc_shareable(base, require_fabric=operation == _ControlOp.ALLOCATE_FABRIC)
        pod = allocation.superpod_id
        return _BASE.pack(allocation.device_addr) + _pack_share(
            chip.device_id,
            pod,
            base,
            allocation.mapping_bytes,
            allocation.shareable_handle,
            allocation.fabric_handle if pod >= 0 else b"",
        )
    if operation not in (_ControlOp.RETAIN, _ControlOp.RELEASE):
        raise ValueError(f"unknown VMM control operation {operation}")
    chip._vmm_borrow(base, size, token, operation == _ControlOp.RETAIN)
    return bytes(payload)


class _VmmMapping:
    def _open(self, importer, device_id, handle, mapping_bytes, identity) -> None:
        # The native object owns its registry entry; only ABI calls receive the integer handle ID.
        self._handle: _native._RegionHandle | None = None
        try:
            self._handle = importer(device_id, handle, mapping_bytes, identity)
        except RuntimeError as error:
            if not hasattr(error, "_buffer_mapping_handle"):
                raise
            self._handle = error._buffer_mapping_handle
            raise BufferImportError(self) from error

    @property
    def base(self) -> int:
        """Return this process's device VA while fully mapped in the importing context."""
        if self._handle is None:
            raise ValueError("VMM buffer mapping is closed")
        return int(_native._buffer_mapped_base(int(self._handle)))

    def close(self) -> None:
        """Unmap after all external accesses and registrations end.

        A failed close retains unfinished native resources and the source lease. A
        partially unmapped buffer has no usable VA; retry resumes only unfinished cleanup.
        Once this method succeeds, retire a BufferExport with
        Worker.release_export or a DomainWindowExport with
        Worker.release_comm_domain_window.
        """
        if self._handle is not None:
            _native._buffer_close_vmm(int(self._handle))
            self._handle = None


class BufferMapping(_VmmMapping):
    """Import into the caller's current ACL context, which must outlive this mapping.

    The controller retains both the source Worker and this object until all external
    users have finished. Object destruction is not a synchronization or release signal.
    """

    def __init__(self, exported: BufferExport) -> None:
        self.exported = exported
        self.descriptor: BufferDescriptor = _decode_buffer_descriptor_wire(exported.descriptor)
        if not 0 < self.descriptor.nbytes <= exported.mapping_bytes:
            raise ValueError(
                f"VMM logical extent {self.descriptor.nbytes} must be positive and fit mapping {exported.mapping_bytes}"
            )
        identity = f"{bytes(self.descriptor.identity.owner_instance_id).hex()}:{exported.token}"
        if exported.handle_type == "fabric":
            if (
                not isinstance(exported.fabric_handle, bytes)
                or len(exported.fabric_handle) != 128
                or exported.shareable_handle
                or not 0 <= exported.superpod_id < 0xFFFFFFFF
            ):
                raise ValueError("invalid Fabric handle or SuperPoD ID")
            device = _native._fabric_import_device(exported.superpod_id)
            self._open(_native._buffer_import_fabric, device, exported.fabric_handle, exported.mapping_bytes, identity)
        else:
            if exported.fabric_handle:
                raise ValueError("unexpected Fabric handle on IPC export")
            self._open(
                _native._buffer_import_vmm,
                exported.device_id,
                exported.shareable_handle,
                exported.mapping_bytes,
                identity,
            )

    def address(self, tensor: Tensor) -> int:
        """Resolve a view of this backing after validating its logical extent."""
        if _encode_buffer_descriptor_wire(tensor.buffer) != self.exported.descriptor:
            raise ValueError(f"Tensor backing does not match buffer export token {self.exported.token}")
        view = self.descriptor.tensor(tuple(tensor.shapes), tensor.dtype, tuple(tensor.strides), tensor.byte_offset)
        return self.base + view.byte_offset


class DomainWindowMapping(_VmmMapping):
    """Map a retained Fabric window in its local ACL device context."""

    def __init__(self, exported: DomainWindowExport) -> None:
        self.exported = exported
        if not 0 < exported.nbytes <= exported.mapping_bytes:
            raise ValueError("device domain window extent must fit the mapping")
        self._open(
            _native._buffer_import_fabric,
            exported.device_id,
            exported.fabric_handle,
            exported.mapping_bytes,
            f"{exported.owner_instance_id.hex()}:{exported.domain_id}:{exported.generation}:{exported.token}",
        )

    def address(self, offset: int, nbytes: int) -> int:
        """Resolve a non-empty range in the logical window."""
        if offset < 0 or nbytes <= 0 or offset + nbytes > self.exported.nbytes:
            raise ValueError("range is outside the exported device domain window")
        return self.base + offset
