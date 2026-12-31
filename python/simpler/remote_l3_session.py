# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Direct MPI executor commands and process-local callable registry."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib
import logging
import mmap
import os
import socket
import struct
import time
import traceback
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import cache, partial
from typing import TYPE_CHECKING, Any, Callable

from _task_interface import (
    _REMOTE_DEVICE_LEASE_RETRY,
    _ChipRunCancelledBeforeLaunch,
    _DeviceLeaseReplyPending,
    _FabricExportUnsupported,
    _validate_call_direction,
)

from ._callable_args import borrow_arguments
from ._host_exports import _create_memfd
from ._parent_cancel import ParentCancellation, ParentTaskCancelled, SessionCancellation
from ._registration_scope import require_synchronous_callback, validate_child_orchestration
from ._shared_memory import SharedMemoryAttachment
from .buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    Buffer,
    CanonicalIdentity,
    LocalEndpointBufferIdentityAllocator,
    buffer_reference,
    create_host_fd_buffer,
    create_host_shared_buffer,
    intern_worker_path,
    mint_owner_instance_id,
    remote_backing_identity,
)
from .buffer_export import (
    _EXTERNAL_BORROW_TOKEN_BASE,
    _MPI_LEASE_REQUEST,
    _REMOTE_EXPORT_RETIRE,
    BufferExport,
    _pack_allocation,
)
from .callable_identity import (
    CallableHandle,
    build_chip_callable_descriptor,
    build_python_import_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
    parse_python_import_target,
)
from .comm_provider import (
    DeviceAllocationTarget,
    ProviderRegionDrainUnconfirmed,
    ProviderRegionStore,
    RegionAllocationContext,
    RegionEnvironmentKind,
)
from .comm_provider_control import (
    DelegatedRegionOperation,
    ProviderTransactionTable,
    handle_terminal_delegated_region,
    mpi_region_owner_id,
    parse_request,
    supports_mpi_delegated_region,
)
from .global_comm_domain import (
    FABRIC_EXPORT_UNSUPPORTED_REPLY,
    GLOBAL_DOMAIN_PROFILE_A2A3_IPC,
    GLOBAL_DOMAIN_PROFILE_A3_FABRIC,
    GLOBAL_DOMAIN_PROFILE_SIM,
    NESTED_GLOBAL_DOMAIN_CONTEXT,
    NESTED_GLOBAL_DOMAIN_ID,
    GlobalDomainPhase,
    GlobalDomainReleaseCommand,
    decode_comm_init,
    decode_copy_command,
    decode_domain_command,
    decode_release_command,
    encode_comm_init_result,
    encode_copy_result,
    encode_descriptor_table,
    encode_domain_buffer_refs,
    resolve_global_comm_capability,
)
from .mpi_direct_topology import supports_mpi_l2_host_none
from .remote_l3_protocol import (
    ACCESS_MODES,
    DIRECT_MPI_TRANSPORT_PROFILE,
    FEATURE_TASK_CANCEL,
    HELLO_FEATURE_L3_HOST_ARGS,
    HELLO_FEATURE_REMOTE_CHIP,
    HELLO_FEATURE_STAGE_FD,
    HELLO_FEATURE_TASK_STAGING,
    HELLO_PIPELINE_DEPTH_SHIFT,
    HOST_FD,
    HOST_FD_COPY,
    HOST_FD_KEY,
    HOST_INLINE_WRITEBACK,
    HOST_STAGED,
    L2_DRAINING,
    L3_CHILD_DRAINING,
    MAX_ERROR_BYTES,
    MAX_INLINE_PAYLOAD_BYTES,
    MAX_STAGE_BYTES,
    MAX_TENSORS,
    OPEN_ADOPTED,
    OPEN_NOT_ADOPTED,
    REMOTE_BUFFER_ACCESS_READ,
    STAGE_CHUNK_BYTES,
    STAGE_RECLAIM,
    STAGE_ZEROED,
    CallableKind,
    ChipCallableBlobLocation,
    ControlName,
    ControlPayload,
    ExportBufferResult,
    Frame,
    FrameHeader,
    FrameType,
    HelloPayload,
    ImportBufferRequest,
    ImportBufferResult,
    ReadyState,
    RegisterCallableCommand,
    RemoteAddressSpace,
    RemoteRegistryTarget,
    RemoteTaskArgsWire,
    RemoteTensorDesc,
    StageAck,
    TaskPayloadWire,
    decode_control,
    decode_digest_callable_command,
    decode_export_buffer_request,
    decode_import_buffer_request,
    decode_register_callable_command,
    decode_release_import_request,
    decode_remote_chip_callable_payload,
    decode_task_payload,
    decode_tensor_argument,
    encode_completion,
    encode_control_reply,
    encode_export_buffer_result,
    encode_hello,
    encode_import_buffer_result,
    host_fd_key,
)
from .task_interface import (
    ChipCallable,
    RunPreparationRefused,
    TaskArgs,
    TensorTransfer,
    _required_remote_access_for_tag,
    get_element_size,
)
from .worker import (
    _CCU_DOMAIN_REQUEST,
    _CCU_RECLAIM,
    RunHandle,
    Worker,
    _forward_delegated_region,
    _level_capture_prefix,
    _MpiHostWindow,
    _NoBufferConsumerError,
    _PreparationCleanupError,
    _provider_sweep_debt_errors,
)

if TYPE_CHECKING:
    from .ccu import ChipCcuRunSet
    from .mpi_direct_runtime import _ExecutorChannel


@dataclass
class _RemoteBufferEntry:
    data: Any
    nbytes: int
    generation: int
    address_space: RemoteAddressSpace
    owner: Worker | None = None
    offset: int = 0
    released: bool = False
    # An import owns its attachment and lends a bounded view to each task.
    wire: Buffer | None = None
    borrowed_domain: tuple[int, int] | None = None
    native_slice: bool = False
    export_leases: dict[int, BufferExport] = field(default_factory=dict)
    last_export_token: int = 0

    def change_export_lease(self, token: int, *, retain: bool) -> None:
        owner = self.owner
        if owner is None or not isinstance(self.data, Buffer) or self.data.identity not in owner._vmm_buffers:
            raise ValueError("Direct MPI lease requires a live exportable allocation")
        if token < _EXTERNAL_BORROW_TOKEN_BASE:
            raise ValueError("invalid Direct MPI export token")
        exported = self.export_leases.get(token)
        if retain:
            if token <= self.last_export_token:
                raise ValueError("Direct MPI retain requires a new export token")
            self.last_export_token = token
            owner._export_buffer(self.data, partial(self.export_leases.__setitem__, token))  # noqa: SLF001
        elif exported is not None:
            # The owner ledger is authoritative if interrupted between either pair of updates.
            if exported.token in owner._buffer_exports:  # noqa: SLF001
                owner.release_export(exported)
            del self.export_leases[token]

    def wire_buffer(self) -> Buffer:
        """Return the local allocation or import window shared by views of this entry."""
        if isinstance(self.data, Buffer):
            return self.data
        if self.wire is None:
            raise ValueError("remote buffer entry has no wire descriptor a task arg can name")
        return self.wire

    @property
    def addr(self) -> int:
        if isinstance(self.data, Buffer):
            return int(self.data.base)
        if isinstance(self.data, SharedMemoryAttachment):
            return self.data.address
        if hasattr(self.data, "data_ptr"):
            return int(self.data.data_ptr)
        return ctypes.addressof(self.data)

    @property
    def shm_name(self) -> str:
        if isinstance(self.data, Buffer):
            if self.data.shm is None or self.data.backend_kind != BackendKind.POSIX_SHM:
                raise ValueError("remote buffer is not backed by SharedMemory")
            return self.data.shm.name
        if not isinstance(self.data, SharedMemoryAttachment):
            raise ValueError("remote buffer is not backed by SharedMemory")
        return self.data.name

    def close(self) -> None:
        if self.borrowed_domain is not None:
            self.released = True
            return
        if isinstance(self.data, Buffer):
            # Releasing through the owning Worker is what additionally drops its registry entry; a
            # session-scoped Buffer has no such entry and closes directly.
            owner = self.owner
            if owner is None:
                self.data.close()
            # release_buffer() can raise (the Buffer is still referenced by an in-flight run):
            # self.owner must stay set until it actually succeeds, or a retried close() would
            # see owner=None and fall through to self.data.close() -- bypassing the in-flight
            # guard entirely and leaving the owner's registry entry behind.
            elif self.data.address_space == AddressSpace.DEVICE:
                owner._free_device_buffer(self.data)
            else:
                owner.release_buffer(self.data)
            self.owner = None
            return
        if isinstance(self.data, SharedMemoryAttachment):
            if self.owner is not None and self.wire is not None:
                self.owner._release_mpi_host_window(self.wire.identity)  # noqa: SLF001
            else:
                self.data.close()
        self.owner = None


def _load_import_target(target: str) -> Callable[..., Any]:
    module_name, qualname = parse_python_import_target(target)
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"remote callable {target!r} is not callable")
    require_synchronous_callback(obj, f"remote callable {target!r}")
    return obj


def _format_remote_error(prefix: str, exc: BaseException) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    encoded = f"{prefix}: {text}".encode("utf-8", errors="replace")
    return encoded[:MAX_ERROR_BYTES].decode("utf-8", errors="ignore")


def _validate_python_import_command(command: RegisterCallableCommand) -> Callable[..., Any]:
    if command.callable_kind != CallableKind.PYTHON_IMPORT:
        raise ValueError("REMOTE_TASK_DISPATCHER only accepts PYTHON_IMPORT in protocol v1")
    if command.payload_version != 1:
        raise ValueError("PYTHON_IMPORT payload_version must be 1")
    target = command.payload.decode("utf-8")
    module, qualname = parse_python_import_target(target)
    rebuilt = hashid_to_digest(compute_callable_hashid(build_python_import_descriptor(module, qualname)))
    if rebuilt != command.digest:
        raise ValueError("PYTHON_IMPORT callable hashid does not match canonical descriptor")
    return _load_import_target(target)


def _prepare_chip_callable(command: RegisterCallableCommand, manifest: dict[str, Any]) -> ChipCallable:
    if command.callable_kind != CallableKind.CHIP_CALLABLE:
        raise ValueError("CHIP_CALLABLE command expected")
    if command.payload_version != 1:
        raise ValueError("CHIP_CALLABLE payload_version must be 1")
    payload = decode_remote_chip_callable_payload(command.payload)
    if payload.blob_location != ChipCallableBlobLocation.INLINE_BLOB:
        raise ValueError("CHIP_CALLABLE STAGED_BLOB is unsupported without a negotiated staged-blob adapter")
    if hashlib.sha256(payload.inline_blob).digest() != payload.blob_sha256:
        raise ValueError("CHIP_CALLABLE executable blob SHA-256 mismatch")
    callable_obj = ChipCallable.from_bytes(payload.inline_blob)
    platform = str(manifest.get("platform", ""))
    runtime = str(manifest.get("runtime", ""))
    rebuilt_descriptor = build_chip_callable_descriptor(target=callable_obj, platform=platform, runtime=runtime)
    if rebuilt_descriptor != payload.descriptor_bytes:
        raise ValueError("CHIP_CALLABLE descriptor does not match executable blob or endpoint context")
    rebuilt_digest = hashid_to_digest(compute_callable_hashid(rebuilt_descriptor))
    if rebuilt_digest != command.digest:
        raise ValueError("CHIP_CALLABLE callable hashid does not match canonical descriptor")
    return callable_obj


def _prepare_register_callable(command_payload: bytes, manifest: dict[str, Any]) -> tuple[RegisterCallableCommand, Any]:
    command = decode_register_callable_command(command_payload)
    if command.target_registry == RemoteRegistryTarget.WORKER_SUBTREE:
        if (
            int(manifest["remote_worker_level"]) < 3
            or command.callable_kind != CallableKind.PYTHON_SERIALIZED
            or command.payload_version != 1
        ):
            raise ValueError("WORKER_SUBTREE requires a scheduler Worker, PYTHON_SERIALIZED and payload version 1")
        if hashlib.sha256(command.payload).digest() != command.digest:
            raise ValueError("WORKER_SUBTREE registration envelope digest mismatch")
        return command, command.payload
    if command.target_registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
        target_callable = _validate_python_import_command(command)
        validate_child_orchestration(target_callable)
        return command, target_callable
    if command.target_registry == RemoteRegistryTarget.REMOTE_CHIP_WORKER:
        if int(manifest.get("remote_worker_level", 3)) != 2:
            raise ValueError("REMOTE_CHIP_WORKER requires an L2 session")
        callable_obj = _prepare_chip_callable(command, manifest)
        return command, callable_obj
    raise ValueError("unsupported remote callable target/kind combination")


def _decode_digest_command(command_payload: bytes) -> tuple[bytes, CallableKind, RemoteRegistryTarget]:
    command = decode_digest_callable_command(command_payload)
    if (
        command.target_registry == RemoteRegistryTarget.WORKER_SUBTREE
        and command.callable_kind != CallableKind.PYTHON_SERIALIZED
    ):
        raise ValueError("WORKER_SUBTREE requires PYTHON_SERIALIZED")
    return command.digest, command.callable_kind, command.target_registry


def _control_reply(
    conn: _ExecutorChannel,
    manifest: dict[str, Any],
    sequence: int,
    control_name: ControlName,
    version: int,
    error_code: int,
    error_message: str,
) -> None:
    session_id = int(manifest["session_id"])
    worker_id = int(manifest["worker_id"])
    payload = encode_control_reply(sequence, control_name, version, error_code, error_message)
    conn.send_frame(FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, sequence), payload)


def _control_result_reply(
    conn: _ExecutorChannel,
    manifest: dict[str, Any],
    sequence: int,
    control_name: ControlName,
    version: int,
    result: bytes,
) -> None:
    session_id = int(manifest["session_id"])
    worker_id = int(manifest["worker_id"])
    payload = encode_control_reply(sequence, control_name, version, 0, "", bytes(result))
    conn.send_frame(FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, sequence), payload)


def _copy_command_header(data: bytes) -> tuple[int, int, int, int, int, bytes]:
    if len(data) < 36:
        raise ValueError("remote buffer copy command is truncated")
    worker_id, buffer_id, generation, offset, size = struct.unpack_from("<iQQQQ", data, 0)
    return int(worker_id), int(buffer_id), int(generation), int(offset), int(size), data[36:]


def _buffer_key(buffer_id: int, generation: int) -> tuple[int, int]:
    return int(buffer_id), int(generation)


def _import_wire_buffer(request: ImportBufferRequest, shm: SharedMemoryAttachment) -> Buffer:
    """Name the owner's allocation while exposing only the importing worker's grant."""
    export_desc = request.export_desc
    return Buffer(
        identity=remote_backing_identity(export_desc.owner_worker_id, export_desc.buffer_id, export_desc.generation),
        owner_worker_path_id=intern_worker_path(f"remote/{int(export_desc.owner_worker_id)}"),
        address_space=AddressSpace.HOST,
        access=ACCESS_MODES[request.requested_access_flags],
        backend_kind=BackendKind.POSIX_SHM_WINDOW,
        nbytes=export_desc.nbytes,
        body=shm.name.encode("utf-8") + struct.pack("<Q", export_desc.offset),
        base=shm.address + export_desc.offset,
    )


def _register_mpi_host_window(
    worker: Worker, window: Buffer, shm: SharedMemoryAttachment, import_id: int, owner_worker_id: int
) -> Buffer:
    """Give each borrowed mapping its own staging identity, retaining the storage identity for dependencies."""
    borrowed = replace(
        window,
        identity=CanonicalIdentity(worker._mpi_window_owner_id, import_id, window.identity.generation),  # noqa: SLF001
        backend_kind=BackendKind.FORK_SHM_WINDOW,
        body=struct.pack("<Q", window.base) + window.body[-8:],
    )
    # The native window descriptor already carries the byte origin. An extra
    # storage offset would shift the scheduler's footprint a second time.
    worker._mpi_host_windows[borrowed.identity] = _MpiHostWindow(  # noqa: SLF001
        borrowed.to_descriptor(), (window.identity, owner_worker_id, 0, shm.size), shm
    )
    return borrowed


def _resolve_task_scalars(args: RemoteTaskArgsWire, resolve_domain_context: Callable[[Any], int] | None) -> list[int]:
    scalars = list(args.scalars)
    for binding in args.domain_contexts:
        if resolve_domain_context is None:
            raise ValueError("domain context arguments require a target L2 resolver")
        if binding.scalar_index >= len(scalars) or scalars[binding.scalar_index] != 0:
            raise ValueError("domain context scalar is not an unbound placeholder")
        scalars[binding.scalar_index] = resolve_domain_context(binding)
    return scalars


def _close_inline_backings(backings: list[Buffer], release: Callable[[Buffer], None] | None = None) -> Exception | None:
    first_error = None
    pending = []
    for backing in backings:
        try:
            if release is None:
                backing.close()
            else:
                release(backing)
        except Exception as exc:  # noqa: BLE001 -- each backing has a separate lifetime.
            pending.append(backing)
            logging.getLogger(__name__).exception("Failed to close a remote TASK inline buffer")
            if first_error is None:
                first_error = exc
    backings[:] = pending
    return first_error


_CHUNK_COMMANDS = frozenset(
    (
        ControlName.OPEN_HOST_STAGE,
        ControlName.WRITE_HOST_STAGE,
        ControlName.READ_HOST_STAGE,
        ControlName.CLOSE_HOST_STAGE,
        ControlName.OPEN_HOST_INOUT,
        ControlName.CLOSE_HOST_INOUT,
        ControlName.TAKE_HOST_CHUNK,
        ControlName.ZERO_HOST_RANGE,
    )
)
_FD_COMMANDS = frozenset((ControlName.CONNECT_HOST_FD, ControlName.IMPORT_HOST_FD, ControlName.RELEASE_HOST_FD))
_STAGE_COMMANDS = _CHUNK_COMMANDS | _FD_COMMANDS
_OPEN_COMMANDS = frozenset((ControlName.OPEN_HOST_STAGE, ControlName.OPEN_HOST_INOUT))
_STAGE_VIEW = struct.Struct("<IQI")
_FD_META = struct.Struct("<QB")
_STAGE_CHUNK = struct.Struct("<QIQI")


@cache
def _fallocate():
    # The descriptor comes from memfd_create. Keep the mapping and its file
    # size stable while returning acknowledged pages to the kernel.
    fn = ctypes.CDLL(None).fallocate
    fn.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64)
    fn.restype = ctypes.c_int
    return fn


def _punch_hole(fd: int, offset: int, length: int) -> bool:
    keep_size = 1
    punch_hole = 2
    return _fallocate()(fd, keep_size | punch_hole, offset, length) == 0


class _PrivateHostImage:
    """Private SUB storage, including any untransmitted leading gap."""

    def __init__(self, size: int, initial: memoryview | None = None):
        self.fd: int | None = None
        if size <= STAGE_CHUNK_BYTES:
            self.storage = memoryview(bytearray(size if initial is None else initial))
        else:
            self.storage = memoryview(self._map(size))
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.storage))

    def _map(self, size: int) -> mmap.mmap:
        if size >= 128 << 20:
            try:
                _fallocate()
                fd = _create_memfd()
                try:
                    os.ftruncate(fd, size)
                    mapping = mmap.mmap(fd, size)
                    weakref.finalize(self, os.close, fd)
                except BaseException:
                    os.close(fd)
                    raise
                self.fd = fd
                return mapping
            except (AttributeError, OSError):
                pass  # The result remains readable without early reclamation.
        return mmap.mmap(-1, size, access=mmap.ACCESS_COPY)


@dataclass
class _StageView:
    backing: Buffer | _PrivateHostImage
    size: int
    direction: int
    offset: int
    written: int = 0
    taken: int = 0
    released: int = 0
    gaps: list[tuple[int, int]] | None = None

    def write(self, data: memoryview) -> None:
        if isinstance(self.backing, _PrivateHostImage):
            self.backing.storage[self.written : self.written + len(data)] = data
        else:
            ctypes.memmove(self.backing.base + self.written, bytes(data), len(data))
        self.written += len(data)

    def read(self, offset: int, size: int, *, take: bool) -> bytes | memoryview:
        if take:
            self._take(offset, size)
        elif offset < self.taken:
            raise ValueError("Host result prefix already consumed")
        start = self.offset + offset
        if isinstance(self.backing, _PrivateHostImage):
            return self.backing.storage[start : start + size]
        return ctypes.string_at(self.backing.base + start, size)

    def _take(self, offset: int, size: int) -> None:
        if not isinstance(self.backing, _PrivateHostImage) or offset != self.taken:
            raise ValueError("invalid Host result cursor")
        # The next ordered request acknowledges the preceding synchronous send.
        # Only discard complete pages strictly before the requested range.
        end = (self.offset + offset) // mmap.PAGESIZE * mmap.PAGESIZE
        if offset and end > self.released and self.backing.fd is not None:
            # Even a refused hint leaves the data owned until CLOSE.
            _punch_hole(self.backing.fd, self.released, end - self.released)
            self.released = end
        self.taken += size


class _HostImports:
    """An ordered MPI lane pairs each import with one authenticated descriptor packet."""

    def __init__(self, worker: Worker | None, local: bool):
        self.worker = worker
        self.local = local
        self.link: socket.socket | None = None
        self.imports: dict[bytes, Buffer] = {}

    def close_link(self, cleanup_errors) -> None:
        # EOF tells the parent that this rank has finished synchronous FD access.
        if self.link is not None:
            try:
                self.link.close()
            except Exception as exc:
                if cleanup_errors is None:
                    raise
                cleanup_errors.append(exc)

    def control(self, command: ControlName, data: bytes, *, reject: bool = False) -> bytes:
        if command == ControlName.CONNECT_HOST_FD:
            self._connect(data)
        elif command == ControlName.IMPORT_HOST_FD:
            self._import(data, reject=reject)
        elif command == ControlName.RELEASE_HOST_FD:
            self.release(data)
        else:
            raise ValueError("unsupported Host FD command")
        return b""

    def _connect(self, data: bytes) -> None:
        if not self.local or self.link is not None or len(data) != 52:
            raise ValueError("invalid Direct MPI Host FD connection")
        link = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            link.settimeout(5)
            link.connect(b"\0" + data[:20])
            link.sendall(data[20:])
            link.setblocking(False)
            self.link = link
        except BaseException:
            link.close()
            raise

    @contextlib.contextmanager
    def receive(self, key: bytes):
        if self.link is None:
            raise ValueError("missing Host FD connection")
        # Even a refused IMPORT consumes exactly one sequenced packet. If pairing
        # is lost, retire only the socket; MPI can still release existing keys.
        fds: list[int] = []
        try:
            try:
                packet, fds, flags, _ = socket.recv_fds(self.link, HOST_FD_KEY.size, 1, socket.MSG_CMSG_CLOEXEC)
                if (
                    flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
                    or len(fds) != 1
                    or len(packet) != HOST_FD_KEY.size
                    or packet != key
                ):
                    raise ValueError("invalid Host FD packet")
            except BaseException:
                self.link.close()
                raise
            yield fds[0]
        finally:
            for fd in fds:
                os.close(fd)

    def _import(self, data: bytes, *, reject: bool) -> None:
        packet = data[: HOST_FD_KEY.size]
        buffer = None
        try:
            with self.receive(packet) as fd:
                if reject:
                    raise RuntimeError("remote L2 accepts only resource cleanup after a task failure")
                if packet in self.imports:
                    raise ValueError("duplicate Host FD packet")
                size, access = _FD_META.unpack(data[HOST_FD_KEY.size :])
                if self.worker is None:
                    identity = CanonicalIdentity(*HOST_FD_KEY.unpack(packet))
                    buffer = create_host_fd_buffer(identity, size, AccessMode(access), fd)
                else:
                    buffer = self.worker._new_mpi_host_buffer(size, AccessMode(access), fd)  # noqa: SLF001
            # Publish only after the received descriptor has closed successfully.
            self.imports[packet] = buffer
        except BaseException:
            if buffer is not None:
                self.imports.pop(packet, None)
                if self.worker is None:
                    buffer.close()
                else:
                    self.worker.release_buffer(buffer)
            raise

    def copy_control(self, data, worker_id, buffers) -> None:
        if not self.local or self.worker is None or self.worker.level != 2:
            raise ValueError("Host FD copies require a local MPI L2")
        # Link closure is the parent's last-resort access fence on lost replies.
        # Never use a cached mapping after a packet pairing error closed it.
        if self.link is not None and self.link.fileno() < 0:
            raise RuntimeError("Host FD link closed")
        owner, ident, generation, offset, size, key, start, upload = HOST_FD_COPY.unpack(data)
        if owner != worker_id or upload > 1:
            raise ValueError("invalid Host FD copy target or direction")
        entry = buffers.get(_buffer_key(ident, generation))
        if (
            entry is None
            or entry.released
            or not isinstance(entry.data, Buffer)
            or entry.data.address_space != AddressSpace.DEVICE
            or (entry.borrowed_domain is not None and not entry.native_slice)
            or offset + size > entry.nbytes
        ):
            raise ValueError("invalid Host FD copy device range")
        imported = self.imports[key]
        needed = AccessMode.READ if upload else AccessMode.WRITE
        if imported.access not in (needed, AccessMode.READWRITE):
            raise ValueError("Host FD copy exceeds imported permissions")
        with imported._pin_host_mapping() as view:  # noqa: SLF001
            if start + size > view.nbytes:
                raise ValueError("Host FD copy exceeds registered storage")
            if upload:
                self.worker.copy_to(entry.data, view, dst_offset=offset, src_offset=start, nbytes=size)
            else:
                if view.readonly:
                    raise ValueError("Host FD copy requires writable storage")
                self.worker.copy_from(view, entry.data, dst_offset=start, src_offset=offset, nbytes=size)

    def stage_batch(self, frame: Frame, *, reject: bool) -> StageAck:
        # A refused batch must still consume its remaining socket packets.
        # Undo only newly imported keys. Failed rollback fails the endpoint.
        data = bytes(frame.payload)
        imported = []
        stride = HOST_FD_KEY.size + _FD_META.size
        for offset in range(0, len(data), stride):
            entry = data[offset : offset + stride]
            key = entry[: HOST_FD_KEY.size]
            # Reserve rollback ownership for this batch, never for an older key.
            if not reject and key not in self.imports:
                imported.append(key)
            try:
                self._import(entry, reject=reject)
            except Exception:  # noqa: BLE001 -- mapping refusal is local to the successor
                if not reject:
                    logging.getLogger(__name__).exception(
                        "Staged Host FD import failed for worker=%d token=%d record=%d",
                        frame.header.worker_id,
                        frame.header.sequence,
                        offset // stride,
                    )
                reject = True
        if reject:
            for key in imported:
                self.release(key)
            return StageAck.IMPORT_REJECTED
        return StageAck.IMPORTED

    def resolve(self, descriptor) -> Buffer:
        identity = descriptor.identity
        key = host_fd_key(identity)
        buffer = self.imports.get(key)
        if buffer is None or buffer.closed or buffer.nbytes != descriptor.nbytes or buffer.access != descriptor.access:
            raise ValueError("missing or inconsistent Host FD import")
        return buffer

    def release(self, data: bytes) -> None:
        if not self.local or len(data) != HOST_FD_KEY.size:
            raise ValueError("invalid Host FD release")
        if data in self.imports:
            if self.worker is None:
                self.imports[data].close()
            else:
                self.worker.release_buffer(self.imports[data])
            del self.imports[data]


class _ForwardHostPool:
    """Retain a bounded set of private Host mappings for one nested L3 session."""

    _MAX_SLOTS = 32
    _MAX_BYTES = 16 * MAX_INLINE_PAYLOAD_BYTES

    def __init__(self, worker: Worker):
        self.worker = worker
        self.idle: list[Buffer] = []
        self.count = 0
        self.nbytes = 0
        self.discarding: dict[CanonicalIdentity, Buffer] = {}

    def acquire(self, size: int, access: AccessMode) -> tuple[Buffer, bool]:
        """Return a task buffer and whether its storage contains a previous task's bytes."""
        # Only the command loop owns this queue. Never wait for another loan.
        for index, slot in enumerate(self.idle):
            if slot.nbytes == size and slot.access == access:
                self.idle.pop(index)
                return self.worker._lend_mpi_host_buffer(slot), True  # noqa: SLF001
        slot = self.worker.create_buffer(size)
        slot.access = access
        if (
            self.count >= self._MAX_SLOTS
            or self.nbytes + size > self._MAX_BYTES
            or slot.backend_kind != BackendKind.SHARED_FD_SLICE
        ):
            return slot, False
        self.count += 1
        self.nbytes += size
        return self.worker._lend_mpi_host_buffer(slot), False  # noqa: SLF001

    def release(self, buffer: Buffer, *, reuse: bool = False) -> None:
        # A failed child release must retry the original backing, never the
        # revoked descriptor and never an idle slot from a later request.
        key = buffer.identity
        slot = self.discarding.get(key)
        if slot is None:
            slot = self.worker._retire_mpi_host_loan(buffer)  # noqa: SLF001
            if slot is None:
                self.worker.release_buffer(buffer)
                return
            if reuse:
                self.idle.append(slot)
                return
            self.discarding[key] = slot
        self.worker.release_buffer(slot)
        del self.discarding[key]
        self.count -= 1
        self.nbytes -= slot.nbytes


def _private_stage_access(direction: int) -> AccessMode:
    # The wire direction limits access to the caller's bytes. An output has no upload,
    # but the callee can read its own results on a separate, private backing.
    return AccessMode.READ if direction == REMOTE_BUFFER_ACCESS_READ else AccessMode.READWRITE


class _ChunkStage:
    """One ordered MPI endpoint owns one temporary set until readback or abort."""

    def __init__(self):
        self.token = 0
        self.views: dict[int, _StageView] = {}
        self.used = False
        self.complete = False
        self.retained = False
        self.single_inout = False

    def close(self) -> None:
        while self.views:
            index = next(iter(self.views))
            self._release(self.views[index])
            del self.views[index]
        self.single_inout = False

    def _release(self, view: _StageView) -> None:
        # Private images are owned by their last exported view.
        pass

    def open_error(self, name: ControlName, previous: int, default: int = 1) -> int:
        if name in _OPEN_COMMANDS:
            return OPEN_ADOPTED if self.token != previous else OPEN_NOT_ADOPTED
        return default

    def require_region(self, index: int, size: int, direction: int) -> _StageView:
        view = self.views.get(index)
        if view is None or view.size != size:
            raise ValueError("Host stage does not match TASK")
        if view.direction != direction or (direction & 1 and view.written != size):
            raise ValueError("Host stage direction mismatch or incomplete upload")
        return view

    def _allocate(self, index: int, size: int, direction: int, initial: memoryview | None = None) -> None:
        self.views[index] = _StageView(
            _PrivateHostImage(size, initial), size, direction, 0, written=size if initial is not None else 0
        )

    def _begin(self, token: int) -> None:
        if token <= self.token or self.views:
            raise ValueError("stale or busy Host stage")
        self.token = token
        self.used = self.complete = False

    def _open(self, token: int, data: bytes | memoryview) -> bytes:
        self._begin(token)
        count = struct.unpack_from("<I", data, 8)[0]
        if not 0 < count <= MAX_TENSORS:
            raise ValueError("invalid Host stage count")
        pos = 12
        total = 0
        for _ in range(count):
            index, size, direction = _STAGE_VIEW.unpack_from(data, pos)
            pos += _STAGE_VIEW.size
            total += size
            if (
                index in self.views
                or index >= MAX_TENSORS
                or not size
                or total > MAX_STAGE_BYTES
                or direction not in (1, 2, 3)
            ):
                raise ValueError("invalid Host stage extent or direction")
            self._allocate(index, size, direction)
        if pos != len(data):
            raise ValueError("trailing Host stage data")
        # Advertise only guarantees shared by every region in this allocation.
        if all(isinstance(v.backing, _PrivateHostImage) for v in self.views.values()):
            caps = STAGE_ZEROED
            if all(isinstance(v.backing, _PrivateHostImage) and v.backing.fd is not None for v in self.views.values()):
                caps |= STAGE_RECLAIM
            return bytes([caps])
        return b""

    def _close_host_inout(self, data: bytes | memoryview) -> bytes | memoryview:
        if len(data) != 8 or not self.single_inout or not self.complete or self.retained:
            raise ValueError("invalid Host result close")
        view = self.views[0]
        # A private slice owns the bytes through the send. Worker loans
        # must be copied before release can recycle the backing.
        result = view.read(0, view.size, take=False)
        self.close()
        return result

    def _zero_range(self, data: bytes | memoryview) -> bytes:
        token, index, offset, size = _STAGE_CHUNK.unpack(data)
        view = self.views.get(index)
        if (
            not token
            or token != self.token
            or self.single_inout
            or self.used
            or view is None
            or not isinstance(view.backing, _PrivateHostImage)
            or not view.direction & 1
            or offset != view.written
            or not size
            or offset + size > view.size
        ):
            raise ValueError("invalid Host zero range")
        # Only fresh private images can skip bytes. Keep the holes lazy even
        # when TASK restores a nonzero leading offset.
        if view.gaps is None:
            view.gaps = []
        if len(view.gaps) >= MAX_TENSORS:
            raise ValueError("too many Host zero ranges")
        view.written += size
        view.gaps.append((offset, view.written))
        return b""

    def control(self, command: ControlName, data: bytes | memoryview) -> bytes | memoryview:
        token = struct.unpack_from("<Q", data)[0]
        if command == ControlName.OPEN_HOST_STAGE:
            return self._open(token, data)
        if command == ControlName.OPEN_HOST_INOUT:
            size = len(data) - 8
            if not 0 < size <= STAGE_CHUNK_BYTES:
                raise ValueError("invalid Host input size")
            self._begin(token)
            self._allocate(0, size, 3, memoryview(data)[8:])
            self.single_inout = True
            return b""
        if command == ControlName.ZERO_HOST_RANGE:
            return self._zero_range(data)
        if token != self.token or not token:
            raise ValueError("Host stage generation mismatch")
        if command == ControlName.CLOSE_HOST_STAGE:
            if len(data) != 8:
                raise ValueError("invalid Host stage close")
            self.close()
            # An abandoned Run still owns its views until Worker teardown.
            return b"\x01" if self.retained else b""
        if command == ControlName.CLOSE_HOST_INOUT:
            return self._close_host_inout(data)
        if self.single_inout:
            raise ValueError("expected Host result or abort")
        _, index, offset, size = _STAGE_CHUNK.unpack_from(data)
        view = self.views[index]
        if not 0 < size <= STAGE_CHUNK_BYTES or offset + size > view.size:
            raise ValueError("invalid Host stage chunk")
        if command == ControlName.WRITE_HOST_STAGE:
            if self.used or not view.direction & 1 or offset != view.written or len(data) != _STAGE_CHUNK.size + size:
                raise ValueError("invalid Host stage upload")
            view.write(memoryview(data)[_STAGE_CHUNK.size :])
            return b""
        if (
            command not in (ControlName.READ_HOST_STAGE, ControlName.TAKE_HOST_CHUNK)
            or not self.complete
            or not view.direction & 2
            or len(data) != _STAGE_CHUNK.size
        ):
            raise ValueError("invalid Host stage readback")
        return view.read(offset, size, take=command == ControlName.TAKE_HOST_CHUNK)


class _SubHostStage(_ChunkStage):
    """SUB imports live across tasks, independently of each task's private copies."""

    def __init__(self, *, local: bool):
        super().__init__()
        self.fd = _HostImports(None, local)

    def control(self, command: ControlName, data: bytes | memoryview) -> bytes | memoryview:
        if command in _FD_COMMANDS:
            try:
                return self.fd.control(command, bytes(data))
            except OSError:
                if command != ControlName.CONNECT_HOST_FD:
                    raise
                # Co-located ranks can still have separate socket namespaces.
                return b"\x01"
        return super().control(command, data)

    def shutdown(self) -> None:
        self.close()
        # A leaked callback view can prevent one release. Still drain all other imports.
        with contextlib.ExitStack() as cleanup:
            if self.fd.link is not None:
                cleanup.callback(self.fd.link.close)
            for key in self.fd.imports:
                cleanup.callback(self.fd.release, key)


class _HostStage(_ChunkStage):
    def __init__(self, worker: Worker, local: bool, *, forward: bool = False):
        super().__init__()
        self.worker = worker
        self.local = local
        self.fd = _HostImports(worker, local)
        self.pool = None
        if forward and worker.level == 3 and worker._mpi_host_links:  # noqa: SLF001
            self.pool = _ForwardHostPool(worker)

    def close(self) -> None:
        if self.retained:
            return
        super().close()

    def _release(self, view: _StageView) -> None:
        backing = view.backing
        assert not isinstance(backing, _PrivateHostImage)
        if self.pool is None:
            self.worker.release_buffer(backing)
        else:
            self.pool.release(backing, reuse=self.complete)

    def _allocate(self, index: int, size: int, direction: int, initial: memoryview | None = None) -> None:
        if self.pool is not None:
            access = _private_stage_access(direction)
            buf, reused = self.pool.acquire(size, access)
        else:
            buf = self.worker.create_buffer(size)
            reused = False
        self.views[index] = _StageView(buf, size, direction, 0)
        # Reserve space before the rank can fault pages into a sparse mapping.
        if hasattr(os, "posix_fallocate") and hasattr(buf.shm, "_fd"):
            os.posix_fallocate(getattr(buf.shm, "_fd"), 0, size)
        if initial is not None:
            self.views[index].write(initial)
        elif reused and direction == 2:
            # Output-only stages have no upload to overwrite a previous result.
            ctypes.memset(buf.base, 0, size)

    def control(self, command: ControlName, data: bytes, *, reject_import: bool = False) -> bytes:
        if command in _FD_COMMANDS:
            return self.fd.control(command, data, reject=reject_import)
        if command not in _CHUNK_COMMANDS:
            raise ValueError("unsupported Host stage command")
        result = super().control(command, data)
        assert isinstance(result, bytes)
        return result

    def bind(self, args: RemoteTaskArgsWire) -> dict[int, Buffer]:
        # Worker views name their compact Buffer by arena origin. Read-only
        # aliases borrow one owner. An output or H2D snapshot has its own region.
        staged = {
            i: sc.desc for i, sc in enumerate(args.remote_desc) if sc.desc is not None and sc.desc.flags & HOST_STAGED
        }
        if not staged and not self.views:
            return {}
        if self.used or (self.single_inout and len(args.tensors) != 1):
            raise ValueError("Host stage does not match TASK")
        self.used = True
        regions: dict[int, Buffer] = {}
        bindings = {}
        for index, desc in staged.items():
            tensor = args.tensors[index]
            size = tensor.buffer.nbytes
            origin = desc.inline_payload_offset
            if (
                desc.generation != self.token
                or tensor.byte_offset + desc.nbytes > size
                or origin + size > MAX_STAGE_BYTES
            ):
                raise ValueError("stale or incomplete Host stage")
            tag, _ = decode_tensor_argument(desc, tensor.buffer)
            direction = _required_remote_access_for_tag(tag)
            backing = regions.get(origin)
            if backing is None:
                view = self.require_region(index, size, direction)
                assert isinstance(view.backing, Buffer)
                backing = regions[origin] = view.backing
                backing.access = _private_stage_access(direction)
            elif direction != REMOTE_BUFFER_ACCESS_READ or backing.access != AccessMode.READ or size != backing.nbytes:
                raise ValueError("invalid Host stage alias")
            bindings[index] = backing
        cursor = 0
        for origin, backing in sorted(regions.items()):
            if origin != cursor:
                raise ValueError("invalid Host stage layout")
            cursor += backing.nbytes
        if len(regions) != len(self.views):
            raise ValueError("Host stage does not match TASK")
        return bindings


def _materialize_task_args(  # noqa: PLR0912, PLR0913 -- inline and resident Host buffers have separate owners
    args: RemoteTaskArgsWire,
    buffers: dict[tuple[int, ...], _RemoteBufferEntry],
    worker_id: int,
    *,
    mint_inline_buffer: Callable[[int], Buffer],
    host_writebacks: list[Buffer] | None = None,
    resolve_domain_context: Callable[[Any], int] | None = None,
    release_inline_buffer: Callable[[Buffer], None] | None = None,
    forward_mapped_host: bool = False,
    chip_host_none: bool = False,
    stage: _HostStage | None = None,
    chip_handle: CallableHandle | None = None,
    allow_map: bool = False,
) -> tuple[TaskArgs, list[Buffer]]:
    """The wire ``TaskArgs`` a remote TASK's orchestration function receives.

    The wire carries each argument as the submitter's own ``REMOTE_SIDECAR`` ``Tensor``: its view
    (shapes, strides, dtype) is taken verbatim, and the sidecar names the local backing that view is
    rebuilt over. Every element is therefore a ``Tensor`` over a backing this runner holds, so an
    orchestration function forwards its own args to a chip child exactly as one at any other level
    does. The returned ``Buffer`` list is the session-scoped backings minted for this task's
    HOST_INLINE payloads. An abandoned Run retains its arguments until the Worker tree stops.
    """
    if chip_handle is not None and args.callable_refs:
        raise ValueError("L2 tasks cannot receive handle arguments")
    if len(args.remote_desc) != len(args.tensors):
        raise ValueError("remote TASK descriptor count does not match tensor count")
    chip = None
    staged: dict[int, Buffer] = {}
    inline_inputs: dict[tuple[int, int], Buffer] = {}
    if stage is not None:
        if chip_handle is not None and args.tensors:
            chip = stage.worker._resolve_handle(chip_handle, expected_namespace="LOCAL_CHIP").target  # noqa: SLF001
        staged = stage.bind(args)
    task_args = TaskArgs()
    inline_backings: list[Buffer] = []
    writeback_size = 0
    scalars = _resolve_task_scalars(args, resolve_domain_context)

    try:
        for index, (tensor, sidecar) in enumerate(zip(args.tensors, args.remote_desc)):
            if not sidecar.present:
                raise ValueError("remote TASK tensor payload requires a RemoteTensorRef sidecar")
            desc = sidecar.desc
            if desc is None:
                raise ValueError("remote TASK descriptor is marked present but missing")
            view_extent = _tensor_extent_bytes(tensor)
            if view_extent > desc.nbytes:
                raise ValueError("remote TASK descriptor nbytes is smaller than the tensor view extent")
            inline = desc.address_space == RemoteAddressSpace.HOST_INLINE and not desc.flags & (HOST_STAGED | HOST_FD)
            if tensor.byte_offset + (view_extent if inline else desc.nbytes) > tensor.buffer.nbytes:
                raise ValueError("remote TASK descriptor view range exceeds the wire backing")
            tag, transfer = decode_tensor_argument(desc, tensor.buffer)
            if chip is not None:
                _validate_call_direction(chip, index, tag)
            window_origin = 0
            if desc.address_space == RemoteAddressSpace.HOST_INLINE and desc.flags & HOST_FD:
                if stage is None or not stage.local or desc.nbytes != view_extent:
                    raise ValueError("Host FD requires a same-host Direct MPI endpoint and a valid view")
                if (transfer == TensorTransfer.MAP and not allow_map) or (
                    transfer == TensorTransfer.NONE and not (chip_host_none or forward_mapped_host)
                ):
                    raise ValueError("Host FD transfer is unavailable on this endpoint")
                backing = stage.fd.resolve(tensor.buffer)
                byte_offset = tensor.byte_offset
            elif desc.address_space == RemoteAddressSpace.HOST_INLINE:
                if transfer == TensorTransfer.NONE and not (forward_mapped_host or chip_host_none):
                    raise ValueError("HOST/NONE requires a nested Direct MPI L3 or HBG L2")
                if desc.flags & HOST_STAGED:
                    if stage is None or not stage.used or view_extent != desc.nbytes:
                        raise ValueError("invalid Host stage binding")
                    backing, byte_offset = staged[index], tensor.byte_offset
                else:
                    writeback = bool(desc.flags & HOST_INLINE_WRITEBACK)
                    writeback_size += desc.nbytes * writeback
                    if writeback and (host_writebacks is None or writeback_size > MAX_INLINE_PAYLOAD_BYTES):
                        raise ValueError("invalid Host writeback for remote TASK")
                    access = _private_stage_access(_required_remote_access_for_tag(tag))
                    if tensor.byte_offset + view_extent > desc.nbytes or (writeback and tensor.byte_offset):
                        raise ValueError("invalid inline Host view")
                    key = (desc.inline_payload_offset, desc.inline_payload_len)
                    if not writeback and key in inline_inputs:
                        backing = inline_inputs[key]
                    else:
                        backing = _materialize_inline_payload(
                            args, desc, mint_inline_buffer, access, stage.pool if stage is not None else None
                        )
                        inline_backings.append(backing)
                        if not writeback:
                            inline_inputs[key] = backing
                    byte_offset = tensor.byte_offset
                    if writeback and host_writebacks is not None:
                        host_writebacks.append(backing)
            else:
                entry = _resolve_session_backing(desc, buffers, worker_id, placeholder=tensor.buffer)
                # The wire uses owner coordinates. The local mapping starts at the window.
                window_origin = entry.offset
                backing, byte_offset = entry.wire_buffer(), int(desc.offset)
            if int(tensor.byte_offset) != int(byte_offset):
                raise ValueError("remote TASK tensor byte_offset disagrees with its sidecar range")
            byte_offset -= window_origin
            # Keep the registered descriptor until child submission can validate and pin the backing.
            view = backing.tensor(tensor.shapes, tensor.dtype, strides=tensor.strides, byte_offset=byte_offset)
            task_args.add_tensor(view, tag, transfer=transfer)
        for scalar in scalars:
            task_args.add_scalar(int(scalar))
    except BaseException:
        # A rejected arg leaves the caller no list to release, so the backings minted for the args
        # that did decode are released here.
        _close_inline_backings(inline_backings, release_inline_buffer)
        raise

    return task_args, inline_backings


def _tensor_extent_bytes(tensor) -> int:
    """Return the validated Tensor view extent, including gaps from explicit strides."""
    if len(tensor.shapes) != len(tensor.strides):
        raise ValueError("remote TASK tensor shape and stride counts disagree")
    last_element = 0
    for shape, stride in zip(tensor.shapes, tensor.strides):  # noqa: B905
        last_element += (int(shape) - 1) * int(stride)
    return (last_element + 1) * int(get_element_size(tensor.dtype))


def _materialize_inline_payload(
    args: RemoteTaskArgsWire,
    desc: RemoteTensorDesc,
    mint_inline_buffer: Callable[[int], Buffer],
    access: AccessMode,
    pool: _ForwardHostPool | None = None,
) -> Buffer:
    start = int(desc.inline_payload_offset)
    end = start + int(desc.inline_payload_len)
    payload = args.inline_payload[start:end]
    if len(payload) != desc.inline_payload_len:
        raise ValueError("HOST_INLINE payload range exceeds inline arena")
    if pool is None:
        backing = mint_inline_buffer(len(payload))
    else:
        backing, _ = pool.acquire(len(payload), access)
    ctypes.memmove(backing.base, payload, len(payload))
    backing.access = access
    return backing


def _resolve_session_backing(
    desc: RemoteTensorDesc,
    buffers: dict[tuple[int, ...], _RemoteBufferEntry],
    worker_id: int,
    *,
    placeholder=None,
) -> _RemoteBufferEntry:
    if desc.owner_worker_id == worker_id and desc.address_space == RemoteAddressSpace.REMOTE_DEVICE:
        key = _buffer_key(desc.buffer_id, desc.generation)
    elif desc.address_space in (RemoteAddressSpace.REMOTE_WINDOW, RemoteAddressSpace.UB_LDST):
        key = (desc.owner_worker_id, desc.buffer_id, desc.generation, desc.rkey_or_token)
    else:
        raise ValueError("remote TASK descriptor names a different worker without an imported buffer handle")
    entry = buffers.get(key)
    if entry is None:
        raise KeyError("remote TASK descriptor names an unknown or stale buffer/import generation")
    if entry.released:
        raise ValueError("remote TASK descriptor references a released buffer/import")
    if entry.borrowed_domain is not None and buffer_reference(entry.wire_buffer()).to_descriptor() != placeholder:
        raise ValueError("remote TASK borrowed backing does not match its registered descriptor")
    if desc.offset < entry.offset or desc.offset + desc.nbytes > entry.offset + entry.nbytes:
        raise ValueError("remote TASK descriptor range exceeds buffer/import")
    return entry


class _L2EndpointFailure(RuntimeError):
    """Do not acknowledge an ordered completion on an unsafe command path."""


class _CcuLaneFenced(RuntimeError):
    """A successor closed the shared native lane while a front was still active."""

    front: tuple[RunHandle, Callable[[], None]] | None = None


def _confirmed_run_failure(run: RunHandle, native: Any, error: BaseException) -> bool:
    return (
        native is not None
        and run._terminal  # noqa: SLF001
        and not run._finalization_abandoned  # noqa: SLF001
        and (
            # activate() and wait() can report distinct instances of the same
            # rolled-back refusal. Other failures must be the published error.
            (isinstance(error, RunPreparationRefused) and isinstance(run._finalization_error, RunPreparationRefused))  # noqa: SLF001
            or (run._finalization_error is error and not native._owner_recovery_required)  # noqa: SLF001
        )
    )


class _StagePhase(Enum):
    VALIDATED = auto()
    QUEUED = auto()
    PREPARED = auto()
    LAUNCH_DEFERRED = auto()
    ACTIVATED = auto()
    CANCELLING = auto()


@dataclass
class _NestedRun:
    parent: ParentCancellation
    owners: contextlib.ExitStack = field(default_factory=contextlib.ExitStack)
    submission: Future[RunHandle] | None = None
    release_front: Callable[[], None] | None = None

    def join(self) -> RunHandle:
        assert self.submission is not None
        try:
            return self.submission.result()
        finally:
            if self.release_front is not None:
                self.release_front()
                self.release_front = None


@dataclass
class _PreparedTask:
    wire: TaskPayloadWire
    target: CallableHandle | Callable[..., Any]
    args: TaskArgs
    backings: list[Buffer]
    writebacks: list[Buffer]
    staged_run: tuple[RunHandle, Callable[[], None]] | None = None
    phase: _StagePhase = _StagePhase.VALIDATED
    nested: _NestedRun | None = None
    ccu: ChipCcuRunSet | None = None
    bindings: tuple[tuple[int, int, int], ...] = ()


class _DelegatedRegions:
    """Keep the provider and its release replay state local to one MPI session."""

    def __init__(self) -> None:
        self.store: ProviderRegionStore | None = None
        self.transactions = ProviderTransactionTable(retry_release=True)

    @property
    def holds_resources(self) -> bool:
        return self.store is not None and self.store.holds_resources

    def dispatch(
        self,
        inner_worker: Worker,
        manifest: dict[str, Any],
        control: ControlPayload,
        flags: int,
        task_admission_closed: bool,
    ) -> bytes:
        if control.control_version != 1 or flags:
            raise ValueError("delegated region requires a single-target v1 control")
        mpi_path = manifest.get("mpi_worker_path")
        if not isinstance(mpi_path, str):
            raise ValueError("delegated region control requires a Direct MPI rank")
        with memoryview(bytearray(control.command_bytes)) as region_frame:
            request = parse_request(region_frame)
            if task_admission_closed and request.operation is not DelegatedRegionOperation.DELEGATED_RELEASE:
                raise RuntimeError("L2 is draining and only delegated region release is allowed")
            if inner_worker.level == 2:
                if not supports_mpi_delegated_region(str(manifest["platform"]), str(manifest["runtime"])):
                    raise ValueError("delegated region control requires an A2/A3 or A5 TMR provider")
                local_path = f"L3/L2[{int(manifest['worker_id'])}]"
                if request.provider_path not in (mpi_path.encode("ascii"), local_path.encode("ascii")):
                    raise ValueError("delegated region provider does not match the destination rank")
                if self.store is None:
                    environment = (
                        RegionEnvironmentKind.SIM
                        if str(manifest["platform"]).endswith("sim")
                        else RegionEnvironmentKind.ONBOARD
                    )
                    self.store = ProviderRegionStore(
                        RegionAllocationContext(
                            environment_kind=environment,
                            target=DeviceAllocationTarget(int(manifest["device_ids"][0])),
                        ),
                        identity_allocator=LocalEndpointBufferIdentityAllocator(
                            mpi_region_owner_id(int(manifest["session_id"]), int(manifest["rank"]))
                        ),
                        retry_release=True,
                        mpi_rank=int(manifest["rank"]),
                    )
                handle_terminal_delegated_region(region_frame, self.transactions, self.store)
            else:
                _forward_delegated_region(inner_worker, mpi_path, region_frame)
            return bytes(region_frame)

    def sweep(self, manifest: dict[str, Any], cleanup_errors: list[BaseException] | None) -> None:
        if self.store is None:
            return
        try:
            # SHUTDOWN can come from a forwarding rank without Host unmap
            # confirmation. Sweep only unpublished allocations and releases
            # already authorized by the Host.
            try:
                debts = _provider_sweep_debt_errors(self.store.sweep(release_active=False))
            except BaseException as exc:
                raise ProviderRegionDrainUnconfirmed("delegated region sweep did not complete") from exc
            if debts:
                first_debt = debts[0]
                raise ProviderRegionDrainUnconfirmed(
                    f"delegated region cleanup incomplete: {first_debt}"
                ) from first_debt
            if self.store.holds_resources:
                raise ProviderRegionDrainUnconfirmed(
                    f"rank {manifest.get('rank')} device {manifest.get('device_ids')}: "
                    "delegated region cleanup is unconfirmed; no complete provider release was observed"
                )
        except BaseException as exc:
            if cleanup_errors is None:
                raise
            cleanup_errors.append(exc)


def _resolve_chip_handle(
    installed: dict[tuple[RemoteRegistryTarget, CallableKind, bytes], list[CallableHandle]], digest: bytes
) -> CallableHandle | None:
    handles = installed.get((RemoteRegistryTarget.REMOTE_CHIP_WORKER, CallableKind.CHIP_CALLABLE, digest))
    return handles[-1] if handles else None


def _run_command_loop(  # noqa: PLR0912, PLR0913, PLR0915
    conn: _ExecutorChannel,
    manifest: dict[str, Any],
    inner_worker: Worker,
    *,
    dispatch_registry: dict[bytes, Callable[..., Any]] | None = None,
    cleanup_errors: list[BaseException] | None = None,
    run_task: Callable[..., None] | None = None,
    before_fatal_close: Callable[[BaseException], None] | None = None,
    cancellation: SessionCancellation | None = None,
    forward_mapped_host: bool = False,
    poll_staging: bool = False,
    defer_early_launch: Callable[[int], bool] | None = None,
) -> None:
    """Collect release errors separately when the caller supplies a cleanup ledger.

    With a collector, command exceptions propagate even when buffer release fails.
    Without a collector, release errors propagate directly.
    """
    session_id = int(manifest["session_id"])
    worker_id = int(manifest["worker_id"])
    label = f"remote worker_id={worker_id}"
    if "mpi_worker_path" in manifest:
        label += f" path={manifest['mpi_worker_path']}"
        if inner_worker.level == 2 and manifest.get("device_ids"):
            label += f" device={manifest['device_ids'][0]}"
    dispatch_registry = dict(dispatch_registry or {})
    prepared_dispatcher: dict[bytes, Callable[..., Any]] = {}
    prepared_inner: dict[tuple[RemoteRegistryTarget, CallableKind, bytes], tuple[Any, float]] = {}
    inner_handles: dict[tuple[RemoteRegistryTarget, CallableKind, bytes], list[CallableHandle]] = {}
    next_buffer_id = 1
    next_export_id = 1
    next_import_id = 1
    buffers: dict[tuple[int, ...], _RemoteBufferEntry] = {}
    # One nonce per runner incarnation, backing the identity of every buffer this loop mints itself
    # (the inner Worker mints its own for the ones it owns).
    session_owner_instance_id = mint_owner_instance_id()
    global_comm_inits: dict[str, Any] = {}
    regions = _DelegatedRegions()

    def unregister_inner(registry: RemoteRegistryTarget, kind: CallableKind, digest: bytes) -> None:
        key = (registry, kind, digest)
        handles = inner_handles.get(key, [])
        # If COMMIT never ran, rollback must preserve any older registration.
        prepared = prepared_inner.pop(key, None) is not None
        handle = handles[-1] if handles and not prepared else None
        if registry == RemoteRegistryTarget.WORKER_SUBTREE:
            inner_worker._unregister_subtree(digest, handle)  # noqa: SLF001
        elif handle is not None:
            inner_worker._unregister_direct(handle)  # noqa: SLF001
        if handle is None:
            return
        handles.pop()
        if not handles:
            inner_handles.pop(key)

    def revoke_domain_buffers(domain_id: int, generation: int) -> None:
        for key, entry in list(buffers.items()):
            if entry.borrowed_domain == (domain_id, generation):
                entry.close()
                buffers.pop(key)

    def register_domain_buffers(
        domain_id: int, generation: int, backings: tuple[Buffer, ...], *, native: bool = False
    ) -> bytes:
        nonlocal next_buffer_id
        domain_key = (domain_id, generation)
        registered = {
            entry.wire_buffer().identity: key for key, entry in buffers.items() if entry.borrowed_domain == domain_key
        }
        references = []
        for backing in backings:
            key = registered.get(backing.identity)
            if key is None:
                key = _buffer_key(next_buffer_id, generation)
                next_buffer_id += 1
                buffers[key] = _RemoteBufferEntry(
                    backing,
                    backing.nbytes,
                    generation,
                    RemoteAddressSpace.REMOTE_DEVICE,
                    borrowed_domain=domain_key,
                    native_slice=native,
                )
            references.append((buffer_reference(backing).to_descriptor(), *key))
        return encode_domain_buffer_refs(references)

    def mint_session_buffer(nbytes: int) -> Buffer:
        """A Host backing this loop owns, under a buffer_id no other one in the session reuses.

        Every session-minted identity draws from the one counter, so a consumer's map-once import
        cache never sees two different backings arrive under one identity.
        """
        nonlocal next_buffer_id
        if inner_worker.level == 2 or forward_mapped_host:
            return inner_worker.create_buffer(max(1, int(nbytes)))
        buffer_id = next_buffer_id
        next_buffer_id += 1
        return create_host_shared_buffer(
            int(nbytes),
            session_owner_instance_id,
            buffer_id=buffer_id,
            owner_worker_path=f"remote/{worker_id}",
        )

    release_inline_buffer = None
    if inner_worker.level == 2:
        # Direct chip execution has no inner orchestration Run to cancel.
        cancellation = None
        feature_flags = HELLO_FEATURE_REMOTE_CHIP
        release_inline_buffer = inner_worker.release_buffer
    else:
        feature_flags = FEATURE_TASK_CANCEL if cancellation is not None else 0
        if forward_mapped_host:
            release_inline_buffer = inner_worker.release_buffer
            feature_flags |= HELLO_FEATURE_L3_HOST_ARGS
    staging_grant = 0
    chip = inner_worker._chip_worker if poll_staging and inner_worker.level == 2 else None  # noqa: SLF001
    if poll_staging:
        staging_grant = int(manifest["staging_grant"])
        if inner_worker.level == 3:
            if cancellation is None or staging_grant > 2:
                raise RuntimeError("MPI L3 staging requires cancellation and at most two requests")
        elif chip is not None:
            staging_grant = min(staging_grant, int(chip._run_slot_grant))  # noqa: SLF001
        else:
            raise RuntimeError("MPI L2 staging requires an initialized chip worker")
        if staging_grant < 1:
            raise ValueError("MPI task staging requires a positive grant")
    nested = inner_worker.level == 3 and staging_grant > 1
    staged: dict[int, _PreparedTask | Exception] = {}
    trace_staging = inner_worker.level == 2 and os.environ.get("SIMPLER_MPI_L2_TRACE") == "1"

    def trace_task(event: str, token: int, **fields: object) -> None:
        if trace_staging:
            attributes = " ".join(f"{name}={value}" for name, value in fields.items())
            print(f"S9_L2 {event} worker={worker_id} token={token} ns={time.monotonic_ns()} {attributes}", flush=True)

    # None when idle, False for an ordinary front, True for a CCU front.
    ccu_front: bool | None = None

    def prepare(task: TaskPayloadWire) -> _PreparedTask:
        bindings = getattr(task.args, "ccu_bindings", ())
        if bindings and (inner_worker.level != 2 or not manifest.get("local_mpi_chip") or run_task is None):
            raise ValueError("CCU requires a co-located MPI L2")
        task.config.output_prefix = _level_capture_prefix(task.config.output_prefix, inner_worker)
        if inner_worker.level == 2:
            target = _resolve_chip_handle(inner_handles, task.callable_digest)
        else:
            target = dispatch_registry.get(task.callable_digest)
        if target is None:
            raise KeyError(f"remote TASK dispatcher has no callable hashid {task.callable_digest.hex()}")
        writebacks: list[Buffer] = []
        args, backings = _materialize_task_args(
            task.args,
            buffers,
            worker_id,
            mint_inline_buffer=mint_session_buffer,
            stage=stage,
            chip_handle=target if inner_worker.level == 2 and isinstance(target, CallableHandle) else None,
            allow_map=inner_worker.level == 2 and manifest.get("mpi_local_host_map") is True,
            host_writebacks=writebacks if inner_worker.level == 2 or forward_mapped_host else None,
            resolve_domain_context=lambda binding: inner_worker._resolve_domain_context_scalar(binding, worker_id),  # noqa: SLF001
            release_inline_buffer=release_inline_buffer,
            forward_mapped_host=forward_mapped_host,
            chip_host_none=(
                inner_worker.level == 2
                and supports_mpi_l2_host_none(str(manifest.get("platform", "")), str(manifest.get("runtime", "")))
            ),
        )
        return _PreparedTask(task, target, args, backings, writebacks, bindings=bindings)

    def take_staged(token: int) -> _PreparedTask | Exception:
        if token not in staged:
            raise ValueError("MPI staging token does not name a prepared task")
        return staged.pop(token)

    def reply_stage(token: int, disposition: StageAck) -> None:
        conn.send_frame(FrameHeader(FrameType.TASK_STAGE_ACK, session_id, worker_id, token), bytes([disposition]))

    def staged_native(task: _PreparedTask):
        assert task.staged_run is not None
        run_id = task.staged_run[0]._run_id  # noqa: SLF001
        assert run_id is not None
        return inner_worker._chip_run_for(run_id)  # noqa: SLF001

    def require_staged_native(task: _PreparedTask):
        native = staged_native(task)
        if native is None:
            raise RuntimeError("MPI staged task lost its native run")
        return native

    def submit_deferred(task: _PreparedTask) -> None:
        options: dict[str, Any] = {}
        if task.bindings:
            dispatch, task.ccu = inner_worker._prepare_mpi_ccu(task.bindings)  # noqa: SLF001
            options["dispatch_id"] = dispatch
        try:
            task.staged_run = inner_worker._submit_cancellable_l2(  # noqa: SLF001
                task.target, task.args, task.wire.config, cancel_requested=False, defer_launch=True, **options
            )
        except BaseException as exc:
            if task.ccu is not None and inner_worker._source_context_failed is True:  # noqa: SLF001
                raise _PreparationCleanupError(
                    f"{type(exc).__name__}: {exc}; L2 submission rollback unconfirmed"
                ) from exc
            if task.ccu is not None:
                try:
                    task.ccu.discard()
                except Exception as cleanup:
                    raise _PreparationCleanupError(f"{type(exc).__name__}: {exc}; cleanup: {cleanup}") from exc
                task.ccu = None
            raise

    def activate_staged(task: _PreparedTask) -> None:
        assert task.staged_run is not None
        try:
            native = require_staged_native(task)
            if task.ccu is not None:
                task.ccu.begin()
            native.activate()
        except RunPreparationRefused:
            # Native preparation rolled back, but the published handle still owns its Worker references.
            with contextlib.suppress(RunPreparationRefused):
                task.staged_run[0].wait()
            raise

    def submit_nested(task: _PreparedTask, request: _NestedRun) -> RunHandle:
        assert not isinstance(task.target, CallableHandle)
        refs = task.wire.args.callable_refs
        installed = {key[2]: values[-1] for key, values in inner_handles.items() if values} if refs else {}
        with request.parent.activate(inner_worker):
            request.owners.enter_context(borrow_arguments(inner_worker, task.args, refs, installed))
            return inner_worker._submit_dispatched(task.target, task.args, task.wire.config)  # noqa: SLF001

    graph_executor: ThreadPoolExecutor | None = None
    deferred_cancel: Frame | None = None
    deferred_release_error: Exception | None = None

    def close_parent_args(sequence: int, release: Callable[[], Exception | None]) -> Exception | None:
        # release_buffer takes the same lock as graph construction. A second
        # graph waiting for feedback must not obstruct the first result.
        # At depth two only one successor can own the prior private copies.
        pending = next(iter(staged.values()), None)
        successor = pending.nested if nested and isinstance(pending, _PreparedTask) else None
        if successor is None or successor.submission is None or successor.submission.done():
            return release()

        def release_front() -> None:
            nonlocal deferred_release_error
            if error := release():
                failure = RuntimeError(f"{label} sequence={sequence} Host argument cleanup: {error}")
                failure.__cause__ = error
                if cleanup_errors is not None:
                    cleanup_errors.append(failure)
                elif deferred_release_error is None:
                    deferred_release_error = failure

        assert successor.release_front is None
        successor.release_front = release_front
        return None

    def retire_chip(task: _PreparedTask, token: int) -> None:
        assert task.staged_run is not None
        run, request_cancel = task.staged_run
        native = require_staged_native(task)
        try:
            if not native.launched:
                native.abandon()
                run.wait()
            elif task.phase == _StagePhase.CANCELLING:
                run.wait()
            else:
                # An ordered successor may already be executing independently.
                # Give it a bounded drain before signalling peer failure. Never
                # write its output back to the cancelled parent operation.
                try:
                    run.wait(timeout=0.05)
                except TimeoutError:
                    request_cancel()
                    run.wait()
        except Exception as exc:  # noqa: BLE001 -- wait also raises the finalized task's own error
            # Only a published task failure with proven last use permits a
            # cancellation receipt. Keep the error on the original handle.
            if not _confirmed_run_failure(run, native, exc):
                raise
            if task.bindings:
                logging.getLogger(__name__).error("Cancelled CCU run worker=%d token=%d: %s", worker_id, token, exc)
        if task.ccu is not None:
            if task.ccu.started:
                raise RuntimeError("started CCU mission requires coordinated shutdown")
            task.ccu.discard()
            task.ccu = None

    def retire_staged(task: _PreparedTask, token: int) -> None:
        if task.nested is not None:
            try:
                if deferred_cancel is None:
                    task.nested.parent.request()
                run = None
                # A callback can observe cancellation while it is still building.
                with contextlib.suppress(Exception):
                    run = task.nested.join()
                abandoned = False
                if run is not None:
                    try:
                        run.wait()
                    except Exception:  # noqa: BLE001 -- only a confirmed terminal retires the request
                        if not run.finalized:
                            raise
                    abandoned = run._finalization_abandoned  # noqa: SLF001
                if (
                    inner_worker._defer_abandoned_input_release(  # noqa: SLF001
                        task.args, partial(_close_inline_backings, task.backings, release_inline_buffer)
                    )
                    or abandoned
                ):
                    raise RuntimeError("MPI child run retirement unconfirmed")
            finally:
                task.nested.parent.close()
                task.nested.owners.close()
        if task.staged_run is not None:
            retire_chip(task, token)
        if error := _close_inline_backings(task.backings, release_inline_buffer):
            raise error

    # A failed front can fence native abandonment until all peers stop. Keep
    # ownership separate from the ordered tokens, which CANCEL/ACTIVATE consume.
    # None identifies the failed front, whose result has already been delivered.
    retained: dict[int | None, _PreparedTask] = {}

    def reclaim_retained() -> None:
        # Operation 13 has discarded the tracked run sets and closed the native
        # lane, including unlaunched runs. Never replay discard or launch here.
        for token, task in tuple(retained.items()):
            if task.staged_run is not None:
                # begin() may fail before activate()/wait(). The Python handle
                # still owns its callable and Buffer uses after native shutdown.
                run = task.staged_run[0]
                if not run.finalized:
                    native = require_staged_native(task)
                    try:
                        run.wait()
                    except Exception as exc:
                        if not _confirmed_run_failure(run, native, exc):
                            raise
                        logging.getLogger(__name__).error(
                            "Retained CCU run worker=%d token=%s: %s", worker_id, token, exc
                        )
                if run._finalization_abandoned:  # noqa: SLF001
                    raise RuntimeError("CCU task retirement unconfirmed")
                task.staged_run = None
            if error := _close_inline_backings(task.backings, release_inline_buffer):
                raise error
            del retained[token]

    def drain_staged(*, ccu_stop: bool = False) -> bool:
        errors = []
        for token in tuple(staged):
            if isinstance(task := take_staged(token), _PreparedTask):
                if (ccu_stop or (task_admission_closed and task.bindings)) and task.phase != _StagePhase.ACTIVATED:
                    retained[token] = task
                    continue
                try:
                    retire_staged(task, token)
                except BaseException as error:  # noqa: BLE001
                    errors.append(error)
        if errors:
            if cleanup_errors is None:
                raise errors[0]
            cleanup_errors.extend(errors)
        return not errors

    def close_admission(*, ccu_stop: bool = True) -> None:
        nonlocal task_admission_closed, staging_drained
        if task_admission_closed:
            return
        task_admission_closed = True
        drained_tokens.update(dict.fromkeys(staged))
        staging_drained = drain_staged(ccu_stop=ccu_stop)

    def prepare_successor(task: _PreparedTask, token: int) -> StageAck:
        if nested:
            # PREPARED here means the L3 can accept LAUNCH. Only its L2
            # endpoints can report actual device submission.
            if not inner_worker._can_submit_dispatched(1):  # noqa: SLF001
                return StageAck.VALIDATED
            task.phase = _StagePhase.PREPARED
            return StageAck.PREPARED
        if chip is None or chip._admissible_run_resource_sets < 2:  # noqa: SLF001
            return StageAck.VALIDATED
        if next(iter(staged)) != token:
            # Acknowledge ownership now so cancellation never waits for head promotion.
            task.phase = _StagePhase.QUEUED
            return StageAck.QUEUED
        if task.bindings and ccu_front is False:
            # Only a CCU front has a parent stop barrier. A failed successor
            # rollback must not interrupt an ordinary Run still using Host
            # storage. ACTIVATE will create the run set after it retires.
            return StageAck.VALIDATED
        try:
            submit_deferred(task)
        except RunPreparationRefused as error:
            trace_task("prepare_declined", token, reason=str(error))
            return StageAck.VALIDATED
        except BaseException as error:
            if task.bindings and isinstance(error, Exception) and not isinstance(error, _L2EndpointFailure):
                # Run-set preparation or discard failed before launch. Return
                # the original error on ACTIVATE without failing the front.
                retained[token] = task
                staged[token] = error
                close_admission()
                drained_tokens[token] = error
                return StageAck.VALIDATED
            # The Worker retains the reservation until owner cleanup if native
            # submission failed without a rollback proof. Do not unmap it here.
            take_staged(token)
            raise
        if require_staged_native(task).preparation_disposition.name == "NATIVE_PREPARED":
            task.phase = _StagePhase.PREPARED
            return StageAck.PREPARED
        return StageAck.VALIDATED

    def report_progress(sequence: int, current: Any) -> None:
        nonlocal launch_reported
        if not launch_reported and current.launched:
            conn.send_frame(FrameHeader(FrameType.TASK_PROGRESS, session_id, worker_id, sequence), b"")
            launch_reported = True
        if not staged:
            return
        token, task = next(iter(staged.items()))
        if isinstance(task, _PreparedTask) and task.staged_run is not None and task.phase == _StagePhase.VALIDATED:
            if require_staged_native(task).preparation_disposition.name == "NATIVE_PREPARED":
                conn.send_frame(
                    FrameHeader(FrameType.TASK_PROGRESS, session_id, worker_id, sequence),
                    struct.pack("<Q", token),
                )
                task.phase = _StagePhase.PREPARED

    def check_staging(frame: Frame) -> None:
        header = frame.header
        if not poll_staging or staging_grant < 2:
            raise _L2EndpointFailure("MPI L2 task staging is unavailable")
        if not header.sequence or header.flags:
            raise _L2EndpointFailure("invalid MPI staging identity")
        if header.frame_type == FrameType.TASK_STAGE:
            if not frame.payload:
                raise _L2EndpointFailure("empty MPI staging payload")
        elif header.frame_type == FrameType.TASK_IMPORT_FD:
            count, extra = divmod(len(frame.payload), HOST_FD_KEY.size + _FD_META.size)
            if (
                not stage.local
                or extra
                or not 1 <= count <= 8
                or header.sequence in staged
                or header.sequence in drained_tokens
            ):
                raise _L2EndpointFailure("invalid MPI staging FD import")
        elif len(frame.payload) != (8 if header.frame_type == FrameType.TASK_ACTIVATE else 0):
            raise _L2EndpointFailure("invalid MPI staging payload length")

    def require_staging_drain() -> None:
        if task_admission_closed and not staging_drained:
            raise RuntimeError("cannot confirm MPI task retirement after a failed staging drain")

    drained_tokens: dict[int, Exception | None] = {}

    def settle_drained(kind: FrameType, token: int) -> None:
        # The front failed with resources still owned. Pending preparations
        # were drained before publishing that failure. Settle crossing frames
        # without touching another buffer or launching work. As for a rejected
        # descriptor, ACTIVATE reports the failure on the ordered reply lane.
        if kind == FrameType.TASK_STAGE:
            if token in drained_tokens or len(drained_tokens) >= staging_grant - 1:
                raise _L2EndpointFailure("invalid MPI staging window after failure")
            drained_tokens[token] = None
        elif token not in drained_tokens:
            raise _L2EndpointFailure("unknown MPI staging token after failure")
        if kind == FrameType.TASK_CANCEL:
            require_staging_drain()
            if error := drained_tokens.pop(token):
                logging.getLogger(__name__).error(
                    "Cancelled CCU preparation worker=%d token=%d: %s", worker_id, token, error
                )
            reply_stage(token, StageAck.RETAINED if token in retained else StageAck.CANCELLED)
        elif kind != FrameType.TASK_LAUNCH:
            reply_stage(token, StageAck.VALIDATED)

    def launch_staged(task: _PreparedTask, token: int, draining: bool) -> None:
        nonlocal graph_executor
        if nested:
            # The device grant may have narrowed since our PREPARED reply.
            # Keep draining the front. ACTIVATE submits this graph exactly once.
            if not draining or not inner_worker._can_submit_dispatched(1):  # noqa: SLF001
                task.phase = _StagePhase.LAUNCH_DEFERRED
                return
            # A graph may block inside TaskCompletion.wait(). Keep the
            # command thread available to deliver the previous result.
            if graph_executor is None:
                graph_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="simpler-child-graph")
            request = _NestedRun(ParentCancellation())
            request.submission = graph_executor.submit(submit_nested, task, request)
            task.nested = request
            task.phase = _StagePhase.ACTIVATED
            return
        native = require_staged_native(task)
        # A successor can prepare a distinct workspace, but must not start
        # while either task still owns the communicator's CCU missions.
        if ccu_front or task.ccu is not None or (defer_early_launch is not None and defer_early_launch(token)):
            task.phase = _StagePhase.LAUNCH_DEFERRED
            return
        native.activate()
        trace_task("early_activate", token, submitted=int(native.launched))
        task.phase = _StagePhase.ACTIVATED

    def cancel_staged(token: int) -> None:
        if isinstance(task := take_staged(token), _PreparedTask):
            try:
                retire_staged(task, token)
            except Exception:
                if not task.bindings or task.phase == _StagePhase.ACTIVATED:
                    raise
                # A crossing cancellation can be the first operation to
                # observe a failed discard or Host unmap.
                logging.getLogger(__name__).exception(
                    "CCU cancellation cleanup failed worker=%d token=%d", worker_id, token
                )
                retained[token] = task
                close_admission()
                reply_stage(token, StageAck.RETAINED)
                return
        reply_stage(token, StageAck.CANCELLED)

    def stage_command(frame: Frame, *, draining: bool = False) -> None:
        nonlocal deferred_cancel
        check_staging(frame)
        token = frame.header.sequence
        if frame.header.frame_type == FrameType.TASK_IMPORT_FD:
            result = stage.fd.stage_batch(frame, reject=task_admission_closed)
            trace_task("fd_import", token, result=int(result))
            reply_stage(token, result)
            return
        if task_admission_closed:
            settle_drained(frame.header.frame_type, token)
            return
        if frame.header.frame_type == FrameType.TASK_CANCEL:
            if (
                draining
                and isinstance(waiting := staged.get(token), _PreparedTask)
                and waiting.staged_run is not None
                and require_staged_native(waiting).launched
            ):
                # A launched successor waits behind the front's device event.
                # Signal it now, but keep polling for PEER_CANCEL on the front.
                if deferred_cancel is not None:
                    raise _L2EndpointFailure("duplicate MPI cancellation of a launched successor")
                _, request_cancel = waiting.staged_run
                request_cancel()
                waiting.phase = _StagePhase.CANCELLING
                deferred_cancel = frame
                return
            cancel_staged(token)
            return
        if frame.header.frame_type == FrameType.TASK_LAUNCH:
            task = staged.get(token)
            if not isinstance(task, _PreparedTask) or next(iter(staged)) != token:
                raise RuntimeError("MPI early launch does not name the first prepared task")
            if task.phase != _StagePhase.PREPARED:
                raise RuntimeError("MPI early launch requires an unactivated native preparation")
            launch_staged(task, token, draining)
            return
        if frame.header.frame_type == FrameType.TASK_PREPARE:
            task = staged.get(token)
            if not isinstance(task, _PreparedTask) or task.phase != _StagePhase.QUEUED or next(iter(staged)) != token:
                raise RuntimeError("MPI preparation requires a queued successor at the head")
            task.phase = _StagePhase.VALIDATED
            trace_task("promoted", token)
        else:
            if token in staged or len(staged) >= staging_grant - 1:
                raise RuntimeError("MPI L2 staging token is duplicate or the preparation queue is full")
            trace_task("stage_received", token, queued=len(staged) + 1)
            # Invalid wire lengths cannot establish a staging identity. Only
            # descriptor errors on a decoded task can wait for ACTIVATE.
            wire = decode_task_payload(bytes(frame.payload))
            try:
                task = prepare(wire)
            except Exception as exc:  # noqa: BLE001 -- activate reports the task's own descriptor rejection
                staged[token] = exc
                reply_stage(token, StageAck.VALIDATED)
                return
            staged[token] = task
        disposition = prepare_successor(task, token)
        if task.phase != _StagePhase.QUEUED:
            trace_task("prepare_returned", token, native=int(disposition == StageAck.PREPARED))
        reply_stage(token, disposition)

    def progress_staging(frame: Frame) -> None:
        stage_command(frame, draining=True)
        # A fenced CCU front needs the parent to coordinate a stop.
        if retained and chip is not None and not chip.communication_cleanup_confirmed():
            raise _CcuLaneFenced(f"CCU cleanup unconfirmed after staging token={frame.header.sequence}")

    def run_nested(task: _PreparedTask, parent: ParentCancellation, sequence: int) -> None:
        # The ordered command owns result delivery. A staging token can
        # already own the very same run and its cancellation binding.
        request = task.nested or _NestedRun(parent)
        with request.owners:
            run = request.join() if request.submission else submit_nested(task, request)
            drain_nested(run, parent, sequence)

    def drain_nested(run: RunHandle, parent: ParentCancellation, sequence: int) -> None:
        nonlocal deferred_cancel
        try:
            conn.send_frame(FrameHeader(FrameType.TASK_PROGRESS, session_id, worker_id, sequence), b"")
            # Poll the two sources of progress without treating a graph's
            # own TimeoutError as a transient receive timeout.
            while inner_worker.wait_any((run,), timeout=0.0002) is None:
                incoming = conn.poll_parent_stage()
                if incoming is None:
                    continue
                if incoming.header.frame_type not in (
                    FrameType.TASK_STAGE,
                    FrameType.TASK_IMPORT_FD,
                    FrameType.TASK_LAUNCH,
                    FrameType.TASK_CANCEL,
                ):
                    raise _L2EndpointFailure("unexpected MPI command during nested dispatch")
                if incoming.header.frame_type == FrameType.TASK_CANCEL:
                    waiting = staged.get(incoming.header.sequence)
                    if isinstance(waiting, _PreparedTask) and waiting.nested is not None:
                        # Its retirement may depend on the current device event.
                        # Signal immediately, join after publishing the front result.
                        check_staging(incoming)
                        waiting.nested.parent.request()
                        deferred_cancel = incoming
                        break
                stage_command(incoming, draining=True)
            run.wait()
        except BaseException as exc:
            if run.finalized:
                raise
            # A broken staging lane cannot acknowledge the current request.
            parent.request()
            with contextlib.suppress(Exception):
                run.wait()
            raise _L2EndpointFailure("MPI parent command failed during nested dispatch") from exc

    def encode_task_failure(
        frame: Frame,
        task_token: int | None,
        prepared: _PreparedTask | Exception | None,
        exc: BaseException,
        parent_task: ParentCancellation | None,
    ) -> bytes:
        header = frame.header
        code = 1
        if inner_worker.level == 2 and task_admission_closed and regions.holds_resources:
            code = L2_DRAINING
        elif inner_worker.level == 3 and parent_task is not None and parent_task.l2_draining:
            code = L3_CHILD_DRAINING
        elif isinstance(exc, ParentTaskCancelled):
            return encode_completion(header.sequence, 108, str(exc))
        context = f"{label} sequence={header.sequence}"
        if task_token is not None:
            context += f" token={task_token}"
        if isinstance(prepared, _PreparedTask):
            context += f" hashid={prepared.wire.callable_digest.hex()}"
        elif header.frame_type == FrameType.TASK and len(frame.payload) >= 32:
            context += f" hashid={frame.payload[:32].hex()}"
        if isinstance(exc, _PreparationCleanupError):
            context += f" {exc}"
        elif code in (L2_DRAINING, L3_CHILD_DRAINING):
            # Preserve the native Region diagnostic ahead of a potentially long traceback.
            context += f" {exc}"
        return encode_completion(header.sequence, code, _format_remote_error(context, exc))

    if poll_staging:
        feature_flags |= HELLO_FEATURE_TASK_STAGING | (staging_grant << HELLO_PIPELINE_DEPTH_SHIFT)
        if manifest.get("mpi_local_stage") is True and staging_grant >= 2:
            feature_flags |= HELLO_FEATURE_STAGE_FD
    hello = HelloPayload(
        session_id=session_id,
        worker_id=worker_id,
        comm_profile=str(manifest.get("comm_profile", GLOBAL_DOMAIN_PROFILE_SIM)),
        feature_flags=feature_flags,
        ready_state=ReadyState.READY,
    )
    conn.send_frame(FrameHeader(FrameType.HELLO, session_id, worker_id, 0), encode_hello(hello))

    terminate_endpoint = False
    if inner_worker.level == 2:
        inner_worker._mpi_host_leaf = True  # noqa: SLF001
    stage = _HostStage(inner_worker, manifest.get("mpi_local_stage") is True, forward=forward_mapped_host)
    retire_inline_buffer = release_inline_buffer
    if stage.pool is not None:
        release_inline_buffer = stage.pool.release
        retire_inline_buffer = partial(stage.pool.release, reuse=True)
    task_admission_closed = False
    staging_drained = False
    try:
        while True:
            frame = conn.receive_frame()
            header = frame.header
            if header.session_id != session_id or header.worker_id != worker_id:
                raise RuntimeError("remote session received mismatched session or worker frame")
            if header.frame_type == FrameType.SHUTDOWN:
                return
            if header.frame_type in (
                FrameType.TASK_STAGE,
                FrameType.TASK_CANCEL,
                FrameType.TASK_LAUNCH,
                FrameType.TASK_PREPARE,
                FrameType.TASK_IMPORT_FD,
            ):
                stage_command(frame)
                continue
            if header.frame_type == FrameType.CONTROL:
                prior_token = stage.token
                fd_reply_started = False
                try:
                    control = decode_control(frame.payload)
                    command_bytes = bytes(control.command_bytes)
                    if task_admission_closed and control.control_name not in (
                        ControlName.IMPORT_HOST_FD,
                        ControlName.CLOSE_HOST_STAGE,
                        ControlName.RELEASE_HOST_FD,
                        ControlName.UNMAP_DOMAIN,
                        ControlName.RELEASE_DOMAIN,
                        ControlName.RELEASE_CHIP_DOMAIN,
                        ControlName.CHIP_CCU,
                        ControlName.DELEGATED_REGION,
                        ControlName.LEASE_L2_DEVICE_BUFFER,
                        ControlName.RETIRE_L3_DEVICE_EXPORT,
                    ):
                        raise RuntimeError("remote L2 accepts only resource cleanup after a task failure")
                    if control.control_name == ControlName.COPY_HOST_FD:
                        if control.control_version != 1:
                            raise ValueError("unsupported COPY_HOST_FD version")
                        stage.fd.copy_control(command_bytes, worker_id, buffers)
                        fd_reply_started = True
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name in _STAGE_COMMANDS:
                        if inner_worker.level != 2 and not forward_mapped_host:
                            raise ValueError("Host stages require Direct MPI L2 or L3")
                        result = stage.control(control.control_name, command_bytes, reject_import=task_admission_closed)
                        fd_reply_started = control.control_name in _FD_COMMANDS
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.PREPARE_REGISTER_CALLABLE:
                        received_at = time.monotonic()
                        registration, target = _prepare_register_callable(command_bytes, manifest)
                        digest, kind, registry = (
                            registration.digest,
                            registration.callable_kind,
                            registration.target_registry,
                        )
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            prepared_dispatcher[digest] = target
                        else:
                            prepared_inner[(registry, kind, digest)] = target, received_at
                        del registration
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COMMIT_REGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            if kind != CallableKind.PYTHON_IMPORT:
                                raise ValueError("COMMIT_REGISTER_CALLABLE target/kind mismatch")
                            if digest not in prepared_dispatcher:
                                raise KeyError("COMMIT_REGISTER_CALLABLE digest was not prepared")
                            dispatch_registry[digest] = prepared_dispatcher.pop(digest)
                        else:
                            key = (registry, kind, digest)
                            if key not in prepared_inner:
                                raise KeyError("COMMIT_REGISTER_CALLABLE inner digest was not prepared")
                            target, received_at = prepared_inner[key]
                            if registry == RemoteRegistryTarget.WORKER_SUBTREE:
                                handle = inner_worker._install_subtree(digest, target, received_at=received_at)  # noqa: SLF001
                            elif registry == RemoteRegistryTarget.REMOTE_CHIP_WORKER:
                                handle = inner_worker._register_direct(target)  # noqa: SLF001
                            else:
                                raise ValueError("COMMIT_REGISTER_CALLABLE unsupported inner callable kind")
                            inner_handles.setdefault(key, []).append(handle)
                            del prepared_inner[key]
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.ABORT_REGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            prepared_dispatcher.pop(digest, None)
                        else:
                            prepared_inner.pop((registry, kind, digest), None)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.UNREGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            if kind != CallableKind.PYTHON_IMPORT:
                                raise ValueError("UNREGISTER_CALLABLE target/kind mismatch")
                            prepared_dispatcher.pop(digest, None)
                            dispatch_registry.pop(digest, None)
                        else:
                            unregister_inner(registry, kind, digest)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.PREPARE_CALLABLE:
                        digest, kind, registry = _decode_digest_command(command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_CHIP_WORKER:
                            if inner_worker.level != 2 or (registry, kind, digest) not in inner_handles:
                                raise KeyError("PREPARE_CALLABLE names an unregistered CHIP callable")
                            _control_reply(
                                conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                            )
                            continue
                        if (
                            registry != RemoteRegistryTarget.REMOTE_TASK_DISPATCHER
                            or kind != CallableKind.PYTHON_IMPORT
                        ):
                            raise ValueError("PREPARE_CALLABLE target/kind mismatch")
                        if digest not in dispatch_registry:
                            raise KeyError("PREPARE_CALLABLE digest is not committed in dispatcher registry")
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.DELEGATED_REGION:
                        result = regions.dispatch(inner_worker, manifest, control, header.flags, task_admission_closed)
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name in (
                        ControlName.ALLOC_L2_DEVICE_BUFFER,
                        ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER,
                    ):
                        if inner_worker.level != 2:
                            raise ValueError("device allocation requires an L2 endpoint")
                        (nbytes,) = struct.unpack("<Q", command_bytes)
                        exportable = control.control_name == ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER
                        buf = inner_worker._malloc_device_buffer(
                            0,
                            nbytes,
                            exportable=exportable,
                            require_fabric=exportable and not manifest.get("local_mpi_chip"),
                        )
                        buffer_id = next_buffer_id
                        next_buffer_id += 1
                        generation = 1
                        buffers[_buffer_key(buffer_id, generation)] = _RemoteBufferEntry(
                            buf, nbytes, generation, RemoteAddressSpace.REMOTE_DEVICE, owner=inner_worker
                        )
                        if exportable:
                            allocation = inner_worker._vmm_buffers[buf.identity]
                            result = _pack_allocation(buffer_id, generation, allocation, nbytes)
                        else:
                            result = struct.pack("<QQ", buffer_id, generation)
                        _control_result_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            result,
                        )
                    elif control.control_name == ControlName.LEASE_L2_DEVICE_BUFFER:
                        if inner_worker.level != 2:
                            raise ValueError("lease operations require a Direct MPI L2")
                        buffer_id, generation, token, retain = _MPI_LEASE_REQUEST.unpack(command_bytes)
                        entry = buffers.get(_buffer_key(buffer_id, generation))
                        if entry is None or entry.released or retain not in (0, 1):
                            raise ValueError("invalid Direct MPI device lease request")
                        if task_admission_closed and retain:
                            raise RuntimeError("remote L2 cannot retain new device buffer exports after a task failure")
                        entry.change_export_lease(token, retain=bool(retain))
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.RETIRE_L3_DEVICE_EXPORT:
                        if inner_worker.level != 3:
                            raise ValueError("forwarded retirement requires a Direct MPI L3 endpoint")
                        token, operation = _REMOTE_EXPORT_RETIRE.unpack_from(command_bytes)
                        if operation not in (0, 1):
                            raise ValueError("forwarded retirement operation must be RETIRE (0) or ACK (1)")
                        inner_worker._retire_forwarded_device_export(  # noqa: SLF001
                            token, command_bytes[_REMOTE_EXPORT_RETIRE.size :], acknowledge=bool(operation)
                        )
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.ALLOC_REMOTE_BUFFER:
                        if len(command_bytes) != 8:
                            raise ValueError("ALLOC_REMOTE_BUFFER payload must be uint64 nbytes")
                        (nbytes,) = struct.unpack("<Q", command_bytes)
                        if nbytes == 0:
                            raise ValueError("ALLOC_REMOTE_BUFFER nbytes must be non-zero")
                        buffer_id = next_buffer_id
                        next_buffer_id += 1
                        generation = 1
                        # The exported POSIX name lets every forked child resolve this backing.
                        # The protocol's buffer_id is independent of the Buffer identity.
                        try:
                            buf = inner_worker._create_exportable_host_buffer(int(nbytes))  # noqa: SLF001
                            entry = _RemoteBufferEntry(
                                buf, int(nbytes), generation, RemoteAddressSpace.REMOTE_DEVICE, owner=inner_worker
                            )
                        except _NoBufferConsumerError:
                            # A runner with no forked child consumes its own buffers: the
                            # orchestration fn dereferences the mapping this process holds, which
                            # ``_materialize_task_args`` resolves from the entry. The backing is
                            # session-scoped instead of Worker-owned, and the loop's exit releases
                            # it — the two lifetimes are the same process.
                            buf = create_host_shared_buffer(
                                int(nbytes),
                                session_owner_instance_id,
                                buffer_id=buffer_id,
                                owner_worker_path=f"remote/{worker_id}",
                            )
                            entry = _RemoteBufferEntry(buf, int(nbytes), generation, RemoteAddressSpace.REMOTE_DEVICE)
                        key = _buffer_key(buffer_id, generation)
                        buffers[key] = entry
                        remote_addr = entry.addr
                        result = struct.pack(
                            "<iQQiQQQQ",
                            worker_id,
                            buffer_id,
                            generation,
                            int(RemoteAddressSpace.REMOTE_DEVICE),
                            int(nbytes),
                            remote_addr,
                            0,
                            0,
                        )
                        payload = encode_control_reply(
                            header.sequence, control.control_name, control.control_version, 0, "", result
                        )
                        conn.send_frame(
                            FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, header.sequence),
                            payload,
                        )
                    elif control.control_name == ControlName.FREE_REMOTE_BUFFER:
                        if len(command_bytes) != 20:
                            raise ValueError("FREE_REMOTE_BUFFER payload must be worker_id, buffer_id, generation")
                        owner_worker_id, buffer_id, generation = struct.unpack("<iQQ", command_bytes)
                        if int(owner_worker_id) != worker_id:
                            raise ValueError("FREE_REMOTE_BUFFER worker mismatch")
                        key = _buffer_key(buffer_id, generation)
                        entry = buffers.get(key)
                        if entry is not None:
                            if entry.borrowed_domain is not None:
                                raise ValueError("FREE_REMOTE_BUFFER cannot free a borrowed communication domain slice")
                            if entry.export_leases:
                                raise ValueError("external buffer exports must retire before free")
                            entry.released = True
                            entry.close()
                            buffers.pop(key)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COPY_TO_REMOTE:
                        owner_worker_id, buffer_id, generation, offset, size, data = _copy_command_header(command_bytes)
                        if owner_worker_id != worker_id:
                            raise ValueError("COPY_TO_REMOTE worker mismatch")
                        key = _buffer_key(buffer_id, generation)
                        entry = buffers.get(key)
                        if entry is None:
                            raise KeyError("COPY_TO_REMOTE names unknown buffer")
                        if entry.released:
                            raise ValueError("COPY_TO_REMOTE names released buffer")
                        if entry.borrowed_domain is not None and not entry.native_slice:
                            raise ValueError("COPY_TO_REMOTE requires copy_to_domain for a borrowed device slice")
                        if len(data) != size:
                            raise ValueError("COPY_TO_REMOTE payload size mismatch")
                        if offset + size > entry.nbytes:
                            raise ValueError("COPY_TO_REMOTE range exceeds buffer")
                        if isinstance(entry.data, Buffer) and entry.data.address_space == AddressSpace.DEVICE:
                            inner_worker.copy_to(entry.data, bytearray(data), dst_offset=offset, nbytes=size)
                        else:
                            ctypes.memmove(entry.addr + offset, data, size)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COPY_FROM_REMOTE:
                        owner_worker_id, buffer_id, generation, offset, size, data = _copy_command_header(command_bytes)
                        if data:
                            raise ValueError("COPY_FROM_REMOTE request must not carry data bytes")
                        if owner_worker_id != worker_id:
                            raise ValueError("COPY_FROM_REMOTE worker mismatch")
                        key = _buffer_key(buffer_id, generation)
                        entry = buffers.get(key)
                        if entry is None:
                            raise KeyError("COPY_FROM_REMOTE names unknown buffer")
                        if entry.released:
                            raise ValueError("COPY_FROM_REMOTE names released buffer")
                        if entry.borrowed_domain is not None and not entry.native_slice:
                            raise ValueError("COPY_FROM_REMOTE requires copy_from_domain for a borrowed device slice")
                        if offset + size > entry.nbytes:
                            raise ValueError("COPY_FROM_REMOTE range exceeds buffer")
                        if isinstance(entry.data, Buffer) and entry.data.address_space == AddressSpace.DEVICE:
                            host = bytearray(size)
                            inner_worker.copy_from(host, entry.data, src_offset=offset, nbytes=size)
                            result = bytes(host)
                        else:
                            result = ctypes.string_at(entry.addr + offset, size)
                        payload = encode_control_reply(
                            header.sequence, control.control_name, control.control_version, 0, "", result
                        )
                        conn.send_frame(
                            FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, header.sequence),
                            payload,
                        )
                    elif control.control_name == ControlName.EXPORT_BUFFER:
                        request = decode_export_buffer_request(command_bytes)
                        if request.owner_worker_id != worker_id:
                            raise ValueError("EXPORT_BUFFER worker mismatch")
                        key = _buffer_key(request.buffer_id, request.generation)
                        entry = buffers.get(key)
                        if entry is None:
                            raise KeyError("EXPORT_BUFFER names unknown buffer")
                        if entry.released:
                            raise ValueError("EXPORT_BUFFER names released buffer")
                        if entry.borrowed_domain is not None:
                            raise ValueError("EXPORT_BUFFER does not support borrowed communication domain slices")
                        if request.offset + request.nbytes > entry.nbytes:
                            raise ValueError("EXPORT_BUFFER range exceeds buffer")
                        if request.transport_profile not in ("", DIRECT_MPI_TRANSPORT_PROFILE):
                            raise ValueError("EXPORT_BUFFER transport_profile is not supported by Direct MPI")
                        export_id = next_export_id
                        next_export_id += 1
                        result = ExportBufferResult(
                            owner_worker_id=worker_id,
                            buffer_id=request.buffer_id,
                            generation=request.generation,
                            address_space=RemoteAddressSpace.REMOTE_WINDOW,
                            offset=request.offset,
                            nbytes=request.nbytes,
                            export_id=export_id,
                            remote_addr=entry.addr + request.offset,
                            rkey_or_token=export_id,
                            ub_ldst_va=0,
                            access_flags=request.access_flags,
                            transport_profile=DIRECT_MPI_TRANSPORT_PROFILE,
                            transport_descriptor=entry.shm_name.encode("utf-8"),
                        )
                        payload = encode_control_reply(
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            0,
                            "",
                            encode_export_buffer_result(result),
                        )
                        conn.send_frame(
                            FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, header.sequence),
                            payload,
                        )
                    elif control.control_name == ControlName.IMPORT_BUFFER:
                        request = decode_import_buffer_request(command_bytes)
                        if request.importer_worker_id != worker_id:
                            raise ValueError("IMPORT_BUFFER worker mismatch")
                        export_desc = request.export_desc
                        if export_desc.transport_profile != DIRECT_MPI_TRANSPORT_PROFILE:
                            raise ValueError("IMPORT_BUFFER transport_profile is not supported by Direct MPI")
                        shm_name = export_desc.transport_descriptor.decode("utf-8")
                        local = None
                        if export_desc.owner_worker_id == worker_id:
                            local = buffers.get(_buffer_key(export_desc.buffer_id, export_desc.generation))
                            if local is None or local.released or local.shm_name != shm_name:
                                raise ValueError("IMPORT_BUFFER does not match its local owner")
                        shm = SharedMemoryAttachment.from_name(shm_name)
                        if export_desc.offset + export_desc.nbytes > shm.size:
                            shm.close()
                            raise ValueError("IMPORT_BUFFER range exceeds shared memory")
                        import_id = next_import_id
                        next_import_id += 1
                        key = (export_desc.owner_worker_id, export_desc.buffer_id, export_desc.generation, import_id)
                        entry = _RemoteBufferEntry(
                            shm,
                            int(export_desc.nbytes),
                            int(export_desc.generation),
                            export_desc.address_space,
                            owner=inner_worker if forward_mapped_host else None,
                            offset=int(export_desc.offset),
                        )
                        window = _import_wire_buffer(request, shm)
                        if forward_mapped_host:
                            if local is not None:
                                # Match ordinary views of the allocation on its owning L3.
                                window.identity = local.wire_buffer().identity
                            window = _register_mpi_host_window(
                                inner_worker, window, shm, import_id, export_desc.owner_worker_id
                            )
                        entry.wire = window
                        buffers[key] = entry
                        result = ImportBufferResult(
                            importer_worker_id=worker_id,
                            owner_worker_id=export_desc.owner_worker_id,
                            buffer_id=export_desc.buffer_id,
                            generation=export_desc.generation,
                            import_id=import_id,
                            address_space=export_desc.address_space,
                            offset=export_desc.offset,
                            nbytes=export_desc.nbytes,
                            remote_addr=buffers[key].addr,
                            rkey_or_token=import_id,
                            ub_ldst_va=export_desc.ub_ldst_va,
                            access_flags=request.requested_access_flags,
                            transport_profile=DIRECT_MPI_TRANSPORT_PROFILE,
                            import_descriptor=b"",
                        )
                        payload = encode_control_reply(
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            0,
                            "",
                            encode_import_buffer_result(result),
                        )
                        conn.send_frame(
                            FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, header.sequence),
                            payload,
                        )
                    elif control.control_name == ControlName.RELEASE_IMPORT:
                        request = decode_release_import_request(command_bytes)
                        if request.importer_worker_id != worker_id:
                            raise ValueError("RELEASE_IMPORT worker mismatch")
                        key = (request.owner_worker_id, request.buffer_id, request.generation, request.import_id)
                        entry = buffers.get(key)
                        if entry is None:
                            raise KeyError("RELEASE_IMPORT names unknown import")
                        if entry.borrowed_domain is not None:
                            raise ValueError("RELEASE_IMPORT cannot release a borrowed communication domain slice")
                        entry.released = True
                        entry.close()
                        buffers.pop(key)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COMMITTED_DEVICE_MEMORY:
                        if inner_worker.level != 2 or command_bytes:
                            raise ValueError("committed_device_memory requires an L2 endpoint and no payload")
                        result = struct.pack("<Q", inner_worker.committed_device_memory())
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name in (ControlName.DEVICE_MEMORY_INFO, ControlName.FLUSH_DIAGNOSTICS):
                        if inner_worker.level != 2:
                            raise RuntimeError("chip diagnostics and memory queries require an L2 endpoint")
                        cw = inner_worker._chip_worker  # noqa: SLF001 -- the command loop owns this L2
                        assert cw is not None
                        if control.control_name == ControlName.DEVICE_MEMORY_INFO:
                            if command_bytes:
                                raise ValueError("device_memory_info does not take a payload")
                            info = inner_worker.device_memory_info()
                            result = struct.pack("<QQ", info.free_bytes, info.total_bytes)
                        else:
                            (timeout_ms,) = struct.unpack("<Q", command_bytes)
                            if not 0 < timeout_ms < 2**31:
                                raise ValueError("flush_diagnostics requires a positive int32 timeout budget")
                            cw.flush_diagnostics(timeout_ms)
                            result = b""
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.COMM_INIT:
                        command = decode_comm_init(command_bytes)
                        manifest_profile = str(manifest.get("comm_profile", GLOBAL_DOMAIN_PROFILE_SIM))
                        if command.cluster_id != str(manifest.get("cluster_id", "")):
                            raise ValueError("COMM_INIT cluster_id does not match the session manifest")
                        if command.profile != manifest_profile:
                            raise ValueError("COMM_INIT profile does not match the session manifest")
                        if command.node_rank != int(manifest.get("node_rank", 0)) or command.node_count != int(
                            manifest.get("node_count", 1)
                        ):
                            raise ValueError("COMM_INIT node identity does not match the session manifest")
                        global_ranks = tuple(int(rank) for rank in manifest.get("global_device_ranks", ()))
                        local_members = tuple(
                            member for member in command.members if member.node_worker_id == worker_id
                        )
                        if not local_members:
                            raise ValueError("COMM_INIT topology has no local members")
                        for member in local_members:
                            if member.local_worker_id < 0 or member.local_worker_id >= len(global_ranks):
                                raise ValueError("COMM_INIT local worker id exceeds the session device list")
                            if member.global_device_rank != global_ranks[member.local_worker_id]:
                                raise ValueError("COMM_INIT global device rank does not match the manifest")
                        prior = global_comm_inits.get(command.topology_hash)
                        if prior is not None and prior != command:
                            raise ValueError("COMM_INIT topology hash conflicts with an earlier command")
                        result = resolve_global_comm_capability(
                            platform=str(manifest["platform"]),
                            profile=manifest_profile,
                            local_device_count=len(global_ranks),
                        )
                        global_comm_inits[command.topology_hash] = command
                        _control_result_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            encode_comm_init_result(result),
                        )
                    elif control.control_name == ControlName.CHIP_CCU:
                        if control.control_version != 1 or header.flags:
                            raise ValueError("CCU requires a single-target v1 control")
                        if not manifest.get("local_mpi_chip") or inner_worker.level != 2:
                            raise ValueError("CCU requires a co-located MPI L2")
                        result = inner_worker._mpi_ccu_control(  # noqa: SLF001
                            control.command_bytes,
                            partial(_resolve_chip_handle, inner_handles),
                            task_admission_closed,
                            before_stop=close_admission,
                        )
                        if _CCU_DOMAIN_REQUEST.unpack_from(control.command_bytes)[2] == _CCU_RECLAIM:
                            reclaim_retained()
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name in (
                        ControlName.INIT_CHIP_COMM,
                        ControlName.ALLOC_CHIP_DOMAIN,
                        ControlName.RELEASE_CHIP_DOMAIN,
                    ):
                        if not manifest.get("local_mpi_chip"):
                            raise ValueError("native communication requires a co-located MPI L2")
                        result = inner_worker._mpi_native_domain_control(  # noqa: SLF001
                            control.control_name,
                            command_bytes,
                            register_domain_buffers,
                            revoke_domain_buffers,
                            stage.fd.imports,
                        )
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.ALLOC_DOMAIN:
                        command = decode_domain_command(command_bytes)
                        session_profile = command.profile
                        if command.profile == GLOBAL_DOMAIN_PROFILE_A2A3_IPC:
                            if not manifest.get("local_mpi_chip") or command.domain_id & NESTED_GLOBAL_DOMAIN_ID:
                                raise ValueError("VMM IPC requires an L2 on the creating L3 host")
                            session_profile = GLOBAL_DOMAIN_PROFILE_A3_FABRIC
                        if not any(
                            init.profile == session_profile and init.members == command.members
                            for init in global_comm_inits.values()
                        ):
                            raise RuntimeError("ALLOC_DOMAIN requires a matching COMM_INIT topology")
                        if command.phase is GlobalDomainPhase.PREPARE_EXPORT:
                            if command.descriptors:
                                raise ValueError("PREPARE_EXPORT must not carry descriptors")
                            try:
                                descriptors = inner_worker._prepare_global_domain_node(command, worker_id)  # noqa: SLF001
                            except _FabricExportUnsupported:
                                if inner_worker.level != 2 or command.domain_id & NESTED_GLOBAL_DOMAIN_ID:
                                    raise
                                result = FABRIC_EXPORT_UNSUPPORTED_REPLY
                            else:
                                result = encode_descriptor_table(descriptors)
                            _control_result_reply(
                                conn,
                                manifest,
                                header.sequence,
                                control.control_name,
                                control.control_version,
                                result,
                            )
                        elif command.phase is GlobalDomainPhase.ENABLE_IPC_PEERS:
                            inner_worker._enable_global_ipc_peers(command)  # noqa: SLF001
                            _control_result_reply(
                                conn, manifest, header.sequence, control.control_name, control.control_version, b""
                            )
                        elif command.phase is GlobalDomainPhase.IMPORT:
                            inner_worker._import_global_domain_node(command, worker_id)  # noqa: SLF001
                            result = b""
                            if manifest.get("nested_mpi_chip") and command.domain_id & NESTED_GLOBAL_DOMAIN_ID:
                                context = inner_worker._global_node_domains[command.domain_id].contexts[0]  # noqa: SLF001
                                result = NESTED_GLOBAL_DOMAIN_CONTEXT.pack(
                                    context.device_ctx, context.local_window_base, context.actual_window_size
                                )
                            _control_result_reply(
                                conn,
                                manifest,
                                header.sequence,
                                control.control_name,
                                control.control_version,
                                result,
                            )
                        elif command.phase is GlobalDomainPhase.COMMIT:
                            backings = inner_worker._commit_global_domain_node(command)  # noqa: SLF001
                            try:
                                _control_result_reply(
                                    conn,
                                    manifest,
                                    header.sequence,
                                    control.control_name,
                                    control.control_version,
                                    register_domain_buffers(command.domain_id, command.generation, backings),
                                )
                            except BaseException:
                                revoke_domain_buffers(command.domain_id, command.generation)
                                raise
                        elif command.phase is GlobalDomainPhase.ABORT:
                            revoke_domain_buffers(command.domain_id, command.generation)
                            inner_worker._release_global_domain_node(  # noqa: SLF001
                                GlobalDomainReleaseCommand(command.domain_id, command.generation),
                                unmap_only=True,
                            )
                            _control_reply(
                                conn,
                                manifest,
                                header.sequence,
                                control.control_name,
                                control.control_version,
                                0,
                                "",
                            )
                        else:
                            raise ValueError("ALLOC_DOMAIN phase is not supported")
                    elif control.control_name in (ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN):
                        command = decode_release_command(command_bytes)
                        revoke_domain_buffers(command.domain_id, command.generation)
                        inner_worker._release_global_domain_node(  # noqa: SLF001
                            command, unmap_only=control.control_name == ControlName.UNMAP_DOMAIN
                        )
                        _control_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            0,
                            "",
                        )
                    elif control.control_name == ControlName.COPY_TO_DOMAIN:
                        command = decode_copy_command(command_bytes, include_data=True)
                        inner_worker._copy_global_domain_node(command, copy_to_device=True)  # noqa: SLF001
                        _control_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            0,
                            "",
                        )
                    elif control.control_name == ControlName.COPY_FROM_DOMAIN:
                        command = decode_copy_command(command_bytes, include_data=False)
                        result = inner_worker._copy_global_domain_node(command, copy_to_device=False)  # noqa: SLF001
                        _control_result_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            encode_copy_result(result),
                        )
                    else:
                        _control_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            1,
                            f"unsupported remote control {control.control_name.name}",
                        )
                except BaseException as exc:  # noqa: BLE001
                    if fd_reply_started:
                        # The success reply may already be visible. Never report
                        # a rejection for a completed FD operation. Drain this session.
                        raise
                    try:
                        control = decode_control(frame.payload)
                        control_name = control.control_name
                        control_version = control.control_version
                    except BaseException:  # noqa: BLE001
                        control_name = ControlName.PREPARE_CALLABLE
                        control_version = 1
                    error_code = _REMOTE_DEVICE_LEASE_RETRY if isinstance(exc, _DeviceLeaseReplyPending) else 1
                    error_code = stage.open_error(control_name, prior_token, error_code)
                    _control_reply(
                        conn,
                        manifest,
                        header.sequence,
                        control_name,
                        control_version,
                        error_code,
                        _format_remote_error(f"{label} control sequence={header.sequence}", exc),
                    )
                continue
            if header.frame_type not in (FrameType.TASK, FrameType.TASK_ACTIVATE):
                if poll_staging:
                    raise _L2EndpointFailure("unsupported MPI L2 command")
                payload = encode_completion(
                    header.sequence, 1, f"unsupported remote frame type {int(header.frame_type)}"
                )
                conn.send_frame(FrameHeader(FrameType.COMPLETION, session_id, worker_id, header.sequence), payload)
                continue

            task_token = None
            stage_failure = None
            if header.frame_type == FrameType.TASK_ACTIVATE:
                check_staging(frame)
                require_staging_drain()
                task_token = struct.unpack("<Q", frame.payload)[0]
                queue = drained_tokens if task_admission_closed else staged
                if not task_token or next(iter(queue), None) != task_token:
                    raise _L2EndpointFailure("MPI activation is out of preparation order")
                if task_admission_closed:
                    stage_failure = drained_tokens.pop(task_token)
                else:
                    pending = staged[task_token]
                    if isinstance(pending, _PreparedTask) and pending.phase == _StagePhase.QUEUED:
                        raise _L2EndpointFailure("MPI activation before head promotion")
            elif staged:
                raise _L2EndpointFailure("MPI task bypassed its staged predecessor")
            terminate_endpoint = False
            launch_reported = False
            prepared = None
            parent_task = None
            try:
                if task_admission_closed:
                    if stage_failure is not None:
                        raise stage_failure
                    raise RuntimeError("remote L2 task admission is closed after a task failure")
                if task_token is not None:
                    prepared = take_staged(task_token)
                    trace_task("activated", task_token, queued=len(staged))
                else:
                    prepared = prepare(decode_task_payload(bytes(frame.payload)))
                if isinstance(prepared, Exception):
                    raise prepared
                task = prepared.wire
                orch_fn, task_args, inline_backings = prepared.target, prepared.args, prepared.backings
                task_returned = False
                try:
                    trace_task("execute_command", header.sequence)
                    with (
                        cancellation.task(
                            header.sequence, inner_worker, prepared.nested.parent if prepared.nested else None
                        )
                        if cancellation is not None
                        else contextlib.nullcontext()
                    ) as parent_task:
                        terminate_endpoint = inner_worker.level == 2
                        if nested:
                            assert parent_task is not None
                            run_nested(prepared, parent_task, header.sequence)
                        elif run_task is not None and isinstance(orch_fn, CallableHandle):
                            ccu_front = bool(prepared.bindings)
                            if ccu_front and prepared.staged_run is None:
                                submit_deferred(prepared)
                            run_task(
                                inner_worker,
                                orch_fn,
                                task_args,
                                task.config,
                                header.sequence,
                                **({"ccu": prepared.ccu} if prepared.ccu is not None else {}),
                                **({"stage_command": progress_staging} if poll_staging else {}),
                                **({"report_progress": report_progress} if staging_grant > 1 else {}),
                                **({"staged_run": prepared.staged_run} if prepared.staged_run is not None else {}),
                                **(
                                    {"activate": partial(activate_staged, prepared)}
                                    if prepared.staged_run is not None and prepared.phase != _StagePhase.ACTIVATED
                                    else {}
                                ),
                            )
                            if prepared.ccu is not None:
                                prepared.ccu.finish()
                            ccu_front = None
                        else:
                            refs = () if terminate_endpoint else task.args.callable_refs
                            installed = (
                                {digest: values[-1] for (_, _, digest), values in inner_handles.items() if values}
                                if refs
                                else {}
                            )
                            with borrow_arguments(inner_worker, task_args, refs, installed):
                                inner_worker._run_dispatched(orch_fn, task_args, task.config)  # noqa: SLF001
                    task_returned = True
                    trace_task("execute_returned", header.sequence)
                    host_writeback = b"".join(
                        ctypes.string_at(backing.base, backing.nbytes) for backing in prepared.writebacks
                    )
                except _L2EndpointFailure:
                    # Keep the ordered command outstanding. Only endpoint teardown
                    # can settle uncertain execution and its source references.
                    terminate_endpoint = True
                    raise
                except BaseException as exc:
                    ccu_front = None
                    # run_l2_task promotes unconfirmed retirement to _L2EndpointFailure.
                    # A rolled-back preparation or retired pre-launch cancellation
                    # leaves the endpoint available for subsequent commands.
                    cleanup_failure = None
                    if (
                        terminate_endpoint
                        and not task_returned
                        and isinstance(exc, (RunPreparationRefused, _ChipRunCancelledBeforeLaunch))
                        and (prepared.ccu is None or not prepared.ccu.started)
                    ):
                        try:
                            if prepared.ccu is not None:
                                prepared.ccu.discard()
                                prepared.ccu = None
                            if error := _close_inline_backings(inline_backings, release_inline_buffer):
                                raise error
                        except Exception as cleanup:
                            cleanup_failure = _PreparationCleanupError(
                                f"{type(exc).__name__}: {exc}; cleanup: {cleanup}"
                            )
                        else:
                            terminate_endpoint = False
                            raise
                    if terminate_endpoint:
                        # Retire successors before either close or domain cleanup:
                        # an unactivated native run holds a fence indefinitely.
                        if isinstance(exc, _CcuLaneFenced):
                            prepared.staged_run = exc.front
                        if prepared.bindings or isinstance(exc, _CcuLaneFenced):
                            retained[None] = prepared
                        close_admission(ccu_stop=bool(prepared.bindings))
                        if (
                            retained
                            or inner_worker._global_node_domains  # noqa: SLF001
                            or inner_worker._mpi_native_contexts  # noqa: SLF001
                            or inner_worker._buffer_exports  # noqa: SLF001
                            or regions.holds_resources
                            or any(entry.export_leases for entry in buffers.values())
                        ):
                            # Keep the release path open until the caller drops its mappings.
                            # A failed runtime may still reference the staged tensors.
                            stage.retained = bool(stage.views)
                            terminate_endpoint = False
                            if cleanup_failure is not None:
                                raise cleanup_failure from exc
                        else:
                            if before_fatal_close is not None:
                                before_fatal_close(exc)
                            inner_worker._close_framework()  # noqa: SLF001
                    elif inline_backings or stage.views:
                        release = partial(_close_inline_backings, inline_backings, release_inline_buffer)
                        if not inner_worker._defer_abandoned_input_release(task_args, release):
                            close_parent_args(header.sequence, release)
                        elif stage.views:
                            # Worker.close owns registered buffers until the abandoned tree has exited.
                            stage.retained = True
                            task_admission_closed = True
                    raise
                if inline_backings:
                    release = partial(_close_inline_backings, inline_backings, retire_inline_buffer)
                    cleanup_error = close_parent_args(header.sequence, release) if nested else release()
                    if cleanup_error is not None:
                        raise cleanup_error
                stage.complete = stage.used
                sets = min(staging_grant, chip._admissible_run_resource_sets) if chip is not None else staging_grant  # noqa: SLF001
                if sets:
                    trace_task("capacity", header.sequence, grant=staging_grant, sets=sets)
                payload = encode_completion(header.sequence, 0, "", host_writeback, admissible_sets=sets)
            except BaseException as exc:  # noqa: BLE001
                # A failure after entering the L2 runtime belongs to the MPI
                # rank failure drain. A rejected descriptor leaves the L2 live.
                if terminate_endpoint:
                    raise
                payload = encode_task_failure(frame, task_token, prepared, exc, parent_task)
            conn.send_frame(FrameHeader(FrameType.COMPLETION, session_id, worker_id, header.sequence), payload)
            if deferred_cancel is not None:
                stage_command(deferred_cancel)
                deferred_cancel = None
    finally:
        try:
            drain_staged()
        finally:
            if graph_executor is not None:
                graph_executor.shutdown()
        regions.sweep(manifest, cleanup_errors)
        stage.fd.close_link(cleanup_errors)
        # Imported buffers remain registered on the inner Worker through its native drain.
        if stage.views and not terminate_endpoint:
            try:
                stage.close()
            except Exception as exc:
                if cleanup_errors is None:
                    raise
                cleanup_errors.append(exc)
        for entry in list(buffers.values()):
            if (
                entry.released
                and entry.owner is inner_worker
                and isinstance(entry.data, Buffer)
                and entry.data.address_space == AddressSpace.DEVICE
            ):
                # A native release may have completed before its failure was reported. The
                # closing L2 allocator sweeps its own remaining allocations without replaying a VA.
                continue
            try:
                entry.close()
            except BaseException as exc:
                if cleanup_errors is None:
                    raise
                cleanup_errors.append(exc)
        buffers.clear()
        if deferred_release_error is not None:
            raise deferred_release_error
