# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Callable registration, task dispatch and resource control on MPI worker ranks."""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import struct
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from . import buffer_export
from .buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    Buffer,
    TensorTransfer,
    buffer_reference,
    create_host_shared_buffer,
    intern_worker_path,
    mint_owner_instance_id,
    remote_backing_identity,
)
from .callable_identity import (
    CallableHandle,
    build_chip_callable_descriptor,
    build_python_import_descriptor,
    build_python_serialized_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
    parse_python_callable_payload,
    parse_python_import_target,
    validate_hashid,
)
from .comm_domain import HostBufferMapping
from .global_comm_domain import (
    GLOBAL_DOMAIN_PROFILE_SIM,
    GlobalDomainCommand,
    GlobalDomainPhase,
    GlobalDomainReleaseCommand,
    decode_comm_init,
    decode_comm_init_result,
    decode_copy_command,
    decode_domain_command,
    decode_release_command,
    encode_comm_init_result,
    encode_copy_result,
    encode_descriptor_table,
    encode_domain_buffer_refs,
    resolve_global_comm_capability,
)
from .host_ddr_l3 import ChildHostMappings
from .host_ddr_l3 import _decode as decode_host_mapping_control
from .mpi_chip_progress import ChipDispatch, MpiChipProgress
from .remote_l3_protocol import (
    HELLO_FEATURE_FIXED_WINDOWS,
    HELLO_FEATURE_REMOTE_CHIP,
    POSIX_SHM_TRANSPORT_PROFILE,
    PROTOCOL_VERSION,
    CallableKind,
    ChipCallableBlobLocation,
    ControlName,
    ExportBufferResult,
    FrameHeader,
    FrameType,
    HelloPayload,
    ImportBufferResult,
    ReadyState,
    RemoteAddressSpace,
    RemoteRegistryTarget,
    RemoteTaskArgsWire,
    RemoteTensorDesc,
    decode_control,
    decode_digest_callable_command,
    decode_export_buffer_request,
    decode_import_buffer_request,
    decode_register_callable_command,
    decode_release_import_request,
    decode_remote_chip_callable_payload,
    decode_task_payload,
    encode_chip_domain_outcome,
    encode_completion,
    encode_control_reply,
    encode_export_buffer_result,
    encode_hello,
    encode_import_buffer_result,
    encode_register_callable_command,
)
from .task_interface import ChipCallable, TaskArgs, get_element_size
from .worker import _CCU_DOMAIN_REQUEST, Worker, _level_capture_prefix, _NoBufferConsumerError

if TYPE_CHECKING:
    from .mpi_direct_runtime import _ExecutorFrameChannel

sys.modules.setdefault("simpler.remote_l3_session", sys.modules[__name__])


_INNER_HANDLE_LOCK = threading.Lock()
_INNER_HANDLES: dict[bytes, CallableHandle] = {}


def get_inner_handle(hashid: str) -> CallableHandle:
    normalized = hashid if hashid.startswith("sha256:") else f"sha256:{hashid}"
    validate_hashid(normalized)
    digest = hashid_to_digest(normalized)
    with _INNER_HANDLE_LOCK:
        handle = _INNER_HANDLES.get(digest)
    if handle is None:
        raise KeyError(f"remote inner callable {normalized} is not installed")
    return handle


def _publish_inner_handle(digest: bytes, handle: CallableHandle) -> None:
    with _INNER_HANDLE_LOCK:
        _INNER_HANDLES[digest] = handle


def _unpublish_inner_handle(digest: bytes) -> None:
    with _INNER_HANDLE_LOCK:
        _INNER_HANDLES.pop(digest, None)


@dataclass
class _RemoteBufferEntry:
    data: Any
    nbytes: int
    generation: int
    address_space: RemoteAddressSpace
    owner: Worker | None = None
    offset: int = 0
    released: bool = False
    vmm_leases: dict[int, buffer_export.BufferExport] = field(default_factory=dict)
    fixed_window: bool = False
    # An imported backing's owner lives in another process, so no ``Buffer`` of this session
    # describes it; ``_import_wire_buffer`` builds one at IMPORT_BUFFER and it is stored here.
    wire: Buffer | None = None
    borrowed_domain: tuple[int, int] | None = None

    def wire_buffer(self) -> Buffer:
        """The owner-side ``Buffer`` every task arg over this backing views.

        One per entry, so two args naming different sub-ranges of one backing carry one canonical
        identity and dependency inference sees the edge between them. The descriptor spans the whole
        entry (``nbytes`` from ``addr``); a sub-range is a ``byte_offset`` on the view, never a
        second identity.
        """
        if isinstance(self.data, Buffer):
            return self.data
        if self.wire is None:
            raise ValueError("remote buffer entry has no wire descriptor a task arg can name")
        return self.wire

    @property
    def addr(self) -> int:
        if isinstance(self.data, Buffer):
            return int(self.data.base)
        if isinstance(self.data, shared_memory.SharedMemory):
            buf = self.data.buf
            assert buf is not None
            return ctypes.addressof(ctypes.c_char.from_buffer(buf))
        if hasattr(self.data, "data_ptr"):
            return int(self.data.data_ptr)
        return ctypes.addressof(self.data)

    @property
    def shm_name(self) -> str:
        if isinstance(self.data, Buffer):
            if self.data.shm is None:
                raise ValueError("remote buffer is not backed by SharedMemory")
            return self.data.shm.name
        if not isinstance(self.data, shared_memory.SharedMemory):
            raise ValueError("remote buffer is not backed by SharedMemory")
        return self.data.name

    def close(self, *, unlink: bool = False) -> None:
        if self.borrowed_domain is not None or self.fixed_window:
            self.released = True
            return
        if isinstance(self.data, Buffer):
            # A Buffer always unlinks its own backing on close, so ``unlink`` does not apply here.
            # Releasing through the owning Worker is what additionally drops its registry entry; a
            # session-scoped Buffer has no such entry and closes directly.
            owner = self.owner
            if owner is None:
                self.data.close()
            elif self.data.address_space == AddressSpace.DEVICE:
                owner.free(self.data)
            else:
                # release_buffer() can raise (the Buffer is still referenced by an in-flight run):
                # self.owner must stay set until it actually succeeds, or a retried close() would
                # see owner=None and fall through to self.data.close() -- bypassing the in-flight
                # guard entirely and leaving the owner's registry entry behind.
                owner.release_buffer(self.data)
            self.owner = None
            return
        if not isinstance(self.data, shared_memory.SharedMemory):
            self.owner = None
            return
        self.data.close()
        if unlink:
            try:
                self.data.unlink()
            except FileNotFoundError:
                pass


def _load_import_target(target: str) -> Callable[..., Any]:
    module_name, qualname = parse_python_import_target(target)
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"remote callable {target!r} is not callable")
    return obj


def _format_remote_error(prefix: str, exc: BaseException) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return f"{prefix}: {text}"[:4096]


def _validate_python_import_command(command_payload: bytes) -> tuple[bytes, str, Callable[..., Any]]:
    command = decode_register_callable_command(command_payload)
    if command.callable_kind != CallableKind.PYTHON_IMPORT:
        raise ValueError("PYTHON_IMPORT is the required remote callable kind")
    if command.payload_version != 1:
        raise ValueError("PYTHON_IMPORT payload_version must be 1")
    target = command.payload.decode("utf-8")
    module, qualname = parse_python_import_target(target)
    rebuilt = hashid_to_digest(compute_callable_hashid(build_python_import_descriptor(module, qualname)))
    if rebuilt != command.digest:
        raise ValueError("PYTHON_IMPORT callable hashid does not match canonical descriptor")
    return command.digest, target, _load_import_target(target)


def _chip_callable_bytes(callable_obj: ChipCallable) -> bytes:
    return ctypes.string_at(int(callable_obj.buffer_ptr()), int(callable_obj.buffer_size()))


def _prepare_inner_chip_callable(command_payload: bytes, manifest: dict[str, Any]) -> tuple[bytes, ChipCallable]:
    command = decode_register_callable_command(command_payload)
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
    return command.digest, callable_obj


def _prepare_register_callable(
    command_payload: bytes, manifest: dict[str, Any]
) -> tuple[bytes, CallableKind, RemoteRegistryTarget, Any]:
    command = decode_register_callable_command(command_payload)
    if command.target_registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
        if command.callable_kind == CallableKind.PYTHON_IMPORT:
            digest, _target, fn = _validate_python_import_command(command_payload)
        elif command.callable_kind == CallableKind.PYTHON_SERIALIZED and command.payload_version == 1:
            import cloudpickle  # noqa: PLC0415

            digest = hashid_to_digest(compute_callable_hashid(build_python_serialized_descriptor(command.payload)))
            if digest != command.digest:
                raise ValueError("PYTHON_SERIALIZED callable hashid does not match canonical descriptor")
            _, _, blob = parse_python_callable_payload(command.payload)
            fn = cloudpickle.loads(blob)
            if not callable(fn):
                raise TypeError("deserialized task is not callable")
        else:
            raise ValueError("Python dispatcher requires a serialized or importable callable")
        return digest, command.callable_kind, command.target_registry, fn
    if command.target_registry == RemoteRegistryTarget.INNER_L3_WORKER:
        if int(manifest.get("remote_worker_level", 3)) != 3:
            raise ValueError("INNER_L3_WORKER requires an L3 session")
        if command.callable_kind == CallableKind.PYTHON_IMPORT:
            digest, target, _target_callable = _validate_python_import_command(command_payload)
            return digest, command.callable_kind, command.target_registry, target
        if command.callable_kind == CallableKind.CHIP_CALLABLE:
            digest, callable_obj = _prepare_inner_chip_callable(command_payload, manifest)
            return digest, command.callable_kind, command.target_registry, callable_obj
    if command.target_registry == RemoteRegistryTarget.REMOTE_CHIP_WORKER:
        if int(manifest.get("remote_worker_level", 3)) != 2:
            raise ValueError("REMOTE_CHIP_WORKER requires an L2 session")
        digest, callable_obj = _prepare_inner_chip_callable(command_payload, manifest)
        return digest, command.callable_kind, command.target_registry, callable_obj
    raise ValueError("unsupported remote callable target/kind combination")


def _decode_digest_command(command_payload: bytes) -> tuple[bytes, CallableKind, RemoteRegistryTarget]:
    command = decode_digest_callable_command(command_payload)
    return command.digest, command.callable_kind, command.target_registry


def _manifest_digest(entry: dict[str, Any], *, context: str = "inner_l3_worker") -> bytes:
    raw = entry.get("hashid")
    if not isinstance(raw, str):
        raise ValueError(f"{context} manifest entry requires string hashid")
    normalized = raw if raw.startswith("sha256:") else f"sha256:{raw}"
    validate_hashid(normalized)
    return hashid_to_digest(normalized)


def _manifest_kind(entry: dict[str, Any], *, context: str = "inner_l3_worker") -> CallableKind:
    raw = entry.get("kind")
    if not isinstance(raw, str):
        raise ValueError(f"{context} manifest entry requires string kind")
    try:
        return CallableKind[raw]
    except KeyError as exc:
        raise ValueError(f"{context} manifest entry has unsupported kind {raw!r}") from exc


def _manifest_dispatcher_register_command(entry: dict[str, Any]) -> bytes:
    target_registry = entry.get("target_registry", "REMOTE_TASK_DISPATCHER")
    if target_registry != "REMOTE_TASK_DISPATCHER":
        raise ValueError("remote_task_dispatcher manifest entry target_registry must be REMOTE_TASK_DISPATCHER")
    kind = _manifest_kind(entry, context="remote_task_dispatcher")
    if kind != CallableKind.PYTHON_IMPORT:
        raise ValueError("remote_task_dispatcher manifest entry kind must be PYTHON_IMPORT")
    digest = _manifest_digest(entry, context="remote_task_dispatcher")
    payload_version = int(entry.get("payload_version", 1))
    target = entry.get("target")
    if not isinstance(target, str):
        raise ValueError("remote_task_dispatcher PYTHON_IMPORT manifest entry requires string target")
    return encode_register_callable_command(
        RemoteRegistryTarget.REMOTE_TASK_DISPATCHER,
        kind,
        digest,
        payload_version,
        target.encode("utf-8"),
    )


def _manifest_inner_register_command(entry: dict[str, Any]) -> bytes:
    target_registry = entry.get("target_registry", "INNER_L3_WORKER")
    if target_registry != "INNER_L3_WORKER":
        raise ValueError("inner_l3_worker manifest entry target_registry must be INNER_L3_WORKER")
    kind = _manifest_kind(entry)
    digest = _manifest_digest(entry)
    payload_version = int(entry.get("payload_version", 1))
    if kind == CallableKind.PYTHON_IMPORT:
        target = entry.get("target")
        if not isinstance(target, str):
            raise ValueError("inner_l3_worker PYTHON_IMPORT manifest entry requires string target")
        payload = target.encode("utf-8")
    elif kind == CallableKind.CHIP_CALLABLE:
        payload_hex = entry.get("payload_hex")
        if not isinstance(payload_hex, str):
            raise ValueError("inner_l3_worker CHIP_CALLABLE manifest entry requires payload_hex")
        try:
            payload = bytes.fromhex(payload_hex)
        except ValueError as exc:
            raise ValueError("inner_l3_worker CHIP_CALLABLE manifest payload_hex is not valid hex") from exc
    else:
        payload = b""
    return encode_register_callable_command(
        RemoteRegistryTarget.INNER_L3_WORKER,
        kind,
        digest,
        payload_version,
        payload,
    )


@dataclass
class _DispatcherEntry:
    target: Callable[..., Any]
    prepared: int = 0
    committed: int = 0


class _DispatcherRegistry:
    """Count pending and live registrations independently for each callable identity."""

    def __init__(self, initial: dict[bytes, Callable[..., Any]] | None):
        self.entries = {digest: _DispatcherEntry(fn, committed=1) for digest, fn in (initial or {}).items()}

    def prepare(self, digest: bytes, fn: Callable[..., Any]) -> None:
        self.entries.setdefault(digest, _DispatcherEntry(fn)).prepared += 1

    def commit(self, digest: bytes) -> None:
        entry = self.entries.get(digest)
        if entry is None or not entry.prepared:
            raise KeyError("COMMIT_REGISTER_CALLABLE digest was not prepared")
        entry.prepared -= 1
        entry.committed += 1

    def abort(self, digest: bytes) -> None:
        entry = self.entries.get(digest)
        if entry and entry.prepared:
            entry.prepared -= 1
            if not entry.prepared and not entry.committed:
                del self.entries[digest]

    def unregister(self, digest: bytes) -> None:
        entry = self.entries.get(digest)
        if entry and entry.committed:
            entry.committed -= 1
            if not entry.prepared and not entry.committed:
                del self.entries[digest]

    def get(self, digest: bytes) -> Callable[..., Any] | None:
        entry = self.entries.get(digest)
        return entry.target if entry and entry.committed else None


def _install_manifest_dispatcher_registry(manifest: dict[str, Any]) -> dict[bytes, Callable[..., Any]]:
    entries = manifest.get("remote_task_dispatcher", [])
    if entries is None:
        return {}
    if not isinstance(entries, list):
        raise ValueError("remote_task_dispatcher manifest registry must be a list")

    installed: dict[bytes, Callable[..., Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("remote_task_dispatcher manifest entries must be objects")
        command_payload = _manifest_dispatcher_register_command(entry)
        digest, kind, registry, target = _prepare_register_callable(command_payload, manifest)
        if registry != RemoteRegistryTarget.REMOTE_TASK_DISPATCHER or kind not in (
            CallableKind.PYTHON_IMPORT,
            CallableKind.PYTHON_SERIALIZED,
        ):
            raise ValueError("remote_task_dispatcher manifest entry decoded to the wrong registry")
        if digest in installed:
            raise ValueError(f"remote_task_dispatcher manifest contains duplicate hashid {digest.hex()}")
        installed[digest] = target
    return installed


def _install_manifest_inner_registry(
    manifest: dict[str, Any],
    inner_worker: Worker,
) -> dict[tuple[CallableKind, bytes], CallableHandle]:
    if inner_worker.level == 2:
        return {}
    entries = manifest.get("inner_l3_worker", [])
    if entries is None:
        return {}
    if not isinstance(entries, list):
        raise ValueError("inner_l3_worker manifest registry must be a list")

    installed: dict[tuple[CallableKind, bytes], CallableHandle] = {}
    seen_digests: set[bytes] = set()
    try:
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("inner_l3_worker manifest entries must be objects")
            command_payload = _manifest_inner_register_command(entry)
            digest, kind, registry, target = _prepare_register_callable(command_payload, manifest)
            if registry != RemoteRegistryTarget.INNER_L3_WORKER:
                raise ValueError("inner_l3_worker manifest entry decoded to the wrong registry")
            if digest in seen_digests:
                raise ValueError(f"inner_l3_worker manifest contains duplicate hashid {digest.hex()}")
            seen_digests.add(digest)

            if kind == CallableKind.PYTHON_IMPORT:
                handle = inner_worker._register_child_python_import(target, digest=digest)  # noqa: SLF001
            elif kind == CallableKind.CHIP_CALLABLE:
                handle = inner_worker._register_child_chip(  # noqa: SLF001
                    target,
                    digest=digest,
                    publish_handle=True,
                )
                if handle is None:
                    raise RuntimeError("inner_l3_worker CHIP_CALLABLE manifest install did not publish a handle")
            else:
                raise ValueError("inner_l3_worker manifest callable kind is not supported in protocol v1")

            key = (kind, digest)
            installed[key] = handle
            _publish_inner_handle(digest, handle)
    except BaseException:
        for _key, handle in reversed(list(installed.items())):
            try:
                inner_worker.unregister(handle)
            except BaseException:  # noqa: BLE001
                pass
            _unpublish_inner_handle(handle.digest)
        raise
    return installed


def _control_reply(
    conn: _ExecutorFrameChannel,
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
    conn: _ExecutorFrameChannel,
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


def _import_wire_buffer(export_desc: Any, shm_name: str, base: int, backing_size: int, access: int) -> Buffer:
    """The wire ``Buffer`` naming an imported backing, whose owner is another worker's process.

    The backing is named by ``remote_backing_identity`` — the one rule the submitting L4's
    ``REMOTE_SIDECAR`` placeholder also uses — so one remote backing carries one identity on both
    sides of the hop. It is minted here, at IMPORT_BUFFER, because a local address for an imported
    shm exists from then on and every later task over it must name the same backing.
    """
    return Buffer(
        identity=remote_backing_identity(export_desc.owner_worker_id, export_desc.buffer_id, export_desc.generation),
        owner_worker_path_id=intern_worker_path(f"remote/{int(export_desc.owner_worker_id)}"),
        address_space=AddressSpace.HOST,
        access={1: AccessMode.READ, 2: AccessMode.WRITE, 3: AccessMode.READWRITE}[access],
        backend_kind=BackendKind.POSIX_SHM,
        nbytes=backing_size,
        body=shm_name.encode("utf-8"),
        shm=None,
        base=int(base),
    )


def _resolve_task_scalars(
    args: RemoteTaskArgsWire, resolve_context: Callable[[int, int, int, int], int] | None
) -> list[int]:
    resolved_scalars = list(args.scalars)
    for index, owner, domain, generation, rank in args.domain_contexts:
        if resolve_context is None:
            raise ValueError("remote TASK domain context requires a chip executor")
        resolved_scalars[index] = resolve_context(owner, domain, generation, rank)
    return resolved_scalars


def _materialize_task_args(
    args: RemoteTaskArgsWire,
    buffers: dict[tuple[int, ...], _RemoteBufferEntry],
    worker_id: int,
    *,
    mint_inline_buffer: Callable[[int], Buffer],
    parent_shares_host: bool = False,
    resolve_context: Callable[[int, int, int, int], int] | None = None,
) -> tuple[TaskArgs, list[Buffer]]:
    """The wire ``TaskArgs`` a remote TASK's orchestration function receives.

    The wire carries each argument as the submitter's own ``REMOTE_SIDECAR`` ``Tensor``: its view
    (shapes, strides, dtype) is taken verbatim, and the sidecar names the local backing that view is
    rebuilt over. Every element is therefore a ``Tensor`` over a backing this runner holds, so an
    orchestration function forwards its own args to a chip child exactly as one at any other level
    does. The returned ``Buffer`` list is the session-scoped backings minted for this task's
    HOST_INLINE payloads; they live no longer than the run and the caller closes them once it
    returns.
    """
    if len(args.remote_desc) != len(args.tensors):
        raise ValueError("remote TASK descriptor count does not match tensor count")
    task_args = TaskArgs()
    inline_backings: list[Buffer] = []

    resolved_scalars = _resolve_task_scalars(args, resolve_context)

    try:
        for index, (tensor, sidecar) in enumerate(zip(args.tensors, args.remote_desc, strict=True)):
            transfer = args.transfers[index] if args.transfers else None
            if tensor.buffer.backend_kind in (BackendKind.POSIX_SHM, BackendKind.NAMED_SHM_SLICE):
                if sidecar.present or not parent_shares_host:
                    raise ValueError("a named HOST buffer requires a colocated MPI chip and no remote sidecar")
                task_args.add_tensor(tensor, transfer=transfer)
                continue
            if not sidecar.present:
                raise ValueError("remote TASK tensor payload requires a RemoteTensorRef sidecar")
            desc = sidecar.desc
            if desc is None:
                raise ValueError("remote TASK descriptor is marked present but missing")
            view_extent = _tensor_extent_bytes(tensor)
            if view_extent > desc.nbytes:
                raise ValueError("remote TASK descriptor nbytes is smaller than the tensor view extent")
            if tensor.byte_offset + desc.nbytes > tensor.buffer.nbytes:
                raise ValueError("remote TASK descriptor view range exceeds the wire backing")
            if desc.address_space == RemoteAddressSpace.HOST_INLINE:
                backing, byte_offset = _materialize_inline_payload(args, desc, mint_inline_buffer)
                inline_backings.append(backing)
                relative_offset = byte_offset
            else:
                backing, range_start = _resolve_session_backing(desc, buffers, worker_id, placeholder=tensor.buffer)
                byte_offset = int(desc.offset)
                relative_offset = byte_offset - range_start
            if int(tensor.byte_offset) != relative_offset:
                raise ValueError("remote TASK tensor byte_offset disagrees with its sidecar range")
            task_args.add_tensor(
                backing.tensor(tensor.shapes, tensor.dtype, strides=tensor.strides, byte_offset=byte_offset),
                transfer=transfer,
            )
    except BaseException:
        # A rejected arg leaves the caller no list to release, so the backings minted for the args
        # that did decode are released here.
        for backing in inline_backings:
            backing.close()
        raise

    for scalar in resolved_scalars:
        task_args.add_scalar(int(scalar))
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
) -> tuple[Buffer, int]:
    start = int(desc.inline_payload_offset)
    end = start + int(desc.inline_payload_len)
    payload = args.inline_payload[start:end]
    if len(payload) != desc.inline_payload_len:
        raise ValueError("HOST_INLINE payload range exceeds inline arena")
    backing = mint_inline_buffer(len(payload))
    ctypes.memmove(backing.base, payload, len(payload))
    backing.access = AccessMode.READ
    return backing, 0


def _resolve_session_backing(
    desc: RemoteTensorDesc,
    buffers: dict[tuple[int, ...], _RemoteBufferEntry],
    worker_id: int,
    *,
    placeholder=None,
) -> tuple[Buffer, int]:
    if desc.owner_worker_id == worker_id and desc.address_space in (
        RemoteAddressSpace.REMOTE_HOST,
        RemoteAddressSpace.REMOTE_DEVICE,
    ):
        key = _buffer_key(desc.buffer_id, desc.generation)
    elif desc.address_space in (RemoteAddressSpace.REMOTE_WINDOW, RemoteAddressSpace.UB_LDST):
        key = (desc.owner_worker_id, desc.buffer_id, desc.generation, desc.rkey_or_token)
    else:
        raise ValueError("remote TASK descriptor names a different worker without an imported buffer handle")
    entry = buffers.get(key)
    if entry is None:
        raise KeyError("remote TASK descriptor names an unknown or stale buffer/import generation")
    if desc.address_space != entry.address_space:
        raise ValueError("remote TASK address space disagrees with its registered backing")
    if entry.released:
        raise ValueError("remote TASK descriptor references a released buffer/import")
    if entry.borrowed_domain is not None and buffer_reference(entry.wire_buffer()).to_descriptor() != placeholder:
        raise ValueError("remote TASK borrowed backing does not match its registered descriptor")
    if desc.offset < entry.offset or desc.offset + desc.nbytes > entry.offset + entry.nbytes:
        raise ValueError("remote TASK descriptor range exceeds buffer/import")
    return entry.wire_buffer(), int(entry.offset)


def _mpi_host_mappings(inner_worker, manifest, owner: bytes) -> ChildHostMappings:
    if (
        inner_worker.level != 2
        or manifest.get("parent_shares_host") is not True
        or manifest.get("platform") not in ("a2a3", "a5")
        or manifest.get("runtime") != "tensormap_and_ringbuffer"
    ):
        raise ValueError("L3 Host MAP requires a colocated onboard chip executor")
    registry = inner_worker._l2_import_registry()
    mappings = registry.host_mappings
    if isinstance(mappings, ChildHostMappings):
        return mappings
    if mappings is not None:
        mappings.require_closed()
    chip = inner_worker._chip_worker
    assert chip is not None
    mappings = ChildHostMappings(
        chip,
        registry,
        owner_instance_id=owner,
        rank=manifest["worker_id"],
        rank_count=manifest["node_count"],
        alive=lambda: inner_worker._chip_worker is chip,
        finalize=lambda: inner_worker._finalize_chip_resources(),
    )
    registry.host_mappings = mappings
    return mappings


def _mpi_diagnostic_prefix(worker, manifest, config, capture_index: int) -> str:
    from .worker import _config_diagnostics_any  # noqa: PLC0415

    prefix = config.output_prefix
    if worker.level != 2:
        return _level_capture_prefix(prefix, worker)
    if not _config_diagnostics_any(config):
        return prefix
    if worker._config.get("collect_across_runs"):
        session_id = int(manifest["session_id"])
        witness = Path(prefix or ".") / f".simpler-dfx-{session_id:016x}-{manifest['parent_rank']}"
        try:
            observed = witness.read_text(encoding="ascii")
        except OSError as exc:
            raise RuntimeError(f"L2 diagnostics cannot access the parent's output directory {witness.parent}") from exc
        if observed != f"{session_id:016x}":
            raise RuntimeError("L2 diagnostics could not verify the parent's output directory")
    return str(Path(prefix) / f"rank{manifest['worker_id']}" / f"d{capture_index}") if prefix else prefix


def _chip_control_needs_idle(control):
    if control.control_name == ControlName.CHIP_CCU_CONTROL:
        # Terminal recovery must still reach a rank whose task is blocked.
        return _CCU_DOMAIN_REQUEST.unpack_from(control.command_bytes)[2] in (5, 9)
    return control.control_name in (
        ControlName.COMMIT_REGISTER_CALLABLE,
        ControlName.UNREGISTER_CALLABLE,
        ControlName.PREPARE_CALLABLE,
    )


def _run_command_loop(  # noqa: PLR0912, PLR0915
    conn: _ExecutorFrameChannel,
    manifest: dict[str, Any],
    inner_worker: Worker,
    manifest_inner_handles: dict[tuple[CallableKind, bytes], CallableHandle] | None = None,
    manifest_dispatch_registry: dict[bytes, Callable[..., Any]] | None = None,
    global_domain_prepare_import: Callable[[GlobalDomainCommand, Worker, int], bytes | None] | None = None,
    task_completed: Callable[[], None] | None = None,
    *,
    cleanup_errors: list[BaseException] | None = None,
) -> None:
    """Collect release errors separately when the caller supplies a cleanup ledger.

    With a collector, command exceptions propagate even when buffer release fails.
    Without a collector, release errors propagate directly.
    """
    diagnostic_capture_index = 0
    session_id = int(manifest["session_id"])
    worker_id = int(manifest["worker_id"])
    dispatch_registry = _DispatcherRegistry(manifest_dispatch_registry)
    prepared_inner: dict[tuple[CallableKind, bytes], Any] = {}
    inner_handles: dict[tuple[CallableKind, bytes], CallableHandle] = dict(manifest_inner_handles or {})
    chip_handle_stacks = {key: [handle] for key, handle in inner_handles.items()} if inner_worker.level == 2 else {}
    next_buffer_id = 1
    fixed_window_refs: dict[int, tuple[int, int]] = {}
    next_export_id = 1
    next_import_id = 1
    buffers: dict[tuple[int, ...], _RemoteBufferEntry] = {}
    # One nonce per runner incarnation, backing the identity of every buffer this loop mints itself
    # (the inner Worker mints its own for the ones it owns).
    session_owner_instance_id = mint_owner_instance_id()
    global_comm_inits: dict[str, Any] = {}
    region_store = None
    region_transactions = None

    parent_node = manifest.get("parent_worker_id")
    if parent_node is not None and inner_worker.level == 2:
        (global_rank,) = manifest["global_device_ranks"]
        inner_worker._global_chip_member = (int(parent_node), worker_id, int(global_rank))

    def revoke_domain_buffers(domain_id: int, generation: int) -> None:
        for key, entry in list(buffers.items()):
            if entry.borrowed_domain == (domain_id, generation):
                entry.close()
                buffers.pop(key)

    def register_domain_buffers(domain_key: tuple[int, int], backings: tuple[Buffer, ...]) -> bytes:
        nonlocal next_buffer_id
        registered = {
            entry.wire_buffer().identity: key for key, entry in buffers.items() if entry.borrowed_domain == domain_key
        }
        references = []
        for backing in backings:
            key = registered.get(backing.identity)
            if key is None:
                key = _buffer_key(next_buffer_id, domain_key[1])
                next_buffer_id += 1
                buffers[key] = _RemoteBufferEntry(
                    backing,
                    backing.nbytes,
                    domain_key[1],
                    RemoteAddressSpace.REMOTE_DEVICE,
                    borrowed_domain=domain_key,
                )
            references.append((buffer_reference(backing).to_descriptor(), *key))
        return encode_domain_buffer_refs(references)

    def mint_session_buffer(nbytes: int) -> Buffer:
        """A POSIX_SHM backing this loop owns, under a buffer_id no other one in the session reuses.

        Every session-minted identity draws from the one counter, so a consumer's map-once import
        cache never sees two different backings arrive under one identity.
        """
        nonlocal next_buffer_id
        if inner_worker.level == 2:
            return inner_worker.create_buffer(max(1, int(nbytes)))
        buffer_id = next_buffer_id
        next_buffer_id += 1
        return create_host_shared_buffer(
            int(nbytes),
            session_owner_instance_id,
            buffer_id=buffer_id,
            owner_worker_path=f"remote/{worker_id}",
        )

    features = 0
    depth = 1
    if inner_worker.level == 2:
        features = HELLO_FEATURE_REMOTE_CHIP
        if inner_worker._has_fixed_memory_windows(0):
            features |= HELLO_FEATURE_FIXED_WINDOWS
        assert inner_worker._chip_worker is not None
        depth = inner_worker._chip_worker.pipeline_depth
    hello = HelloPayload(
        session_id=session_id,
        worker_id=worker_id,
        protocol_version=PROTOCOL_VERSION,
        comm_profile=str(manifest.get("comm_profile", GLOBAL_DOMAIN_PROFILE_SIM)),
        feature_flags=features,
        pipeline_depth=depth,
        resource_sets=depth,
        ready_state=ReadyState.READY,
    )
    conn.send_frame(FrameHeader(FrameType.HELLO, session_id, worker_id, 0), encode_hello(hello))

    chip_progress = MpiChipProgress(inner_worker, conn, manifest, depth) if inner_worker.level == 2 else None
    deferred_frames = deque()
    try:
        while True:
            if chip_progress is not None and chip_progress.tasks:
                chip_progress.poll()
                if chip_progress.tasks and not conn.has_command():
                    time.sleep(0.0005)
                    continue
            if deferred_frames and (chip_progress is None or not chip_progress.tasks):
                frame = deferred_frames.popleft()
            else:
                frame = conn.receive_frame()
            header = frame.header
            if header.session_id != session_id or header.worker_id != worker_id:
                raise RuntimeError("remote session received mismatched session or worker frame")
            if header.frame_type == FrameType.SHUTDOWN:
                if chip_progress is not None:
                    chip_progress.drain()
                return
            if chip_progress is not None and header.frame_type in (
                FrameType.TASK_ACTIVATE,
                FrameType.TASK_CANCEL,
                FrameType.TASK_OBSERVE,
            ):
                if header.frame_type == FrameType.TASK_ACTIVATE:
                    chip_progress.activate(header.sequence)
                elif header.frame_type == FrameType.TASK_CANCEL:
                    chip_progress.cancel(header.sequence)
                else:
                    chip_progress.observe(header.sequence)
                continue
            if header.frame_type == FrameType.CONTROL:
                try:
                    control = decode_control(frame.payload)
                    if chip_progress is not None and _chip_control_needs_idle(control):
                        if chip_progress.failed:
                            raise RuntimeError("chip task admission closed after executor failure")
                        if chip_progress.tasks:
                            deferred_frames.append(frame)
                            continue
                    if control.control_name == ControlName.PREPARE_REGISTER_CALLABLE:
                        digest, kind, registry, target = _prepare_register_callable(control.command_bytes, manifest)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            dispatch_registry.prepare(digest, target)
                        else:
                            prepared_inner[(kind, digest)] = target
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COMMIT_REGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(control.command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            if kind not in (CallableKind.PYTHON_IMPORT, CallableKind.PYTHON_SERIALIZED):
                                raise ValueError("COMMIT_REGISTER_CALLABLE target/kind mismatch")
                            dispatch_registry.commit(digest)
                        elif registry in (
                            RemoteRegistryTarget.INNER_L3_WORKER,
                            RemoteRegistryTarget.REMOTE_CHIP_WORKER,
                        ):
                            key = (kind, digest)
                            if key not in prepared_inner:
                                raise KeyError("COMMIT_REGISTER_CALLABLE inner digest was not prepared")
                            target = prepared_inner.pop(key)
                            if kind == CallableKind.PYTHON_IMPORT:
                                handle = inner_worker._register_child_python_import(target, digest=digest)  # noqa: SLF001
                            elif kind == CallableKind.CHIP_CALLABLE:
                                handle = (
                                    inner_worker.register(target)
                                    if inner_worker.level == 2
                                    else inner_worker._register_child_chip(  # noqa: SLF001
                                        target, digest=digest, publish_handle=True
                                    )
                                )
                                if handle is None:
                                    raise RuntimeError("INNER_L3_WORKER CHIP_CALLABLE install did not publish a handle")
                            else:
                                raise ValueError("COMMIT_REGISTER_CALLABLE unsupported inner callable kind")
                            inner_handles[key] = handle
                            if inner_worker.level == 2:
                                chip_handle_stacks.setdefault(key, []).append(handle)
                            _publish_inner_handle(digest, handle)
                        else:
                            raise ValueError("COMMIT_REGISTER_CALLABLE target/kind mismatch")
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.ABORT_REGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(control.command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            dispatch_registry.abort(digest)
                        elif registry in (
                            RemoteRegistryTarget.INNER_L3_WORKER,
                            RemoteRegistryTarget.REMOTE_CHIP_WORKER,
                        ):
                            prepared_inner.pop((kind, digest), None)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.UNREGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(control.command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            if kind not in (CallableKind.PYTHON_IMPORT, CallableKind.PYTHON_SERIALIZED):
                                raise ValueError("UNREGISTER_CALLABLE target/kind mismatch")
                            dispatch_registry.unregister(digest)
                        elif registry in (
                            RemoteRegistryTarget.INNER_L3_WORKER,
                            RemoteRegistryTarget.REMOTE_CHIP_WORKER,
                        ):
                            key = (kind, digest)
                            prepared_inner.pop(key, None)
                            if inner_worker.level == 2:
                                handles = chip_handle_stacks.get(key, [])
                                if handles:
                                    inner_worker.unregister(handles[-1])
                                    handles.pop()
                                if handles:
                                    inner_handles[key] = handles[-1]
                                else:
                                    chip_handle_stacks.pop(key, None)
                                    inner_handles.pop(key, None)
                                    _unpublish_inner_handle(digest)
                            else:
                                handle = inner_handles.pop(key, None)
                                if handle is not None:
                                    inner_worker.unregister(handle)
                                    _unpublish_inner_handle(digest)
                        else:
                            raise ValueError("UNREGISTER_CALLABLE target/kind mismatch")
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.PREPARE_CALLABLE:
                        digest, kind, registry = _decode_digest_command(control.command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_CHIP_WORKER:
                            if inner_worker.level != 2 or (kind, digest) not in inner_handles:
                                raise KeyError("PREPARE_CALLABLE names an unregistered CHIP callable")
                            _control_reply(
                                conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                            )
                            continue
                        if registry != RemoteRegistryTarget.REMOTE_TASK_DISPATCHER or kind not in (
                            CallableKind.PYTHON_IMPORT,
                            CallableKind.PYTHON_SERIALIZED,
                        ):
                            raise ValueError("PREPARE_CALLABLE target/kind mismatch")
                        if dispatch_registry.get(digest) is None:
                            raise KeyError("PREPARE_CALLABLE digest is not committed in dispatcher registry")
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name in (ControlName.COMMITTED_DEVICE_MEMORY, ControlName.DEVICE_MEMORY_INFO):
                        if inner_worker.level != 2 or control.command_bytes:
                            raise ValueError("device memory queries require an L2 rank and an empty request")
                        if control.control_name == ControlName.COMMITTED_DEVICE_MEMORY:
                            result = struct.pack("<Q", inner_worker.committed_device_memory())
                        else:
                            info = inner_worker.device_memory_info()
                            result = struct.pack("<QQ", info.free_bytes, info.total_bytes)
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.ALLOC_CHIP_BUFFER:
                        if inner_worker.level != 2 or len(control.command_bytes) != 9:
                            raise ValueError("ALLOC_CHIP_BUFFER requires an L2, a uint64 size and an exportable flag")
                        nbytes, exportable = struct.unpack("<QB", control.command_bytes)
                        if exportable not in (0, 1) or (exportable and not manifest.get("parent_shares_host")):
                            raise ValueError("exportable chip allocation requires a colocated parent")
                        if nbytes == 0:
                            raise ValueError("ALLOC_CHIP_BUFFER size must be positive")
                        backing = inner_worker.malloc(nbytes, exportable=bool(exportable))
                        allocation = inner_worker._vmm_buffers.get(backing.identity)  # noqa: SLF001
                        buffer_id = next_buffer_id
                        next_buffer_id += 1
                        generation = 1
                        buffers[_buffer_key(buffer_id, generation)] = _RemoteBufferEntry(
                            backing, nbytes, generation, RemoteAddressSpace.REMOTE_DEVICE, owner=inner_worker
                        )
                        payload = encode_control_reply(
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            0,
                            "",
                            struct.pack(
                                "<QQQQi",
                                buffer_id,
                                generation,
                                allocation.shareable_handle if allocation else 0,
                                allocation.mapping_bytes if allocation else 0,
                                allocation.device_id if allocation else -1,
                            ),
                        )
                        conn.send_frame(
                            FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, header.sequence), payload
                        )
                    elif control.control_name == ControlName.CHIP_FIXED_WINDOW:
                        if inner_worker.level != 2:
                            raise ValueError("fixed window query requires an L2")
                        (core,) = struct.unpack("<i", control.command_bytes)
                        try:
                            if core < -1:
                                raise ValueError("invalid Core ID")
                            ref = fixed_window_refs.get(core)
                            if ref is None:
                                address = (
                                    inner_worker.get_base_addr(memory="global")
                                    if core == -1
                                    else inner_worker.get_base_addr(coreid=core)
                                )
                                ref = _buffer_key(next_buffer_id, 1)
                                next_buffer_id += 1
                                buffers[ref] = _RemoteBufferEntry(
                                    address._window,
                                    address.nbytes,
                                    1,
                                    RemoteAddressSpace.REMOTE_DEVICE,  # noqa: SLF001
                                    owner=inner_worker,
                                    fixed_window=True,
                                )
                                fixed_window_refs[core] = ref
                            result = struct.pack("<BQQQ", 0, *ref, buffers[ref].nbytes)
                        except NotImplementedError:
                            result = struct.pack("<BQQQ", 1, 0, 0, 0)
                        except ValueError:
                            result = struct.pack("<BQQQ", 2, 0, 0, 0)
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.VMM_CHIP_LEASE:
                        if inner_worker.level != 2 or not manifest.get("parent_shares_host"):
                            raise ValueError("VMM lease requires a colocated MPI L2")
                        buffer_id, generation, op, token = struct.unpack("<QQBQ", control.command_bytes)
                        entry = buffers[_buffer_key(buffer_id, generation)]
                        if not isinstance(entry.data, Buffer) or entry.data.identity not in inner_worker._vmm_buffers:  # noqa: SLF001
                            raise ValueError("VMM lease requires an exportable L2 allocation")
                        if op == buffer_export._ControlOp.RETAIN:  # noqa: SLF001
                            if token not in entry.vmm_leases:
                                try:
                                    entry.vmm_leases[token] = inner_worker.export_buffer(entry.data)
                                except buffer_export.BufferExportError as exc:
                                    entry.vmm_leases[token] = exc.exported
                                    raise
                            else:
                                inner_worker._confirm_export_retained(entry.vmm_leases[token])  # noqa: SLF001
                        elif op == buffer_export._ControlOp.RELEASE:  # noqa: SLF001
                            exported = entry.vmm_leases.get(token)
                            if exported is not None:
                                inner_worker.release_export(exported)
                                del entry.vmm_leases[token]
                        else:
                            raise ValueError("unsupported VMM lease operation")
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.ALLOC_REMOTE_BUFFER:
                        if len(control.command_bytes) != 8:
                            raise ValueError("ALLOC_REMOTE_BUFFER payload must be uint64 nbytes")
                        (nbytes,) = struct.unpack("<Q", control.command_bytes)
                        if nbytes == 0:
                            raise ValueError("ALLOC_REMOTE_BUFFER nbytes must be non-zero")
                        buffer_id = next_buffer_id
                        next_buffer_id += 1
                        generation = 1
                        # Either way the backing is one POSIX_SHM ``Buffer``: a canonical identity
                        # plus a descriptor a consumer resolves by name, so a colocated executor
                        # can map it. The remote buffer_id above is the protocol's own handle
                        # space and names the entry, not the Buffer's identity.
                        try:
                            buf = inner_worker.create_buffer(int(nbytes))
                            entry = _RemoteBufferEntry(
                                buf, int(nbytes), generation, RemoteAddressSpace.REMOTE_HOST, owner=inner_worker
                            )
                        except _NoBufferConsumerError:
                            # A runner without a downstream consumer owns the buffer locally: the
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
                            entry = _RemoteBufferEntry(buf, int(nbytes), generation, RemoteAddressSpace.REMOTE_HOST)
                        key = _buffer_key(buffer_id, generation)
                        buffers[key] = entry
                        remote_addr = entry.addr
                        result = struct.pack(
                            "<iQQiQQQQ",
                            worker_id,
                            buffer_id,
                            generation,
                            int(RemoteAddressSpace.REMOTE_HOST),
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
                        if len(control.command_bytes) != 20:
                            raise ValueError("FREE_REMOTE_BUFFER payload must be worker_id, buffer_id, generation")
                        owner_worker_id, buffer_id, generation = struct.unpack("<iQQ", control.command_bytes)
                        if int(owner_worker_id) != worker_id:
                            raise ValueError("FREE_REMOTE_BUFFER worker mismatch")
                        key = _buffer_key(buffer_id, generation)
                        entry = buffers.get(key)
                        if entry is not None:
                            if entry.fixed_window:
                                raise ValueError("FREE_REMOTE_BUFFER cannot free a platform-owned memory window")
                            if entry.borrowed_domain is not None:
                                raise ValueError("FREE_REMOTE_BUFFER cannot free a borrowed communication domain slice")
                            entry.close(unlink=True)
                            entry.released = True
                            buffers.pop(key, None)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COPY_TO_REMOTE:
                        owner_worker_id, buffer_id, generation, offset, size, data = _copy_command_header(
                            control.command_bytes
                        )
                        if owner_worker_id != worker_id:
                            raise ValueError("COPY_TO_REMOTE worker mismatch")
                        key = _buffer_key(buffer_id, generation)
                        entry = buffers.get(key)
                        if entry is None:
                            raise KeyError("COPY_TO_REMOTE names unknown buffer")
                        if entry.released:
                            raise ValueError("COPY_TO_REMOTE names released buffer")
                        if entry.borrowed_domain is not None and entry.borrowed_domain[0] > 0:
                            raise ValueError("COPY_TO_REMOTE requires copy_to_domain for a borrowed device slice")
                        if len(data) != size:
                            raise ValueError("COPY_TO_REMOTE payload size mismatch")
                        if offset + size > entry.nbytes:
                            raise ValueError("COPY_TO_REMOTE range exceeds buffer")
                        if isinstance(entry.data, Buffer) and entry.data.address_space == AddressSpace.DEVICE:
                            inner_worker.copy_to(entry.data, bytearray(data), nbytes=size, dst_offset=offset)
                        else:
                            ctypes.memmove(entry.addr + offset, data, size)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COPY_FROM_REMOTE:
                        owner_worker_id, buffer_id, generation, offset, size, data = _copy_command_header(
                            control.command_bytes
                        )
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
                        if entry.borrowed_domain is not None and entry.borrowed_domain[0] > 0:
                            raise ValueError("COPY_FROM_REMOTE requires copy_from_domain for a borrowed device slice")
                        if offset + size > entry.nbytes:
                            raise ValueError("COPY_FROM_REMOTE range exceeds buffer")
                        if isinstance(entry.data, Buffer) and entry.data.address_space == AddressSpace.DEVICE:
                            host = bytearray(size)
                            inner_worker.copy_from(host, entry.data, nbytes=size, src_offset=offset)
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
                        request = decode_export_buffer_request(control.command_bytes)
                        if request.owner_worker_id != worker_id:
                            raise ValueError("EXPORT_BUFFER worker mismatch")
                        key = _buffer_key(request.buffer_id, request.generation)
                        entry = buffers.get(key)
                        if entry is None:
                            raise KeyError("EXPORT_BUFFER names unknown buffer")
                        if entry.released:
                            raise ValueError("EXPORT_BUFFER names released buffer")
                        if entry.fixed_window:
                            raise ValueError("EXPORT_BUFFER cannot export a platform-owned memory window")
                        if entry.borrowed_domain is not None:
                            raise ValueError("EXPORT_BUFFER does not support borrowed communication domain slices")
                        if isinstance(entry.data, Buffer) and entry.data.address_space == AddressSpace.DEVICE:
                            raise ValueError("EXPORT_BUFFER requires an exportable device allocation")
                        if request.offset + request.nbytes > entry.nbytes:
                            raise ValueError("EXPORT_BUFFER range exceeds buffer")
                        if request.transport_profile not in ("", POSIX_SHM_TRANSPORT_PROFILE):
                            raise ValueError("EXPORT_BUFFER transport_profile is not supported by posix_shm")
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
                            transport_profile=POSIX_SHM_TRANSPORT_PROFILE,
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
                        request = decode_import_buffer_request(control.command_bytes)
                        if request.importer_worker_id != worker_id:
                            raise ValueError("IMPORT_BUFFER worker mismatch")
                        export_desc = request.export_desc
                        if export_desc.transport_profile != POSIX_SHM_TRANSPORT_PROFILE:
                            raise ValueError("IMPORT_BUFFER transport_profile is not supported by posix_shm")
                        shm_name = export_desc.transport_descriptor.decode("utf-8")
                        # Each MPI process has its own tracker. An importer must never unlink
                        # a peer's segment when its rank exits. A self-import shares its owner's tracker.
                        end = int(export_desc.offset + export_desc.nbytes)
                        shm = (
                            shared_memory.SharedMemory(name=shm_name)
                            if export_desc.owner_worker_id == worker_id
                            else HostBufferMapping(shm_name, end)
                        )
                        try:
                            if end > shm.size:
                                raise ValueError("IMPORT_BUFFER export extent exceeds its named backing")
                            import_id = next_import_id
                            next_import_id += 1
                            key = (
                                export_desc.owner_worker_id,
                                export_desc.buffer_id,
                                export_desc.generation,
                                import_id,
                            )
                            entry = _RemoteBufferEntry(
                                shm,
                                int(export_desc.nbytes),
                                int(export_desc.generation),
                                export_desc.address_space,
                                offset=int(export_desc.offset),
                            )
                            entry.wire = _import_wire_buffer(
                                export_desc, shm_name, entry.addr, shm.size, int(request.requested_access_flags)
                            )
                            buffers[key] = entry
                        except BaseException:
                            shm.close()
                            raise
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
                            transport_profile=POSIX_SHM_TRANSPORT_PROFILE,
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
                        request = decode_release_import_request(control.command_bytes)
                        if request.importer_worker_id != worker_id:
                            raise ValueError("RELEASE_IMPORT worker mismatch")
                        key = (request.owner_worker_id, request.buffer_id, request.generation, request.import_id)
                        entry = buffers.get(key)
                        if entry is None:
                            raise KeyError("RELEASE_IMPORT names unknown import")
                        if entry.borrowed_domain is not None:
                            raise ValueError("RELEASE_IMPORT cannot release a borrowed communication domain slice")
                        entry.released = True
                        buffers.pop(key, None)
                        entry.close(unlink=False)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.DELEGATED_REGION:
                        from .comm_provider import (  # noqa: PLC0415
                            DeviceAllocationTarget,
                            ProviderRegionStore,
                            RegionAllocationContext,
                            RegionEnvironmentKind,
                        )
                        from .comm_provider_control import (  # noqa: PLC0415
                            ProviderTransactionTable,
                            handle_terminal_delegated_region,
                            parse_request,
                        )
                        from .worker import _forward_delegated_region  # noqa: PLC0415

                        staged = bytearray(control.command_bytes)
                        envelope = parse_request(staged)
                        topology = manifest["mpi_topology"]
                        path = topology.delegated_rank_path(manifest["rank"], envelope.session_instance_id)
                        if inner_worker.level == 2:
                            if path.encode("ascii") != envelope.provider_path:
                                raise ValueError("delegated region provider must be the receiving L2 rank")
                            if region_store is None:
                                environment = (
                                    RegionEnvironmentKind.SIM
                                    if manifest["platform"].endswith("sim")
                                    else RegionEnvironmentKind.ONBOARD
                                )
                                region_store = ProviderRegionStore(
                                    RegionAllocationContext(
                                        environment_kind=environment,
                                        target=DeviceAllocationTarget(manifest["device_ids"][0]),
                                    ),
                                    identity_allocator=inner_worker._buffer_identity_allocator,
                                )
                                region_transactions = ProviderTransactionTable()
                            assert region_transactions is not None
                            handle_terminal_delegated_region(memoryview(staged), region_transactions, region_store)
                        else:
                            _forward_delegated_region(inner_worker, path, memoryview(staged))
                        _control_result_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            bytes(staged),
                        )
                    elif control.control_name == ControlName.DFX_FLUSH:
                        if inner_worker.level != 2 or len(control.command_bytes) != 8:
                            raise ValueError("DFX_FLUSH requires one L2 timeout budget")
                        budget = int.from_bytes(control.command_bytes, "little")
                        if not 1 <= budget <= 2**31 - 1:
                            raise ValueError("DFX_FLUSH timeout budget is outside the native range")
                        registry = inner_worker._chip_import_registry
                        mapping = registry.host_mappings if registry is not None else None
                        if not (isinstance(mapping, ChildHostMappings) and mapping.native_finalized):
                            assert inner_worker._chip_worker is not None
                            inner_worker._chip_worker.flush_diagnostics(budget)
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, bytes(32)
                        )
                    elif control.control_name == ControlName.CHIP_CCU_CONTROL:
                        result = inner_worker._control_mpi_ccu(control.command_bytes, worker_id)
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.HOST_MAP_CONTROL:
                        payload = control.command_bytes
                        _, _, _, descriptor = decode_host_mapping_control(payload)
                        result = _mpi_host_mappings(
                            inner_worker, manifest, descriptor.identity.owner_instance_id
                        ).handle(payload)
                        _control_result_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            result,
                        )
                    elif control.control_name == ControlName.INIT_CHIP_COMM:
                        inner_worker._init_mpi_chip_comm(control.command_bytes, worker_id)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.ALLOC_CHIP_DOMAIN:
                        owner, request = control.command_bytes[:8], control.command_bytes[8:]
                        ownership, state, error = inner_worker._alloc_mpi_chip_domain(owner, request, worker_id)
                        references = b""
                        if not error:
                            try:
                                # An immediate L3 parent's allocation ids occupy a disjoint
                                # namespace from L4 global transaction ids on the same chip.
                                references = register_domain_buffers((-state.allocation_id, 1), state.backings)
                            except Exception as exc:
                                error = str(exc)
                        _control_result_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            encode_chip_domain_outcome(ownership, state.mapping_size, error, references),
                        )
                    elif control.control_name == ControlName.RELEASE_CHIP_DOMAIN:
                        owner, request = control.command_bytes[:8], control.command_bytes[8:]
                        allocation_id = inner_worker._release_mpi_chip_domain(owner, request)
                        revoke_domain_buffers(-allocation_id, 1)
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COMM_INIT:
                        command = decode_comm_init(control.command_bytes)
                        manifest_profile = str(manifest.get("comm_profile", GLOBAL_DOMAIN_PROFILE_SIM))
                        if command.cluster_id != str(manifest.get("cluster_id", "")):
                            raise ValueError("COMM_INIT cluster_id does not match the session manifest")
                        if command.profile != manifest_profile:
                            raise ValueError("COMM_INIT profile does not match the session manifest")
                        global_ranks = tuple(int(rank) for rank in manifest.get("global_device_ranks", ()))
                        if parent_node is not None and inner_worker.level == 2:
                            node_worker_id = int(parent_node)
                            if command.node_rank != node_worker_id:
                                raise ValueError("COMM_INIT node identity does not match the chip parent")
                            local_members = tuple(
                                member
                                for member in command.members
                                if (member.node_worker_id, member.local_worker_id) == (node_worker_id, worker_id)
                            )
                            if len(local_members) != 1 or local_members[0].global_device_rank != global_ranks[0]:
                                raise ValueError("COMM_INIT membership does not identify this chip executor")
                        else:
                            if command.node_rank != int(manifest.get("node_rank", 0)) or command.node_count != int(
                                manifest.get("node_count", 1)
                            ):
                                raise ValueError("COMM_INIT node identity does not match the session manifest")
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
                        if inner_worker.level == 3 and getattr(inner_worker, "_mpi_direct_session", None) is not None:
                            for member in local_members:
                                result_bytes = inner_worker._global_domain_control(
                                    member.local_worker_id, ControlName.COMM_INIT, control.command_bytes
                                )
                                decode_comm_init_result(result_bytes)
                        global_comm_inits[command.topology_hash] = command
                        _control_result_reply(
                            conn,
                            manifest,
                            header.sequence,
                            control.control_name,
                            control.control_version,
                            encode_comm_init_result(result),
                        )
                    elif control.control_name == ControlName.ALLOC_DOMAIN:
                        command = decode_domain_command(control.command_bytes)
                        if not any(
                            init.profile == command.profile and init.members == command.members
                            for init in global_comm_inits.values()
                        ):
                            raise RuntimeError("ALLOC_DOMAIN requires a matching COMM_INIT topology")
                        if command.phase is GlobalDomainPhase.PREPARE_EXPORT:
                            if command.descriptors:
                                raise ValueError("PREPARE_EXPORT must not carry descriptors")
                            result = (
                                global_domain_prepare_import(command, inner_worker, worker_id)
                                if global_domain_prepare_import is not None
                                else None
                            )
                            if result is None:
                                descriptors = inner_worker._prepare_global_domain_node(
                                    command, worker_id if parent_node is None else int(parent_node)
                                )  # noqa: SLF001
                                result = encode_descriptor_table(descriptors)
                            _control_result_reply(
                                conn,
                                manifest,
                                header.sequence,
                                control.control_name,
                                control.control_version,
                                result,
                            )
                        elif command.phase is GlobalDomainPhase.IMPORT:
                            inner_worker._import_global_domain_node(
                                command, worker_id if parent_node is None else int(parent_node)
                            )  # noqa: SLF001
                            _control_reply(
                                conn,
                                manifest,
                                header.sequence,
                                control.control_name,
                                control.control_version,
                                0,
                                "",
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
                                    register_domain_buffers((command.domain_id, command.generation), backings),
                                )
                            except BaseException:
                                revoke_domain_buffers(command.domain_id, command.generation)
                                raise
                        elif command.phase is GlobalDomainPhase.ABORT:
                            revoke_domain_buffers(command.domain_id, command.generation)
                            inner_worker._release_global_domain_node(  # noqa: SLF001
                                GlobalDomainReleaseCommand(command.domain_id, command.generation),
                                suppress_errors=False,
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
                    elif control.control_name == ControlName.RELEASE_DOMAIN:
                        command = decode_release_command(control.command_bytes)
                        revoke_domain_buffers(command.domain_id, command.generation)
                        inner_worker._release_global_domain_node(command)  # noqa: SLF001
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
                        command = decode_copy_command(control.command_bytes, include_data=True)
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
                        command = decode_copy_command(control.command_bytes, include_data=False)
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
                    try:
                        control = decode_control(frame.payload)
                        control_name = control.control_name
                        control_version = control.control_version
                    except BaseException:  # noqa: BLE001
                        control_name = ControlName.PREPARE_CALLABLE
                        control_version = 1
                    _control_reply(
                        conn,
                        manifest,
                        header.sequence,
                        control_name,
                        control_version,
                        1,
                        _format_remote_error(f"remote worker_id={worker_id} control sequence={header.sequence}", exc),
                    )
                continue
            if header.frame_type != FrameType.TASK and not (
                chip_progress and chip_progress.resource_sets > 1 and header.frame_type == FrameType.TASK_STAGE
            ):
                payload = encode_completion(
                    header.sequence, 1, f"unsupported remote frame type {int(header.frame_type)}"
                )
                conn.send_frame(FrameHeader(FrameType.COMPLETION, session_id, worker_id, header.sequence), payload)
                continue

            if chip_progress is not None and chip_progress.tasks and deferred_frames:
                deferred_frames.append(frame)
                continue
            task_failed = False
            try:
                if chip_progress is not None and chip_progress.failed:
                    raise RuntimeError("chip task admission closed after executor failure")
                task = decode_task_payload(frame.payload)
                orch_fn = (
                    inner_handles.get((CallableKind.CHIP_CALLABLE, task.callable_digest))
                    if inner_worker.level == 2
                    else dispatch_registry.get(task.callable_digest)
                )
                if orch_fn is None:
                    raise KeyError(f"remote TASK dispatcher has no callable hashid {task.callable_digest.hex()}")
                for tensor, transfer in zip(task.args.tensors, task.args.transfers, strict=True):
                    if transfer == TensorTransfer.MAP:
                        _mpi_host_mappings(inner_worker, manifest, tensor.buffer.identity.owner_instance_id)
                task_args, inline_backings = _materialize_task_args(
                    task.args,
                    buffers,
                    worker_id,
                    mint_inline_buffer=mint_session_buffer,
                    parent_shares_host=manifest.get("parent_shares_host") is True,
                    resolve_context=inner_worker._resolve_global_domain_scalar if task.args.domain_contexts else None,
                )
                try:
                    task.config.output_prefix = _mpi_diagnostic_prefix(
                        inner_worker, manifest, task.config, diagnostic_capture_index
                    )
                    if chip_progress is not None:
                        from .worker import _config_diagnostics_any  # noqa: PLC0415

                        owner = manifest["parent_owner_instance_id"]
                        if not isinstance(owner, bytes) or len(owner) != 8 or not any(owner):
                            raise ValueError("chip dispatch has no submitting parent identity")
                        if not task.dispatch.dispatch_id or not task.dispatch.run_id:
                            raise ValueError("chip dispatch is missing its parent run or dispatch id")
                        prefix = task.config.output_prefix if _config_diagnostics_any(task.config) else ""
                        dispatch = ChipDispatch(
                            task.dispatch, owner, worker_id, diagnostic_capture_index, prefix, task.callable_digest
                        )
                        if prefix:
                            diagnostic_capture_index += 1
                        chip_progress.stage(
                            header.sequence,
                            header.frame_type == FrameType.TASK_STAGE,
                            orch_fn,
                            task_args,
                            task.config,
                            task.args.tensors,
                            inline_backings,
                            dispatch,
                            task.args.ccu_bindings,
                            task_completed,
                        )
                        continue
                    if task.args.ccu_bindings:
                        raise ValueError("CCU bindings require a chip executor")
                    inner_worker.run(orch_fn, task_args, task.config)
                    # Hook-owned invocation state can outlive the Python graph
                    # callback. Retire it only after Worker.run drains the DAG;
                    # a failed/uncertain run retains it until worker shutdown.
                    if task_completed is not None:
                        task_completed()
                finally:
                    # The chip rank owns its materialized backings through the
                    # native run or shutdown recovery. L3 owns the inline bytes.
                    if chip_progress is None:
                        for backing in inline_backings:
                            backing.close()
                payload = encode_completion(header.sequence, 0, "")
            except BaseException as exc:  # noqa: BLE001
                task_failed = True
                payload = encode_completion(
                    header.sequence,
                    1,
                    _format_remote_error(
                        f"remote worker_id={worker_id} hashid={frame.payload[:32].hex()} sequence={header.sequence}",
                        exc,
                    ),
                )
            conn.send_frame(FrameHeader(FrameType.COMPLETION, session_id, worker_id, header.sequence), payload)
            if task_failed and chip_progress is not None:
                # Retain the rank so the parent can confirm producer, mission and
                # HOST mapping cleanup, including after an early stage rejection.
                chip_progress.failed = True
    finally:
        if region_store is not None:
            from .worker import _provider_sweep_debt_errors  # noqa: PLC0415

            try:
                debts = _provider_sweep_debt_errors(region_store.sweep())
                if debts:
                    raise debts[0]
            except BaseException as exc:
                if cleanup_errors is None:
                    raise
                cleanup_errors.append(exc)
        for key, entry in list(buffers.items()):
            try:
                entry.close(unlink=len(key) == 2)
            except BaseException as exc:
                if cleanup_errors is None:
                    raise
                cleanup_errors.append(exc)
        buffers.clear()
        with _INNER_HANDLE_LOCK:
            _INNER_HANDLES.clear()
