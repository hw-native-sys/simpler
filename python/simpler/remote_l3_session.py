# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Remote L3 session runner.

The runner is started by ``simpler-remote-worker`` after the daemon validates a
bootstrap manifest. It reads the manifest before starting transport threads,
prestarts the embedded L3 Worker, then exposes the Remote L3 command lane.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import importlib
import json
import logging
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial
from multiprocessing import shared_memory
from typing import Any, Callable

from _task_interface import _REMOTE_DEVICE_LEASE_RETRY, _ChipRunCancelledBeforeLaunch, _DeviceLeaseReplyPending

from ._parent_cancel import ParentTaskCancelled, SessionCancellation
from ._runtime_env import unpack_runtime_env
from .buffer import (
    AccessMode,
    AddressSpace,
    BackendKind,
    Buffer,
    CanonicalIdentity,
    LocalEndpointBufferIdentityAllocator,
    buffer_reference,
    create_host_shared_buffer,
    intern_worker_path,
    mint_owner_instance_id,
    remote_backing_identity,
    wrap_fork_inherited,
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
    build_python_serialized_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
    parse_python_import_target,
    validate_hashid,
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
    GLOBAL_DOMAIN_PROFILE_SIM,
    NESTED_GLOBAL_DOMAIN_CONTEXT,
    NESTED_GLOBAL_DOMAIN_ID,
    GlobalDomainCommand,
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
from .remote_l3_limits import FRAME_HEADER_BYTES
from .remote_l3_protocol import (
    FEATURE_TASK_CANCEL,
    HELLO_FEATURE_L3_HOST_ARGS,
    HELLO_FEATURE_REMOTE_CHIP,
    HELLO_FEATURE_STAGE_FD,
    HELLO_FEATURE_TASK_STAGING,
    HELLO_PIPELINE_DEPTH_SHIFT,
    HOST_FD,
    HOST_FD_KEY,
    HOST_INLINE_WRITEBACK,
    HOST_STAGED,
    HOST_TCP_TRANSPORT_PROFILE,
    L2_DRAINING_MARKER,
    MAX_ERROR_BYTES,
    MAX_INLINE_PAYLOAD_BYTES,
    MAX_STAGE_BYTES,
    MAX_TENSORS,
    OPEN_ADOPTED,
    OPEN_NOT_ADOPTED,
    PROTOCOL_VERSION,
    STAGE_CHUNK_BYTES,
    CallableKind,
    ChipCallableBlobLocation,
    ControlName,
    ControlPayload,
    ExportBufferResult,
    Frame,
    FrameHeader,
    FrameType,
    HelloPayload,
    ImportBufferResult,
    ReadyState,
    RemoteAddressSpace,
    RemoteRegistryTarget,
    RemoteTaskArgsWire,
    RemoteTensorDesc,
    StageAck,
    TaskPayloadWire,
    decode_control,
    decode_digest_callable_command,
    decode_export_buffer_request,
    decode_frame,
    decode_host_inline_l3_args,
    decode_import_buffer_request,
    decode_register_callable_command,
    decode_release_import_request,
    decode_remote_chip_callable_payload,
    decode_task_payload,
    encode_completion,
    encode_control_reply,
    encode_export_buffer_result,
    encode_frame,
    encode_hello,
    encode_import_buffer_result,
    encode_register_callable_command,
    host_fd_key,
    read_frame,
    send_frame,
)
from .task_interface import (
    ArgDirection,
    ChipCallable,
    RunPreparationRefused,
    TaskArgs,
    TensorArgType,
    TensorTransfer,
    get_element_size,
)
from .worker import (
    RunHandle,
    Worker,
    _forward_delegated_region,
    _level_capture_prefix,
    _NoBufferConsumerError,
    _provider_sweep_debt_errors,
)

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
    # An imported backing's owner lives in another process, so no ``Buffer`` of this session
    # describes it; ``_import_wire_buffer`` builds one at IMPORT_BUFFER and it is stored here.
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
            if self.data.shm is None or self.data.backend_kind != BackendKind.POSIX_SHM:
                raise ValueError("remote buffer is not backed by SharedMemory")
            return self.data.shm.name
        if not isinstance(self.data, shared_memory.SharedMemory):
            raise ValueError("remote buffer is not backed by SharedMemory")
        return self.data.name

    def close(self, *, unlink: bool = False) -> None:
        if self.borrowed_domain is not None:
            self.released = True
            return
        if isinstance(self.data, Buffer):
            # A Buffer always unlinks its own backing on close, so ``unlink`` does not apply here.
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


def _bind_listener(host: str, port: int = 0) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, int(port)))
    sock.listen(1)
    return sock


def _send_ready(fd: int, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, sort_keys=True).encode("utf-8") + b"\n"
    os.write(fd, data)
    os.close(fd)


def _session_timeout_s(manifest: dict[str, Any]) -> float:
    timeout_s = float(manifest.get("session_timeout_s", 30.0))
    if not (timeout_s > 0 and math.isfinite(timeout_s)):
        raise ValueError("manifest session_timeout_s must be a positive finite number of seconds")
    return timeout_s


def _startup_remaining_s(manifest: dict[str, Any]) -> float:
    # The parent's remaining slice of the single root startup budget. Absent only
    # from a pre-P0.3 parent; fall back to the runtime command timeout then. The
    # fallback is evaluated only when the key is absent, so a valid
    # startup_remaining_s is not held hostage to an invalid session_timeout_s.
    if "startup_remaining_s" not in manifest:
        return _session_timeout_s(manifest)
    remaining_s = float(manifest["startup_remaining_s"])
    if not (remaining_s > 0 and math.isfinite(remaining_s)):
        raise ValueError("manifest startup_remaining_s must be a positive finite number of seconds")
    return remaining_s


def _startup_deadline(manifest: dict[str, Any]) -> float:
    # The daemon and this runner share CLOCK_MONOTONIC (same host), so when the
    # daemon supplies an absolute deadline the runner uses it directly — its
    # remaining is measured post-spawn, and its deadline cannot exceed the
    # daemon's. Only a pre-P0.3 daemon omits it; fall back to the duration then.
    if "startup_deadline_monotonic" in manifest:
        deadline = float(manifest["startup_deadline_monotonic"])
        if not math.isfinite(deadline):
            raise ValueError("manifest startup_deadline_monotonic must be a finite monotonic timestamp")
        return deadline
    return time.monotonic() + _startup_remaining_s(manifest)


def _health_loop(
    sock: socket.socket,
    stop: threading.Event,
    session_id: int,
    worker_id: int,
    cancellation: SessionCancellation | None = None,
) -> None:
    conn: socket.socket | None = None
    sock.settimeout(0.2)
    try:
        sequence = 0
        incoming = bytearray()
        while not stop.is_set():
            if conn is None:
                try:
                    conn, _addr = sock.accept()
                    incoming.clear()
                    conn.settimeout(0.2)
                except socket.timeout:
                    continue
            try:
                sequence += 1
                header = FrameHeader(FrameType.HEALTH, session_id, worker_id, sequence)
                conn.sendall(encode_frame(header, b""))
                if cancellation is None:
                    stop.wait(0.2)
                    continue
                try:
                    data = conn.recv(FRAME_HEADER_BYTES - len(incoming))
                except socket.timeout:
                    continue
                if not data:
                    raise ConnectionError("parent health lane closed")
                incoming.extend(data)
                if len(incoming) == FRAME_HEADER_BYTES:
                    cancellation.accept_frame(decode_frame(bytes(incoming)), session_id, worker_id)
                    incoming.clear()
            except (OSError, ValueError):
                try:
                    conn.close()
                except OSError:
                    pass
                conn = None
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        try:
            sock.close()
        except OSError:
            pass


def _format_remote_error(prefix: str, exc: BaseException) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    encoded = f"{prefix}: {text}".encode("utf-8", errors="replace")
    return encoded[:MAX_ERROR_BYTES].decode("utf-8", errors="ignore")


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
    if command.callable_kind == CallableKind.PYTHON_SERIALIZED:
        if not manifest.get("mpi_nested_python_subworkers"):
            raise ValueError("PYTHON_SERIALIZED is not negotiated")
        if command.target_registry != RemoteRegistryTarget.INNER_L3_WORKER or command.payload_version != 1:
            raise ValueError("PYTHON_SERIALIZED requires INNER_L3_WORKER and payload version 1")
        descriptor = build_python_serialized_descriptor(command.payload)
        if hashid_to_digest(compute_callable_hashid(descriptor)) != command.digest:
            raise ValueError("PYTHON_SERIALIZED callable hashid does not match canonical descriptor")
        return command.digest, command.callable_kind, command.target_registry, command.payload
    if command.target_registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
        if command.callable_kind != CallableKind.PYTHON_IMPORT:
            raise ValueError("REMOTE_TASK_DISPATCHER only accepts PYTHON_IMPORT in protocol v1")
        digest, _target, target_callable = _validate_python_import_command(command_payload)
        return digest, command.callable_kind, command.target_registry, target_callable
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
        if registry != RemoteRegistryTarget.REMOTE_TASK_DISPATCHER or kind != CallableKind.PYTHON_IMPORT:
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
    conn: socket.socket,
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
    send_frame(conn, FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, sequence), payload)


def _control_result_reply(
    conn: socket.socket,
    manifest: dict[str, Any],
    sequence: int,
    control_name: ControlName,
    version: int,
    result: bytes,
) -> None:
    session_id = int(manifest["session_id"])
    worker_id = int(manifest["worker_id"])
    payload = encode_control_reply(sequence, control_name, version, 0, "", bytes(result))
    send_frame(conn, FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, sequence), payload)


def _copy_command_header(data: bytes) -> tuple[int, int, int, int, int, bytes]:
    if len(data) < 36:
        raise ValueError("remote buffer copy command is truncated")
    worker_id, buffer_id, generation, offset, size = struct.unpack_from("<iQQQQ", data, 0)
    return int(worker_id), int(buffer_id), int(generation), int(offset), int(size), data[36:]


def _buffer_key(buffer_id: int, generation: int) -> tuple[int, int]:
    return int(buffer_id), int(generation)


def _import_wire_buffer(export_desc: Any, shm_name: str, base: int) -> Buffer:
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
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.POSIX_SHM,
        nbytes=int(export_desc.nbytes),
        body=shm_name.encode("utf-8"),
        shm=None,
        base=int(base),
    )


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
    for backing in backings:
        try:
            if release is None:
                backing.close()
            else:
                release(backing)
        except Exception as exc:  # noqa: BLE001 -- each backing has a separate lifetime.
            logging.getLogger(__name__).exception("Failed to close a remote TASK inline buffer")
            if first_error is None:
                first_error = exc
    return first_error


_STAGE_COMMANDS = frozenset(
    (
        ControlName.CONNECT_HOST_FD,
        ControlName.IMPORT_HOST_FD,
        ControlName.RELEASE_HOST_FD,
        ControlName.OPEN_HOST_STAGE,
        ControlName.WRITE_HOST_STAGE,
        ControlName.READ_HOST_STAGE,
        ControlName.CLOSE_HOST_STAGE,
    )
)
_STAGE_VIEW = struct.Struct("<IQI")
_FD_META = struct.Struct("<QB")
_STAGE_CHUNK = struct.Struct("<QIQI")


@dataclass
class _StageView:
    backing: Buffer
    size: int
    direction: int
    offset: int
    written: int = 0


class _HostImports:
    """FD mappings live across tasks until explicit release or Worker shutdown."""

    def __init__(self, worker: Worker, local: bool):
        self.worker = worker
        self.local = local
        self.link: socket.socket | None = None
        self.imports: dict[bytes, Buffer] = {}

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

    def _import(self, data: bytes, *, reject: bool) -> None:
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
                    or packet != data[: HOST_FD_KEY.size]
                ):
                    raise ValueError("invalid Host FD packet")
            except BaseException:
                self.link.close()
                raise
            if reject:
                raise RuntimeError("remote L2 accepts only resource cleanup after a task failure")
            if packet in self.imports:
                raise ValueError("duplicate Host FD packet")
            size, access = _FD_META.unpack(data[HOST_FD_KEY.size :])
            self.imports[packet] = self.worker._new_mpi_host_buffer(size, AccessMode(access), fds[0])  # noqa: SLF001
        finally:
            for fd in fds:
                os.close(fd)

    def stage_batch(self, frame: Frame, *, reject: bool) -> StageAck:
        # A refused batch must still consume its remaining socket packets.
        # Undo only newly imported keys. Failed rollback fails the endpoint.
        data = frame.payload
        imported = []
        stride = HOST_FD_KEY.size + _FD_META.size
        for offset in range(0, len(data), stride):
            entry = data[offset : offset + stride]
            key = entry[: HOST_FD_KEY.size]
            # _import may publish a mapping before closing the received FD fails.
            # Reserve rollback ownership before that handoff, never for an older key.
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


class _HostStage:
    """One ordered MPI endpoint owns one temporary set until readback or abort."""

    def __init__(self, worker: Worker, local: bool, *, forward: bool = False):
        self.worker = worker
        self.local = local
        self.fd = _HostImports(worker, local)
        self.pool = None
        if forward and worker.level == 3 and worker._mpi_host_links:  # noqa: SLF001
            self.pool = _ForwardHostPool(worker)
        self.token = 0
        self.views: dict[int, _StageView] = {}
        self.used = False
        self.complete = False
        self.retained = False

    def close(self) -> None:
        if self.retained:
            return
        while self.views:
            index = next(iter(self.views))
            backing = self.views[index].backing
            if self.pool is None:
                self.worker.release_buffer(backing)
            else:
                self.pool.release(backing, reuse=self.complete)
            del self.views[index]

    def _open(self, token: int, data: bytes) -> bytes:
        if token <= self.token or self.views:
            raise ValueError("stale or busy Host stage")
        self.token = token
        self.used = self.complete = False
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
            if self.pool is not None:
                access = {1: AccessMode.READ, 2: AccessMode.WRITE, 3: AccessMode.READWRITE}[direction]
                buf, reused = self.pool.acquire(size, access)
            else:
                buf = self.worker.create_buffer(size)
                reused = False
            self.views[index] = _StageView(buf, size, direction, 0)
            # Reserve space before the rank can fault pages into a sparse mapping.
            if hasattr(os, "posix_fallocate") and hasattr(buf.shm, "_fd"):
                os.posix_fallocate(getattr(buf.shm, "_fd"), 0, size)
            if reused and direction == 2:
                # Output-only stages have no upload to overwrite a previous result.
                ctypes.memset(buf.base, 0, size)
        if pos != len(data):
            raise ValueError("trailing Host stage data")
        return b""

    def control(self, command: ControlName, data: bytes, *, reject_import: bool = False) -> bytes:
        if command == ControlName.CONNECT_HOST_FD:
            self.fd._connect(data)
            return b""
        if command == ControlName.IMPORT_HOST_FD:
            self.fd._import(data, reject=reject_import)
            return b""
        if command == ControlName.RELEASE_HOST_FD:
            self.fd.release(data)
            return b""
        token = struct.unpack_from("<Q", data)[0]
        if command == ControlName.OPEN_HOST_STAGE:
            return self._open(token, data)
        if token != self.token or not token:
            raise ValueError("Host stage generation mismatch")
        if command == ControlName.CLOSE_HOST_STAGE:
            if len(data) != 8:
                raise ValueError("invalid Host stage close")
            self.close()
            # An abandoned Run still owns its views until Worker teardown.
            return b"\x01" if self.retained else b""
        _, index, offset, size = _STAGE_CHUNK.unpack_from(data)
        view = self.views[index]
        if not 0 < size <= STAGE_CHUNK_BYTES or offset + size > view.size:
            raise ValueError("invalid Host stage chunk")
        if command == ControlName.WRITE_HOST_STAGE:
            if self.used or not view.direction & 1 or offset != view.written or len(data) != _STAGE_CHUNK.size + size:
                raise ValueError("invalid Host stage upload")
            ctypes.memmove(view.backing.base + offset, data[_STAGE_CHUNK.size :], size)
            view.written += size
            return b""
        if not self.complete or not view.direction & 2 or len(data) != _STAGE_CHUNK.size:
            raise ValueError("invalid Host stage readback")
        return ctypes.string_at(view.backing.base + offset, size)

    def bind(self, args: RemoteTaskArgsWire, chip: ChipCallable | None = None) -> None:
        staged = {
            i: sc.desc for i, sc in enumerate(args.remote_desc) if sc.desc is not None and sc.desc.flags & HOST_STAGED
        }
        if not staged and not self.views:
            return
        if self.used or staged.keys() != self.views.keys():
            raise ValueError("Host stage does not match TASK")
        self.used = True
        for index, desc in staged.items():
            v = self.views[index]
            if desc.generation != self.token or desc.nbytes != v.size:
                raise ValueError("stale or incomplete Host stage")
            tensor = args.tensors[index]
            meta = decode_host_inline_l3_args(desc.flags & ~HOST_STAGED, tensor.buffer.address_space)
            access = _host_access(tensor.buffer.access, desc.flags, meta, chip, index)
            if v.direction != _ACCESS_BITS[access] or (v.direction & 1 and v.written != v.size):
                raise ValueError("Host stage direction mismatch or incomplete upload")
            v.backing.access = access


_ACCESS_BITS = {AccessMode.READ: 1, AccessMode.WRITE: 2, AccessMode.READWRITE: 3}


def _host_access(grant, flags, meta, chip: ChipCallable | None, index: int) -> AccessMode:
    """Validate the declared grant and deliver only the access required by this task."""
    tagged = None
    if meta is not None:
        tagged = {
            TensorArgType.INPUT: AccessMode.READ,
            TensorArgType.OUTPUT: AccessMode.WRITE,
            TensorArgType.OUTPUT_EXISTING: AccessMode.WRITE,
            TensorArgType.INOUT: AccessMode.READWRITE,
            TensorArgType.NO_DEP: AccessMode.READWRITE,
        }[meta[0]]
    if chip is not None:
        direction = chip.sig(index) if index < chip.sig_count else None
        access = {
            ArgDirection.IN: AccessMode.READ,
            ArgDirection.OUT: AccessMode.WRITE,
            ArgDirection.INOUT: AccessMode.READWRITE,
        }.get(direction)
        if access is None or (tagged is not None and tagged != access):
            raise ValueError("Host direction disagrees with CHIP signature")
    elif tagged is not None:
        access = tagged
    elif flags & HOST_STAGED:
        raise ValueError("missing Host stage direction")
    else:
        # Untagged inline payloads also occur on non-Direct remote sessions.
        access = AccessMode.READWRITE if flags & HOST_INLINE_WRITEBACK else AccessMode.READ
    if grant not in (access, AccessMode.READWRITE) or bool(flags & HOST_INLINE_WRITEBACK) != (
        access != AccessMode.READ
    ):
        raise ValueError("Host access grant or writeback disagrees with task direction")
    return access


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
    if len(args.remote_desc) != len(args.tensors):
        raise ValueError("remote TASK descriptor count does not match tensor count")
    chip = None
    if stage is not None:
        if chip_handle is not None and any(
            sc.desc is not None and sc.desc.address_space == RemoteAddressSpace.HOST_INLINE for sc in args.remote_desc
        ):
            chip = stage.worker._resolve_handle(chip_handle, expected_namespace="LOCAL_CHIP").target  # noqa: SLF001
        stage.bind(args, chip)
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
            if tensor.byte_offset + desc.nbytes > tensor.buffer.nbytes:
                raise ValueError("remote TASK descriptor view range exceeds the wire backing")
            l3_args = None
            if desc.address_space == RemoteAddressSpace.HOST_INLINE and desc.flags & HOST_FD:
                if stage is None or not stage.local or desc.nbytes != view_extent:
                    raise ValueError("Host FD requires a same-host Direct MPI endpoint and a valid view")
                l3_args = decode_host_inline_l3_args(desc.flags, tensor.buffer.address_space)
                if (
                    l3_args is None
                    or (l3_args[1] == TensorTransfer.MAP and not allow_map)
                    or (l3_args[1] == TensorTransfer.NONE and not (chip_host_none or forward_mapped_host))
                ):
                    raise ValueError("Host FD transfer is unavailable on this endpoint")
                _host_access(tensor.buffer.access, desc.flags, l3_args, chip, index)
                backing = stage.fd.resolve(tensor.buffer)
                byte_offset = tensor.byte_offset
            elif desc.address_space == RemoteAddressSpace.HOST_INLINE:
                l3_args = decode_host_inline_l3_args(desc.flags & ~HOST_STAGED, tensor.buffer.address_space)
                if (
                    l3_args is not None
                    and not forward_mapped_host
                    and not (chip_host_none and l3_args[1] == TensorTransfer.NONE)
                ):
                    raise ValueError("staged Host argument metadata requires a nested Direct MPI L3 or HBG L2")
                if desc.flags & HOST_STAGED:
                    if stage is None or not stage.used or view_extent != desc.nbytes:
                        raise ValueError("invalid Host stage binding")
                    view_stage = stage.views[index]
                    backing, byte_offset = view_stage.backing, view_stage.offset
                else:
                    writeback = bool(desc.flags & HOST_INLINE_WRITEBACK)
                    writeback_size += desc.nbytes * writeback
                    if writeback and (host_writebacks is None or writeback_size > MAX_INLINE_PAYLOAD_BYTES):
                        raise ValueError("invalid Host writeback for remote TASK")
                    access = _host_access(tensor.buffer.access, desc.flags, l3_args, chip, index)
                    backing, byte_offset = _materialize_inline_payload(
                        args, desc, mint_inline_buffer, access, stage.pool if stage is not None else None
                    )
                    inline_backings.append(backing)
                    if writeback and host_writebacks is not None:
                        host_writebacks.append(backing)
            else:
                backing, byte_offset = _resolve_session_backing(desc, buffers, worker_id, placeholder=tensor.buffer)
            if int(tensor.byte_offset) != int(byte_offset):
                raise ValueError("remote TASK tensor byte_offset disagrees with its sidecar range")
            # Inline L3 buffers are registered on the Worker, so downstream
            # dispatch can either stage them or map them on a local L2.
            if (
                forward_mapped_host
                and desc.address_space != RemoteAddressSpace.HOST_INLINE
                and backing.backend_kind == BackendKind.POSIX_SHM
            ):
                backing = _borrow_host_mapping_for_child(backing)
                inline_backings.append(backing)
            view = backing.tensor(tensor.shapes, tensor.dtype, strides=tensor.strides, byte_offset=byte_offset)
            tag, transfer = l3_args or (TensorArgType.INPUT, None)
            if chip is not None and l3_args is None and desc.address_space == RemoteAddressSpace.HOST_INLINE:
                # Untagged H2D copies use the CHIP signature validated during binding.
                tag = {
                    AccessMode.READ: TensorArgType.INPUT,
                    AccessMode.WRITE: TensorArgType.OUTPUT_EXISTING,
                    AccessMode.READWRITE: TensorArgType.INOUT,
                }[backing.access]
            task_args.add_tensor(view, tag, transfer=transfer)
        for scalar in scalars:
            task_args.add_scalar(int(scalar))
    except BaseException:
        # A rejected arg leaves the caller no list to release, so the backings minted for the args
        # that did decode are released here.
        _close_inline_backings(inline_backings, release_inline_buffer)
        raise

    return task_args, inline_backings


def _borrow_host_mapping_for_child(backing: Buffer) -> Buffer:
    # This L3 already holds a shared mapping. Expose its process-local VA to
    # the L3 scheduler's inline staging, while the command loop retains the
    # original mapping through the child task and output writeback.
    identity = backing.identity
    return wrap_fork_inherited(
        backing.base,
        backing.nbytes,
        identity.owner_instance_id,
        identity.buffer_id,
        generation=identity.generation,
        access=backing.access,
        backend_kind=BackendKind.FORK_SHM,
    )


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
) -> tuple[Buffer, int]:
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
    return backing, 0


def _resolve_session_backing(
    desc: RemoteTensorDesc,
    buffers: dict[tuple[int, ...], _RemoteBufferEntry],
    worker_id: int,
    *,
    placeholder=None,
) -> tuple[Buffer, int]:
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
    return entry.wire_buffer(), int(desc.offset - entry.offset)


class _L2EndpointFailure(RuntimeError):
    """Do not acknowledge an ordered completion on an unsafe command path."""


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


@dataclass
class _PreparedTask:
    wire: TaskPayloadWire
    target: CallableHandle | Callable[..., Any]
    args: TaskArgs
    backings: list[Buffer]
    writebacks: list[Buffer]
    staged_run: tuple[RunHandle, Callable[[], None]] | None = None
    phase: _StagePhase = _StagePhase.VALIDATED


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
                    raise ValueError("delegated region control requires an A2/A3 TMR provider")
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


def _run_command_loop(  # noqa: PLR0912, PLR0913, PLR0915
    conn: socket.socket,
    manifest: dict[str, Any],
    inner_worker: Worker,
    manifest_inner_handles: dict[tuple[CallableKind, bytes], CallableHandle] | None = None,
    manifest_dispatch_registry: dict[bytes, Callable[..., Any]] | None = None,
    global_domain_prepare_import: Callable[[GlobalDomainCommand, Worker, int], bytes | None] | None = None,
    task_completed: Callable[[], None] | None = None,
    *,
    cleanup_errors: list[BaseException] | None = None,
    run_task: Callable[..., None] | None = None,
    before_fatal_close: Callable[[BaseException], None] | None = None,
    cancellation: SessionCancellation | None = None,
    forward_mapped_host: bool = False,
    task_scope: Callable[[TaskArgs], contextlib.AbstractContextManager[Any]] | None = None,
    poll_staging: bool = False,
    defer_early_launch: Callable[[int], bool] | None = None,
) -> None:
    """Collect release errors separately when the caller supplies a cleanup ledger.

    With a collector, command exceptions propagate even when buffer release fails.
    Without a collector, release errors propagate directly.
    """
    session_id = int(manifest["session_id"])
    worker_id = int(manifest["worker_id"])
    dispatch_registry: dict[bytes, Callable[..., Any]] = dict(manifest_dispatch_registry or {})
    prepared_dispatcher: dict[bytes, Callable[..., Any]] = {}
    prepared_inner: dict[tuple[CallableKind, bytes], Any] = {}
    inner_handles = {key: [handle] for key, handle in (manifest_inner_handles or {}).items()}
    next_buffer_id = 1
    next_export_id = 1
    next_import_id = 1
    buffers: dict[tuple[int, ...], _RemoteBufferEntry] = {}
    # One nonce per runner incarnation, backing the identity of every buffer this loop mints itself
    # (the inner Worker mints its own for the ones it owns).
    session_owner_instance_id = mint_owner_instance_id()
    global_comm_inits: dict[str, Any] = {}
    regions = _DelegatedRegions()

    def unregister_inner(kind: CallableKind, digest: bytes) -> None:
        key = (kind, digest)
        handles = inner_handles.get(key, [])
        # If COMMIT never ran, rollback must preserve any older registration.
        prepared = prepared_inner.pop(key, None) is not None
        handle = handles[-1] if handles and not prepared else None
        if inner_worker.level == 3 and kind == CallableKind.CHIP_CALLABLE:
            try:
                inner_worker._unregister_inner_chip(digest, handle)  # noqa: SLF001
            except BaseException:
                # No handle for this digest is usable until the failed session closes.
                _unpublish_inner_handle(digest)
                raise
        elif handle is not None:
            inner_worker.unregister(handle)
        if handle is None:
            return
        handles.pop()
        if handles:
            _publish_inner_handle(digest, handles[-1])
        else:
            inner_handles.pop(key)
            _unpublish_inner_handle(digest)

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
    chip = inner_worker._chip_worker if poll_staging else None  # noqa: SLF001
    if poll_staging and chip is None:
        raise RuntimeError("MPI L2 staging requires an initialized chip worker")
    if chip is not None:
        staging_grant = min(int(manifest["staging_grant"]), int(chip._run_slot_grant))  # noqa: SLF001
        if staging_grant < 1:
            raise ValueError("MPI L2 staging requires a positive grant")
    staged: dict[int, _PreparedTask | Exception] = {}
    trace_staging = inner_worker.level == 2 and os.environ.get("SIMPLER_MPI_L2_TRACE") == "1"

    def trace_task(event: str, token: int, **fields: object) -> None:
        if trace_staging:
            attributes = " ".join(f"{name}={value}" for name, value in fields.items())
            print(f"S9_L2 {event} worker={worker_id} token={token} ns={time.monotonic_ns()} {attributes}", flush=True)

    def prepare(task: TaskPayloadWire) -> _PreparedTask:
        task.config.output_prefix = _level_capture_prefix(task.config.output_prefix, inner_worker)
        if inner_worker.level == 2:
            handles = inner_handles.get((CallableKind.CHIP_CALLABLE, task.callable_digest))
            target = handles[-1] if handles else None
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
                and isinstance(manifest.get("mpi_worker_path"), str)
                and supports_mpi_l2_host_none(str(manifest.get("platform", "")), str(manifest.get("runtime", "")))
            ),
        )
        return _PreparedTask(task, target, args, backings, writebacks)

    def take_staged(token: int) -> _PreparedTask | Exception:
        if token not in staged:
            raise ValueError("MPI staging token does not name a prepared task")
        return staged.pop(token)

    def reply_stage(token: int, disposition: StageAck) -> None:
        send_frame(conn, FrameHeader(FrameType.TASK_STAGE_ACK, session_id, worker_id, token), bytes([disposition]))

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

    def activate_staged(task: _PreparedTask) -> None:
        assert task.staged_run is not None
        try:
            require_staged_native(task).activate()
        except RunPreparationRefused:
            # Native preparation rolled back, but the published handle still owns its Worker references.
            with contextlib.suppress(RunPreparationRefused):
                task.staged_run[0].wait()
            raise

    def retire_staged(task: _PreparedTask) -> None:
        if task.staged_run is not None:
            run, request_cancel = task.staged_run
            native = require_staged_native(task)
            try:
                if not native.launched:
                    native.abandon()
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
        if error := _close_inline_backings(task.backings, release_inline_buffer):
            raise error

    def drain_staged() -> bool:
        errors = []
        for token in tuple(staged):
            if isinstance(task := take_staged(token), _PreparedTask):
                try:
                    retire_staged(task)
                except BaseException as error:  # noqa: BLE001
                    errors.append(error)
        if errors:
            if cleanup_errors is None:
                raise errors[0]
            cleanup_errors.extend(errors)
        return not errors

    def prepare_successor(task: _PreparedTask, token: int) -> StageAck:
        if chip is None or chip._admissible_run_resource_sets < 2:  # noqa: SLF001
            return StageAck.VALIDATED
        if next(iter(staged)) != token:
            # Acknowledge ownership now so cancellation never waits for head promotion.
            task.phase = _StagePhase.QUEUED
            return StageAck.QUEUED
        try:
            task.staged_run = inner_worker._submit_cancellable_l2(  # noqa: SLF001
                task.target, task.args, task.wire.config, cancel_requested=False, defer_launch=True
            )
        except RunPreparationRefused as error:
            trace_task("prepare_declined", token, reason=str(error))
            return StageAck.VALIDATED
        except BaseException:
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
            send_frame(conn, FrameHeader(FrameType.TASK_PROGRESS, session_id, worker_id, sequence), b"")
            launch_reported = True
        if not staged:
            return
        token, task = next(iter(staged.items()))
        if isinstance(task, _PreparedTask) and task.staged_run is not None and task.phase == _StagePhase.VALIDATED:
            if require_staged_native(task).preparation_disposition.name == "NATIVE_PREPARED":
                send_frame(
                    conn,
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

    drained_tokens: dict[int, None] = {}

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
            del drained_tokens[token]
        if kind != FrameType.TASK_LAUNCH:
            reply_stage(
                token,
                StageAck.CANCELLED if kind == FrameType.TASK_CANCEL else StageAck.VALIDATED,
            )

    def stage_command(frame: Frame) -> None:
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
            if isinstance(task := take_staged(token), _PreparedTask):
                retire_staged(task)
            reply_stage(token, StageAck.CANCELLED)
            return
        if frame.header.frame_type == FrameType.TASK_LAUNCH:
            task = staged.get(token)
            if not isinstance(task, _PreparedTask) or next(iter(staged)) != token:
                raise RuntimeError("MPI early launch does not name the first prepared task")
            if task.phase != _StagePhase.PREPARED:
                raise RuntimeError("MPI early launch requires an unactivated native preparation")
            native = require_staged_native(task)
            if defer_early_launch is not None and defer_early_launch(token):
                task.phase = _StagePhase.LAUNCH_DEFERRED
                return
            native.activate()
            trace_task("early_activate", token, submitted=int(native.launched))
            task.phase = _StagePhase.ACTIVATED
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
            wire = decode_task_payload(frame.payload)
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

    def encode_task_failure(
        frame: Frame, task_token: int | None, prepared: _PreparedTask | Exception | None, exc: BaseException
    ) -> bytes:
        header = frame.header
        context = f"remote worker_id={worker_id} sequence={header.sequence}"
        if task_token is not None:
            context += f" token={task_token}"
        if isinstance(prepared, _PreparedTask):
            context += f" hashid={prepared.wire.callable_digest.hex()}"
        elif header.frame_type == FrameType.TASK and len(frame.payload) >= 32:
            context += f" hashid={frame.payload[:32].hex()}"
        if inner_worker.level == 2 and task_admission_closed and regions.holds_resources:
            # Keep admission state and the native diagnostic ahead of
            # potentially long tracebacks in a bounded completion.
            context += f" {L2_DRAINING_MARKER} {exc}"
        return encode_completion(header.sequence, 1, _format_remote_error(context, exc))

    if poll_staging:
        feature_flags |= HELLO_FEATURE_TASK_STAGING | (staging_grant << HELLO_PIPELINE_DEPTH_SHIFT)
        if manifest.get("mpi_local_stage") is True and staging_grant >= 2:
            feature_flags |= HELLO_FEATURE_STAGE_FD
    hello = HelloPayload(
        session_id=session_id,
        worker_id=worker_id,
        protocol_version=PROTOCOL_VERSION,
        comm_profile=str(manifest.get("comm_profile", GLOBAL_DOMAIN_PROFILE_SIM)),
        feature_flags=feature_flags,
        ready_state=ReadyState.READY,
    )
    send_frame(conn, FrameHeader(FrameType.HELLO, session_id, worker_id, 0), encode_hello(hello))

    terminate_endpoint = False
    if inner_worker.level == 2 and isinstance(manifest.get("mpi_worker_path"), str):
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
            frame = read_frame(conn)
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
                try:
                    control = decode_control(frame.payload)
                    if task_admission_closed and control.control_name not in (
                        ControlName.IMPORT_HOST_FD,
                        ControlName.CLOSE_HOST_STAGE,
                        ControlName.RELEASE_HOST_FD,
                        ControlName.UNMAP_DOMAIN,
                        ControlName.RELEASE_DOMAIN,
                        ControlName.RELEASE_CHIP_DOMAIN,
                        ControlName.DELEGATED_REGION,
                        ControlName.LEASE_L2_DEVICE_BUFFER,
                        ControlName.RETIRE_L3_DEVICE_EXPORT,
                    ):
                        raise RuntimeError("remote L2 accepts only resource cleanup after a task failure")
                    if control.control_name in _STAGE_COMMANDS:
                        if not isinstance(manifest.get("mpi_worker_path"), str) or not (
                            inner_worker.level == 2 or forward_mapped_host
                        ):
                            raise ValueError("Host stages require Direct MPI L2 or L3")
                        result = stage.control(
                            control.control_name, control.command_bytes, reject_import=task_admission_closed
                        )
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.PREPARE_REGISTER_CALLABLE:
                        digest, kind, registry, target = _prepare_register_callable(control.command_bytes, manifest)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            prepared_dispatcher[digest] = target
                        else:
                            prepared_inner[(kind, digest)] = target
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.COMMIT_REGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(control.command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            if kind != CallableKind.PYTHON_IMPORT:
                                raise ValueError("COMMIT_REGISTER_CALLABLE target/kind mismatch")
                            if digest not in prepared_dispatcher:
                                raise KeyError("COMMIT_REGISTER_CALLABLE digest was not prepared")
                            dispatch_registry[digest] = prepared_dispatcher.pop(digest)
                        elif registry in (
                            RemoteRegistryTarget.INNER_L3_WORKER,
                            RemoteRegistryTarget.REMOTE_CHIP_WORKER,
                        ):
                            key = (kind, digest)
                            if key not in prepared_inner:
                                raise KeyError("COMMIT_REGISTER_CALLABLE inner digest was not prepared")
                            target = prepared_inner[key]
                            if kind == CallableKind.PYTHON_IMPORT:
                                handle = inner_worker._register_child_python_import(target, digest=digest)  # noqa: SLF001
                            elif kind == CallableKind.PYTHON_SERIALIZED and manifest.get(
                                "mpi_nested_python_subworkers"
                            ):
                                handle = inner_worker._register_child_mpi_python(target, digest)  # noqa: SLF001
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
                            inner_handles.setdefault(key, []).append(handle)
                            _publish_inner_handle(digest, handle)
                            del prepared_inner[key]
                        else:
                            raise ValueError("COMMIT_REGISTER_CALLABLE target/kind mismatch")
                        _control_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, 0, ""
                        )
                    elif control.control_name == ControlName.ABORT_REGISTER_CALLABLE:
                        digest, kind, registry = _decode_digest_command(control.command_bytes)
                        if registry == RemoteRegistryTarget.REMOTE_TASK_DISPATCHER:
                            prepared_dispatcher.pop(digest, None)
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
                            if kind != CallableKind.PYTHON_IMPORT:
                                raise ValueError("UNREGISTER_CALLABLE target/kind mismatch")
                            prepared_dispatcher.pop(digest, None)
                            dispatch_registry.pop(digest, None)
                        elif registry in (
                            RemoteRegistryTarget.INNER_L3_WORKER,
                            RemoteRegistryTarget.REMOTE_CHIP_WORKER,
                        ):
                            unregister_inner(kind, digest)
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
                        (nbytes,) = struct.unpack("<Q", control.command_bytes)
                        exportable = control.control_name == ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER
                        if exportable and not isinstance(manifest.get("mpi_worker_path"), str):
                            raise ValueError("shared allocation requires a Direct MPI L2")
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
                        if inner_worker.level != 2 or not isinstance(manifest.get("mpi_worker_path"), str):
                            raise ValueError("lease operations require a Direct MPI L2")
                        buffer_id, generation, token, retain = _MPI_LEASE_REQUEST.unpack(control.command_bytes)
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
                        if inner_worker.level != 3 or not isinstance(manifest.get("mpi_worker_path"), str):
                            raise ValueError("forwarded retirement requires a Direct MPI L3 endpoint")
                        token, operation = _REMOTE_EXPORT_RETIRE.unpack_from(control.command_bytes)
                        if operation not in (0, 1):
                            raise ValueError("forwarded retirement operation must be RETIRE (0) or ACK (1)")
                        inner_worker._retire_forwarded_device_export(  # noqa: SLF001
                            token, control.command_bytes[_REMOTE_EXPORT_RETIRE.size :], acknowledge=bool(operation)
                        )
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
                        # plus a descriptor a consumer resolves by name, so a child forked at any
                        # time can map it. The remote buffer_id above is the protocol's own handle
                        # space and names the entry, not the Buffer's identity.
                        try:
                            if isinstance(manifest.get("mpi_worker_path"), str):
                                buf = inner_worker._create_exportable_host_buffer(int(nbytes))  # noqa: SLF001
                            else:
                                buf = inner_worker.create_buffer(int(nbytes))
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
                        send_frame(
                            conn,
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
                            if entry.borrowed_domain is not None:
                                raise ValueError("FREE_REMOTE_BUFFER cannot free a borrowed communication domain slice")
                            if entry.export_leases:
                                raise ValueError("external buffer exports must retire before free")
                            entry.released = True
                            entry.close(unlink=True)
                            buffers.pop(key)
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
                        send_frame(
                            conn,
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
                        if entry.borrowed_domain is not None:
                            raise ValueError("EXPORT_BUFFER does not support borrowed communication domain slices")
                        if request.offset + request.nbytes > entry.nbytes:
                            raise ValueError("EXPORT_BUFFER range exceeds buffer")
                        if request.transport_profile not in ("", HOST_TCP_TRANSPORT_PROFILE):
                            raise ValueError("EXPORT_BUFFER transport_profile is not supported by host_tcp")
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
                            transport_profile=HOST_TCP_TRANSPORT_PROFILE,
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
                        send_frame(
                            conn,
                            FrameHeader(FrameType.CONTROL_REPLY, session_id, worker_id, header.sequence),
                            payload,
                        )
                    elif control.control_name == ControlName.IMPORT_BUFFER:
                        request = decode_import_buffer_request(control.command_bytes)
                        if request.importer_worker_id != worker_id:
                            raise ValueError("IMPORT_BUFFER worker mismatch")
                        export_desc = request.export_desc
                        if export_desc.transport_profile != HOST_TCP_TRANSPORT_PROFILE:
                            raise ValueError("IMPORT_BUFFER transport_profile is not supported by host_tcp")
                        shm_name = export_desc.transport_descriptor.decode("utf-8")
                        shm = shared_memory.SharedMemory(name=shm_name)
                        import_id = next_import_id
                        next_import_id += 1
                        key = (export_desc.owner_worker_id, export_desc.buffer_id, export_desc.generation, import_id)
                        entry = _RemoteBufferEntry(
                            shm,
                            int(export_desc.nbytes),
                            int(export_desc.generation),
                            export_desc.address_space,
                            offset=int(export_desc.offset),
                        )
                        entry.wire = _import_wire_buffer(export_desc, shm_name, entry.addr)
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
                            transport_profile=HOST_TCP_TRANSPORT_PROFILE,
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
                        send_frame(
                            conn,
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
                    elif control.control_name == ControlName.COMMITTED_DEVICE_MEMORY:
                        if inner_worker.level != 2 or control.command_bytes:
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
                            if control.command_bytes:
                                raise ValueError("device_memory_info does not take a payload")
                            info = inner_worker.device_memory_info()
                            result = struct.pack("<QQ", info.free_bytes, info.total_bytes)
                        else:
                            (timeout_ms,) = struct.unpack("<Q", control.command_bytes)
                            if not 0 < timeout_ms < 2**31:
                                raise ValueError("flush_diagnostics requires a positive int32 timeout budget")
                            cw.flush_diagnostics(timeout_ms)
                            result = b""
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
                        )
                    elif control.control_name == ControlName.COMM_INIT:
                        command = decode_comm_init(control.command_bytes)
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
                    elif control.control_name in (
                        ControlName.INIT_CHIP_COMM,
                        ControlName.ALLOC_CHIP_DOMAIN,
                        ControlName.RELEASE_CHIP_DOMAIN,
                    ):
                        if not manifest.get("local_mpi_chip"):
                            raise ValueError("native communication requires a co-located MPI L2")
                        result = inner_worker._mpi_native_domain_control(  # noqa: SLF001
                            control.control_name, control.command_bytes, register_domain_buffers, revoke_domain_buffers
                        )
                        _control_result_reply(
                            conn, manifest, header.sequence, control.control_name, control.control_version, result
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
                                descriptors = inner_worker._prepare_global_domain_node(command, worker_id)  # noqa: SLF001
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
                        command = decode_release_command(control.command_bytes)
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
                    error_code = _REMOTE_DEVICE_LEASE_RETRY if isinstance(exc, _DeviceLeaseReplyPending) else 1
                    if control_name == ControlName.OPEN_HOST_STAGE:
                        error_code = OPEN_ADOPTED if stage.token != prior_token else OPEN_NOT_ADOPTED
                    _control_reply(
                        conn,
                        manifest,
                        header.sequence,
                        control_name,
                        control_version,
                        error_code,
                        _format_remote_error(f"remote worker_id={worker_id} control sequence={header.sequence}", exc),
                    )
                continue
            if header.frame_type not in (FrameType.TASK, FrameType.TASK_ACTIVATE):
                if poll_staging:
                    raise _L2EndpointFailure("unsupported MPI L2 command")
                payload = encode_completion(
                    header.sequence, 1, f"unsupported remote frame type {int(header.frame_type)}"
                )
                send_frame(conn, FrameHeader(FrameType.COMPLETION, session_id, worker_id, header.sequence), payload)
                continue

            task_token = None
            if header.frame_type == FrameType.TASK_ACTIVATE:
                check_staging(frame)
                require_staging_drain()
                task_token = struct.unpack("<Q", frame.payload)[0]
                queue = drained_tokens if task_admission_closed else staged
                if not task_token or next(iter(queue), None) != task_token:
                    raise _L2EndpointFailure("MPI activation is out of preparation order")
                if task_admission_closed:
                    del drained_tokens[task_token]
                else:
                    pending = staged[task_token]
                    if isinstance(pending, _PreparedTask) and pending.phase == _StagePhase.QUEUED:
                        raise _L2EndpointFailure("MPI activation before head promotion")
            elif staged:
                raise _L2EndpointFailure("MPI task bypassed its staged predecessor")
            terminate_endpoint = False
            launch_reported = False
            prepared = None
            try:
                if task_admission_closed:
                    raise RuntimeError("remote L2 task admission is closed after a task failure")
                if task_token is not None:
                    prepared = take_staged(task_token)
                    trace_task("activated", task_token, queued=len(staged))
                else:
                    prepared = prepare(decode_task_payload(frame.payload))
                if isinstance(prepared, Exception):
                    raise prepared
                task = prepared.wire
                orch_fn, task_args, inline_backings = prepared.target, prepared.args, prepared.backings
                task_returned = False
                try:
                    trace_task("execute_command", header.sequence)
                    with (
                        cancellation.task(header.sequence, inner_worker)
                        if cancellation is not None
                        else contextlib.nullcontext()
                    ):
                        terminate_endpoint = inner_worker.level == 2
                        if run_task is not None and isinstance(orch_fn, CallableHandle):
                            run_task(
                                inner_worker,
                                orch_fn,
                                task_args,
                                task.config,
                                header.sequence,
                                **({"stage_command": stage_command} if poll_staging else {}),
                                **({"report_progress": report_progress} if staging_grant > 1 else {}),
                                **({"staged_run": prepared.staged_run} if prepared.staged_run is not None else {}),
                                **(
                                    {"activate": partial(activate_staged, prepared)}
                                    if prepared.staged_run is not None and prepared.phase != _StagePhase.ACTIVATED
                                    else {}
                                ),
                            )
                        else:
                            with task_scope(task_args) if task_scope is not None else contextlib.nullcontext():
                                inner_worker.run(orch_fn, task_args, task.config)
                    task_returned = True
                    trace_task("execute_returned", header.sequence)
                    # Hook-owned invocation state can outlive the Python graph
                    # callback. Retire it only after Worker.run drains the DAG;
                    # a failed/uncertain run retains it until worker shutdown.
                    if task_completed is not None:
                        task_completed()
                    host_writeback = b"".join(
                        ctypes.string_at(backing.base, backing.nbytes) for backing in prepared.writebacks
                    )
                except _L2EndpointFailure:
                    # Keep the ordered command outstanding. Only endpoint teardown
                    # can settle uncertain execution and its source references.
                    terminate_endpoint = True
                    raise
                except BaseException as exc:
                    # run_l2_task promotes unconfirmed retirement to _L2EndpointFailure.
                    # A rolled-back preparation or retired pre-launch cancellation
                    # leaves the endpoint available for subsequent commands.
                    if (
                        terminate_endpoint
                        and not task_returned
                        and isinstance(exc, (RunPreparationRefused, _ChipRunCancelledBeforeLaunch))
                    ):
                        terminate_endpoint = False
                    if terminate_endpoint:
                        # Retire successors before either close or domain cleanup:
                        # an unactivated native run holds a fence indefinitely.
                        drained_tokens.update(dict.fromkeys(staged))
                        staging_drained = drain_staged()
                        if (
                            inner_worker._global_node_domains  # noqa: SLF001
                            or inner_worker._mpi_native_contexts  # noqa: SLF001
                            or inner_worker._buffer_exports  # noqa: SLF001
                            or regions.holds_resources
                            or any(entry.export_leases for entry in buffers.values())
                        ):
                            # Keep the release path open until the caller drops its mappings.
                            # A failed runtime may still reference the staged tensors.
                            stage.retained = bool(stage.views)
                            task_admission_closed = True
                            terminate_endpoint = False
                        else:
                            if before_fatal_close is not None:
                                before_fatal_close(exc)
                            inner_worker._close_framework()  # noqa: SLF001
                    elif inline_backings or stage.views:
                        release = partial(_close_inline_backings, inline_backings, release_inline_buffer)
                        if inner_worker.level == 2 or not inner_worker._defer_abandoned_input_release(
                            task_args, release
                        ):
                            release()
                        elif stage.views:
                            # Worker.close owns registered buffers until the abandoned tree has exited.
                            stage.retained = True
                            task_admission_closed = True
                    raise
                if inline_backings:
                    cleanup_error = _close_inline_backings(inline_backings, retire_inline_buffer)
                    if cleanup_error is not None:
                        raise cleanup_error
                stage.complete = stage.used
                sets = min(staging_grant, chip._admissible_run_resource_sets) if chip is not None else 0  # noqa: SLF001
                if sets:
                    trace_task("capacity", header.sequence, grant=staging_grant, sets=sets)
                payload = encode_completion(header.sequence, 0, "", host_writeback, admissible_sets=sets)
            except ParentTaskCancelled as exc:
                payload = encode_completion(header.sequence, 108, str(exc))
            except BaseException as exc:  # noqa: BLE001
                # A failure after entering the L2 runtime belongs to the MPI
                # rank failure drain. A rejected descriptor leaves the L2 live.
                if terminate_endpoint:
                    raise
                payload = encode_task_failure(frame, task_token, prepared, exc)
            send_frame(conn, FrameHeader(FrameType.COMPLETION, session_id, worker_id, header.sequence), payload)
    finally:
        drain_staged()
        regions.sweep(manifest, cleanup_errors)
        if stage.fd.link is not None:
            stage.fd.link.close()
        # Imported buffers remain registered on the inner Worker through its native drain.
        if stage.views and not terminate_endpoint:
            try:
                stage.close()
            except Exception as exc:
                if cleanup_errors is None:
                    raise
                cleanup_errors.append(exc)
        for key, entry in list(buffers.items()):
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
                entry.close(unlink=len(key) == 2)
            except BaseException as exc:
                if cleanup_errors is None:
                    raise
                cleanup_errors.append(exc)
        buffers.clear()
        with _INNER_HANDLE_LOCK:
            _INNER_HANDLES.clear()


def run_session(
    manifest: dict[str, Any],
    ready_fd: int | None,
    *,
    ready_writer: Callable[[dict[str, Any]], None] | None = None,
    global_domain_prepare_import: Callable[[GlobalDomainCommand, Worker, int], bytes | None] | None = None,
) -> int:
    inner_worker = Worker(
        level=3,
        platform=str(manifest["platform"]),
        runtime=str(manifest.get("runtime", "tensormap_and_ringbuffer")),
        device_ids=tuple(int(x) for x in manifest.get("device_ids", [])),
        num_sub_workers=int(manifest.get("num_sub_workers", 0)),
        heap_ring_size=int(manifest["heap_ring_size"]) if manifest.get("heap_ring_size") is not None else None,
    )
    # The parent-assigned id names this Worker's diagnostics namespace in the
    # collected hierarchy, including when sibling Workers run on other hosts.
    inner_worker._topology_worker_id = int(manifest["worker_id"])
    command_sock: socket.socket | None = None
    health_sock: socket.socket | None = None
    stop_health = threading.Event()
    cancellation = SessionCancellation()
    health_thread: threading.Thread | None = None
    ready_sent = False

    def _publish_ready(payload: dict[str, Any]) -> None:
        nonlocal ready_sent
        if ready_writer is not None:
            ready_writer(payload)
        elif ready_fd is not None:
            _send_ready(ready_fd, payload)
        ready_sent = True

    try:
        # Validate the runtime command timeout wire value up front (rejects a
        # malformed session_timeout_s); the command lane itself idle-waits blocking.
        _session_timeout_s(manifest)
        # Establish this runner's single absolute deadline before any startup work
        # (registry install, inner init) so every stage draws from it. It is the
        # daemon's shared-clock deadline when supplied (so spawn/import time is
        # already charged), else derived from the remaining duration.
        startup_deadline = _startup_deadline(manifest)
        manifest_dispatch_registry = _install_manifest_dispatcher_registry(manifest)
        # Register the inner L3 callables before init() so they are frozen into
        # the eager startup snapshot and uploaded to the chip children before
        # those children publish INIT_READY. init() is the single, eager startup
        # point: it forks and readies the whole inner L3->L2 tree, so the runner
        # reports ready (below) only once that subtree is up.
        manifest_inner_handles = _install_manifest_inner_registry(manifest, inner_worker)
        # Bound the inner startup by the runner's single deadline established
        # above (which already charges registry-install time), not a fresh full
        # session_timeout_s. Mark it non-root so its chip/sub children inherit
        # this runner's process group (see start_new_session in the daemon)
        # rather than splitting into their own — the daemon reaps the whole
        # L3->L2 subtree with one killpg on the runner.
        inner_worker.init(
            runtime_env=unpack_runtime_env(manifest.get("runtime_env")), _startup_deadline=startup_deadline
        )

        listen_host = str(manifest.get("listen_host", "127.0.0.1"))
        command_port = int(manifest.get("command_port", 0) or 0)
        health_port = int(manifest.get("health_port", 0) or 0)
        command_sock = _bind_listener(listen_host) if command_port == 0 else _bind_listener(listen_host, command_port)
        health_sock = _bind_listener(listen_host) if health_port == 0 else _bind_listener(listen_host, health_port)
        health_thread = threading.Thread(
            target=_health_loop,
            args=(health_sock, stop_health, int(manifest["session_id"]), int(manifest["worker_id"]), cancellation),
            daemon=True,
        )
        health_thread.start()

        command_port = int(command_sock.getsockname()[1])
        health_port = int(health_sock.getsockname()[1])
        _publish_ready(
            {
                "ok": True,
                "command_host": str(manifest.get("connect_host", listen_host)),
                "command_port": command_port,
                "health_host": str(manifest.get("connect_host", listen_host)),
                "health_port": health_port,
            },
        )

        # Waiting for the parent to attach is still the attach phase, so bound it
        # by the remaining startup budget — not session_timeout_s. Otherwise a
        # tiny runtime timeout could drop the parent before it connects, and a
        # large one could keep the runner alive well past the root deadline if the
        # parent is lost.
        attach_remaining = startup_deadline - time.monotonic()
        if attach_remaining <= 0:
            raise TimeoutError("remote L3 runner: startup deadline exceeded before parent attach")
        command_sock.settimeout(attach_remaining)
        conn, _addr = command_sock.accept()
        # Force the command connection blocking, explicitly: accept() inherits
        # socket.getdefaulttimeout(), which a user module imported during registry
        # install could have set. A finite timeout would tear down a healthy but
        # idle session; the loop instead idle-waits blocking and ends when the
        # parent closes the command socket (read_frame sees EOF).
        conn.settimeout(None)
        with conn:
            _run_command_loop(
                conn,
                manifest,
                inner_worker,
                manifest_inner_handles,
                manifest_dispatch_registry,
                global_domain_prepare_import,
                cancellation=cancellation,
            )
        return 0
    except BaseException as exc:  # noqa: BLE001
        if not ready_sent:
            try:
                _publish_ready({"ok": False, "error": _format_remote_error("remote session startup", exc)})
            except OSError:
                pass
        return 1
    finally:
        stop_health.set()
        if command_sock is not None:
            try:
                command_sock.close()
            except OSError:
                pass
        if health_thread is not None:
            health_thread.join(timeout=1.0)
        try:
            inner_worker.close()
        except BaseException:  # noqa: BLE001
            pass


def _raise_keyboard_interrupt(_signum, _frame):
    # A daemon cooperative-kill (SIGTERM) unwinds run_session so its finally
    # closes the inner Worker — reaping the L3->L2 subtree — before exit.
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--ready-fd", required=True, type=int)
    ns = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    with open(ns.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    return run_session(manifest, ns.ready_fd)


if __name__ == "__main__":
    sys.exit(main())
