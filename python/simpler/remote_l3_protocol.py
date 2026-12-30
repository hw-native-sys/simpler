# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Frame and payload codec for Direct MPI executors."""

from __future__ import annotations

import enum
import struct
from dataclasses import dataclass

from .buffer import (
    OWNER_INSTANCE_ID_BYTES,
    AccessMode,
    AddressSpace,
    BackendKind,
    BufferDescriptor,
    CanonicalIdentity,
    Tensor,
)
from .remote_l3_limits import FRAME_HEADER_BYTES, MAX_FRAME_PAYLOAD_BYTES
from .task_interface import (
    MAX_WIRE_TENSOR_DIMS,
    CallConfig,
    DataType,
    TensorArgType,
    TensorTransfer,
    _required_remote_access_for_tag,
)

# Tasks carry explicit domain identities for target-side context scalar binding.
# Completions carry explicit L2 drain status. SLR3 uses owner-relative
# byte offsets for imported windows in both the TASK tensor and its sidecar.
# Ordered callable references follow domain context bindings.
MAX_STRING_BYTES = 1024
MAX_ERROR_BYTES = 4096
L2_DRAINING = 2  # COMPLETION error code from a draining Region provider.
L3_CHILD_DRAINING = 3  # A nested L3 observed L2_DRAINING on this Run.
L3_RECLAMATION_UNCONFIRMED = 4
L3_DRAINING_UNCONFIRMED = 5  # Both child drain and outstanding Run references.
MAX_TENSORS = 4096
MAX_SCALARS = 4096
MAX_CALLABLE_REFERENCES = 4096
CALLABLE_REFERENCE_BYTES = 32
MAX_INLINE_PAYLOAD_BYTES = 1024 * 1024
OPEN_NOT_ADOPTED = 2
OPEN_ADOPTED = 3
HOST_FD_KEY = struct.Struct("<8sQI")


def host_fd_key(identity: CanonicalIdentity) -> bytes:
    return HOST_FD_KEY.pack(bytes(identity.owner_instance_id), identity.buffer_id, identity.generation)


HOST_STAGED = 1 << 8
MAX_STAGE_BYTES = 512 * 1024 * 1024
STAGE_CHUNK_BYTES = 4 * 1024 * 1024
STAGE_ZEROED = 1
STAGE_RECLAIM = 2
HOST_FD = 1 << 7
HOST_INLINE_WRITEBACK = 1
# Every Direct MPI argument carries direction and transfer, including resident tensors.
TENSOR_ARG_PRESENT = 1 << 1
_TENSOR_TRANSFER_SHIFT = 2
_TENSOR_TAG_SHIFT = 4
_TENSOR_TRANSFER_MASK = 0x3
_TENSOR_TAG_MASK = 0x7
# Mirrors DESC_MAX_BYTES in src/common/task_interface/buffer.h. ``BufferDescriptor`` construction
# re-checks it, so this bound only makes an over-long body fail at the field that carries it.
MAX_BUFFER_DESCRIPTOR_BODY_BYTES = 32
MAX_TRANSPORT_PROFILE_BYTES = 128
MAX_TRANSPORT_DESCRIPTOR_BYTES = 4096
DIRECT_MPI_TRANSPORT_PROFILE = "direct_mpi"
MAX_CHIP_CALLABLE_DESCRIPTOR_BYTES = 4096
MAX_STAGED_BLOB_TOKEN_BYTES = 1024
REMOTE_BUFFER_ACCESS_READ = 1 << 0
REMOTE_BUFFER_ACCESS_WRITE = 1 << 1
REMOTE_BUFFER_ACCESS_READ_WRITE = REMOTE_BUFFER_ACCESS_READ | REMOTE_BUFFER_ACCESS_WRITE
ACCESS_MODES = {
    REMOTE_BUFFER_ACCESS_READ: AccessMode.READ,
    REMOTE_BUFFER_ACCESS_WRITE: AccessMode.WRITE,
    REMOTE_BUFFER_ACCESS_READ_WRITE: AccessMode.READWRITE,
}
CALLABLE_HASH_DIGEST_BYTES = 32
FRAME_FLAGS_KNOWN = 0
HELLO_FEATURE_REMOTE_CHIP = 1 << 0
FEATURE_TASK_CANCEL = 1 << 1
HELLO_FEATURE_L3_HOST_ARGS = 1 << 2
HELLO_FEATURE_TASK_STAGING = 1 << 3
HELLO_FEATURE_STAGE_FD = 1 << 4
HELLO_PIPELINE_DEPTH_SHIFT = 32
MAGIC = b"SLR3"


class FrameType(enum.IntEnum):
    HELLO = 1
    TASK = 2
    CONTROL = 3
    CONTROL_REPLY = 4
    COMPLETION = 5
    HEALTH = 6
    SHUTDOWN = 7
    CANCEL_TASK = 8
    PEER_CANCEL = 11
    TASK_STAGE = 12
    TASK_STAGE_ACK = 13
    TASK_LAUNCH = 14
    TASK_PREPARE = 15
    TASK_PROGRESS = 16
    TASK_IMPORT_FD = 17
    TASK_ACTIVATE = 9
    TASK_CANCEL = 10


class StageAck(enum.IntEnum):
    VALIDATED = 1
    PREPARED = 2
    CANCELLED = 3
    QUEUED = 4
    IMPORTED = 5
    IMPORT_REJECTED = 6
    RETAINED = 7  # Launch denied. CCU terminal cleanup still owns the preparation.


class ControlName(enum.IntEnum):
    UNREGISTER_CALLABLE = 1
    PREPARE_REGISTER_CALLABLE = 2
    COMMIT_REGISTER_CALLABLE = 3
    ABORT_REGISTER_CALLABLE = 4
    PREPARE_CALLABLE = 5
    ALLOC_REMOTE_BUFFER = 6
    FREE_REMOTE_BUFFER = 7
    COPY_TO_REMOTE = 8
    COPY_FROM_REMOTE = 9
    EXPORT_BUFFER = 10
    IMPORT_BUFFER = 11
    RELEASE_IMPORT = 12
    COMM_INIT = 13
    ALLOC_DOMAIN = 14
    RELEASE_DOMAIN = 15
    COPY_TO_DOMAIN = 16
    COPY_FROM_DOMAIN = 17
    DELEGATED_REGION = 29
    UNMAP_DOMAIN = 31
    DEVICE_MEMORY_INFO = 32
    FLUSH_DIAGNOSTICS = 33
    ALLOC_L2_DEVICE_BUFFER = 34
    COMMITTED_DEVICE_MEMORY = 35
    LEASE_L2_DEVICE_BUFFER = 37
    MPI_SUB_CONTROL = 38
    RETIRE_L3_DEVICE_EXPORT = 39
    INIT_CHIP_COMM = 40
    ALLOC_CHIP_DOMAIN = 41
    RELEASE_CHIP_DOMAIN = 42
    OPEN_HOST_STAGE = 43
    WRITE_HOST_STAGE = 44
    READ_HOST_STAGE = 45
    CLOSE_HOST_STAGE = 46
    CONNECT_HOST_FD = 47
    IMPORT_HOST_FD = 48
    RELEASE_HOST_FD = 49
    ALLOC_SHARED_L2_DEVICE_BUFFER = 50
    OPEN_HOST_INOUT = 51
    CLOSE_HOST_INOUT = 52
    TAKE_HOST_CHUNK = 53
    ZERO_HOST_RANGE = 55
    CHIP_CCU = 56


class RemoteRegistryTarget(enum.IntEnum):
    REMOTE_TASK_DISPATCHER = 1
    REMOTE_CHIP_WORKER = 3
    WORKER_SUBTREE = 4


class CallableKind(enum.IntEnum):
    CHIP_CALLABLE = 1
    PYTHON_SERIALIZED = 2
    PYTHON_IMPORT = 3


class ChipCallableBlobLocation(enum.IntEnum):
    INLINE_BLOB = 1
    STAGED_BLOB = 2


class ReadyState(enum.IntEnum):
    NOT_READY = 0
    READY = 1


class RemoteAddressSpace(enum.IntEnum):
    HOST_INLINE = 1
    REMOTE_DEVICE = 2
    REMOTE_WINDOW = 3
    UB_LDST = 4


@dataclass(frozen=True)
class FrameHeader:
    frame_type: FrameType
    session_id: int
    worker_id: int
    sequence: int
    payload_bytes: int = 0
    flags: int = 0


@dataclass(frozen=True)
class Frame:
    header: FrameHeader
    payload: bytes | memoryview


@dataclass(frozen=True)
class HelloPayload:
    session_id: int
    worker_id: int
    comm_profile: str
    feature_flags: int
    ready_state: ReadyState


@dataclass(frozen=True)
class RemoteTensorDesc:
    address_space: RemoteAddressSpace
    owner_worker_id: int
    buffer_id: int
    offset: int
    nbytes: int
    remote_addr: int
    rkey_or_token: int
    generation: int
    inline_payload_offset: int
    inline_payload_len: int
    flags: int


@dataclass(frozen=True)
class RemoteTensorSidecar:
    present: bool
    desc: RemoteTensorDesc | None = None


@dataclass(frozen=True)
class DomainContextBinding:
    owner_instance_id: bytes
    domain_id: int
    generation: int
    domain_rank: int
    scalar_index: int


@dataclass(frozen=True)
class RemoteTaskArgsWire:
    tensors: tuple[Tensor, ...]
    remote_desc: tuple[RemoteTensorSidecar, ...]
    scalars: tuple[int, ...]
    inline_payload: bytes
    domain_contexts: tuple[DomainContextBinding, ...] = ()
    callable_refs: tuple[bytes, ...] = ()
    ccu_bindings: tuple[tuple[int, int, int], ...] = ()


@dataclass(frozen=True)
class TaskPayloadWire:
    callable_digest: bytes
    config: CallConfig
    args: RemoteTaskArgsWire


@dataclass(frozen=True)
class ControlPayload:
    control_name: ControlName
    control_version: int
    command_bytes: bytes | memoryview


@dataclass(frozen=True)
class RegisterCallableCommand:
    target_registry: RemoteRegistryTarget
    callable_kind: CallableKind
    digest: bytes
    payload_version: int
    payload: bytes


@dataclass(frozen=True)
class DigestCallableCommand:
    target_registry: RemoteRegistryTarget
    callable_kind: CallableKind
    digest: bytes


@dataclass(frozen=True)
class ExportBufferRequest:
    owner_worker_id: int
    buffer_id: int
    generation: int
    offset: int
    nbytes: int
    access_flags: int
    transport_profile: str


@dataclass(frozen=True)
class ExportBufferResult:
    owner_worker_id: int
    buffer_id: int
    generation: int
    address_space: RemoteAddressSpace
    offset: int
    nbytes: int
    export_id: int
    remote_addr: int
    rkey_or_token: int
    ub_ldst_va: int
    access_flags: int
    transport_profile: str
    transport_descriptor: bytes


@dataclass(frozen=True)
class ImportBufferRequest:
    importer_worker_id: int
    requested_access_flags: int
    export_desc: ExportBufferResult


@dataclass(frozen=True)
class ImportBufferResult:
    importer_worker_id: int
    owner_worker_id: int
    buffer_id: int
    generation: int
    import_id: int
    address_space: RemoteAddressSpace
    offset: int
    nbytes: int
    remote_addr: int
    rkey_or_token: int
    ub_ldst_va: int
    access_flags: int
    transport_profile: str
    import_descriptor: bytes


@dataclass(frozen=True)
class ReleaseImportRequest:
    importer_worker_id: int
    owner_worker_id: int
    buffer_id: int
    generation: int
    import_id: int


@dataclass(frozen=True)
class RemoteChipCallablePayload:
    descriptor_bytes: bytes
    blob_location: ChipCallableBlobLocation
    blob_size: int
    blob_sha256: bytes
    inline_blob: bytes
    staged_blob_token: bytes


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def require(self, n: int, what: str) -> None:
        if self.offset > len(self.data) or n > len(self.data) - self.offset:
            raise ValueError(f"remote_wire: truncated {what}")

    def u8(self) -> int:
        self.require(1, "uint8")
        v = self.data[self.offset]
        self.offset += 1
        return v

    def u32(self) -> int:
        self.require(4, "uint32")
        v = struct.unpack_from("<I", self.data, self.offset)[0]
        self.offset += 4
        return int(v)

    def i32(self) -> int:
        self.require(4, "int32")
        v = struct.unpack_from("<i", self.data, self.offset)[0]
        self.offset += 4
        return int(v)

    def u64(self) -> int:
        self.require(8, "uint64")
        v = struct.unpack_from("<Q", self.data, self.offset)[0]
        self.offset += 8
        return int(v)

    def raw(self, n: int, what: str) -> bytes:
        self.require(n, what)
        out = self.data[self.offset : self.offset + n]
        self.offset += n
        return out

    def string(self, max_bytes: int, field_name: str) -> str:
        n = self.u32()
        if n > max_bytes:
            raise ValueError(f"remote_wire: {field_name} exceeds max length")
        return self.raw(n, field_name).decode("utf-8")

    def blob(self, max_bytes: int, field_name: str) -> bytes:
        n = self.u32()
        if n > max_bytes:
            raise ValueError(f"remote_wire: {field_name} exceeds max length")
        return self.raw(n, field_name)

    def done(self, what: str) -> None:
        if self.offset != len(self.data):
            raise ValueError(f"remote_wire: trailing bytes after {what}")


def _put_string(out: bytearray, value: str, max_bytes: int, field_name: str) -> None:
    data = value.encode("utf-8")
    if len(data) > max_bytes:
        raise ValueError(f"remote_wire: {field_name} exceeds max length")
    out.extend(struct.pack("<I", len(data)))
    out.extend(data)


def _put_blob(out: bytearray, value: bytes, max_bytes: int, field_name: str) -> None:
    data = bytes(value)
    if len(data) > max_bytes:
        raise ValueError(f"remote_wire: {field_name} exceeds max length")
    out.extend(struct.pack("<I", len(data)))
    out.extend(data)


def _validate_access_flags(flags: int, field_name: str) -> None:
    if int(flags) == 0:
        raise ValueError(f"remote_wire: {field_name} must be non-zero")
    if int(flags) & ~REMOTE_BUFFER_ACCESS_READ_WRITE:
        raise ValueError(f"remote_wire: {field_name} contains unknown bits")


def _validate_export_result_identity(result: ExportBufferResult) -> None:
    if result.owner_worker_id < 0 or result.buffer_id == 0 or result.generation == 0:
        raise ValueError("remote_wire: export result requires live owner buffer identity")


def _validate_import_result_identity(result: ImportBufferResult) -> None:
    if result.importer_worker_id < 0 or result.owner_worker_id < 0 or result.buffer_id == 0 or result.generation == 0:
        raise ValueError("remote_wire: import result requires live imported buffer identity")


def _frame_header(header: FrameHeader, size: int) -> bytes:
    if size > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError("remote_wire: frame payload exceeds maximum")
    if header.flags & ~FRAME_FLAGS_KNOWN:
        raise ValueError("remote_wire: unknown frame flags")
    return MAGIC + struct.pack(
        "<IQiQII",
        int(header.frame_type),
        int(header.session_id),
        int(header.worker_id),
        int(header.sequence),
        size,
        int(header.flags),
    )


def encode_frame(header: FrameHeader, payload: bytes) -> bytes:
    return _frame_header(header, len(payload)) + payload


def decode_frame(data: bytes | memoryview) -> Frame:
    if len(data) < FRAME_HEADER_BYTES:
        raise ValueError("remote_wire: truncated frame header")
    if data[:4] != MAGIC:
        raise ValueError("remote_wire: bad frame magic")
    raw_type, session_id, worker_id, sequence, payload_bytes, flags = struct.unpack_from("<IQiQII", data, 4)
    try:
        frame_type = FrameType(raw_type)
    except ValueError as exc:
        raise ValueError("remote_wire: unknown frame type") from exc
    if flags & ~FRAME_FLAGS_KNOWN:
        raise ValueError("remote_wire: unknown frame flags")
    if payload_bytes > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError("remote_wire: frame payload exceeds maximum")
    if len(data) - FRAME_HEADER_BYTES != payload_bytes:
        raise ValueError("remote_wire: frame payload length mismatch")
    return Frame(
        FrameHeader(frame_type, int(session_id), int(worker_id), int(sequence), int(payload_bytes), int(flags)),
        data[FRAME_HEADER_BYTES:] if frame_type == FrameType.CONTROL else bytes(data[FRAME_HEADER_BYTES:]),
    )


def encode_hello(payload: HelloPayload) -> bytes:
    out = bytearray()
    out.extend(struct.pack("<Qi", int(payload.session_id), int(payload.worker_id)))
    _put_string(out, payload.comm_profile, MAX_STRING_BYTES, "HELLO.comm_profile")
    out.extend(struct.pack("<QI", int(payload.feature_flags), int(payload.ready_state)))
    return bytes(out)


def decode_call_config(reader: _Reader) -> CallConfig:
    cfg = CallConfig()
    cfg.enable_chip_swimlane = reader.i32()
    cfg.enable_core_swimlane = bool(reader.i32())
    cfg.enable_dump_args = reader.i32()
    cfg.enable_pmu = reader.i32()
    cfg.enable_dep_gen = bool(reader.i32())
    cfg.enable_scope_stats = bool(reader.i32())
    cfg.core_swimlane_ring_size_mib = reader.i32()
    cfg.calendar_pgo_mode = reader.i32()
    prefix = reader.string(MAX_STRING_BYTES, "CallConfig.output_prefix")
    cfg.output_prefix = prefix
    return cfg


def decode_tensor(reader: _Reader) -> Tensor:
    """The wire ``Tensor`` a remote TASK carries per argument: embedded descriptor plus view.

    Shapes and strides are ``ndims``-many, so the slots past ``ndims`` that ``validate_tensor``
    requires zero are never on the wire. ``Tensor`` construction runs that validator, which is what
    keeps this decode behind the same gate as every other Tensor trust boundary.
    """
    owner_instance_id = reader.raw(OWNER_INSTANCE_ID_BYTES, "buffer identity nonce")
    buffer_id = reader.u64()
    generation = reader.u32()
    address_space = reader.u8()
    access = reader.u8()
    backend_kind = reader.u8()
    # An arg bound for a remote worker has no local backing: the authoritative descriptor of its
    # backing is the per-argument RemoteTensorDesc sidecar.
    if backend_kind != int(BackendKind.REMOTE_SIDECAR):
        raise ValueError("remote_wire: a remote TASK tensor must carry no local backing")
    nbytes = reader.u64()
    owner_worker_path_id = reader.u32()
    body = reader.blob(MAX_BUFFER_DESCRIPTOR_BODY_BYTES, "BufferDescriptor.body")
    byte_offset = reader.u64()
    ndims = reader.u32()
    if ndims == 0 or ndims > MAX_WIRE_TENSOR_DIMS:
        raise ValueError("remote_wire: tensor ndims out of range")
    shapes = tuple(reader.u32() for _ in range(ndims))
    strides = tuple(reader.u32() for _ in range(ndims))
    dtype = DataType(reader.u32())
    descriptor = BufferDescriptor(
        identity=CanonicalIdentity(owner_instance_id, buffer_id, generation),
        address_space=AddressSpace(address_space),
        access=AccessMode(access),
        backend_kind=BackendKind(backend_kind),
        nbytes=nbytes,
        body=body,
        owner_worker_path_id=owner_worker_path_id,
    )
    return Tensor(buffer=descriptor, byte_offset=byte_offset, shapes=shapes, strides=strides, dtype=dtype)


def decode_remote_tensor_desc(reader: _Reader) -> RemoteTensorDesc:
    return RemoteTensorDesc(
        address_space=RemoteAddressSpace(reader.u32()),
        owner_worker_id=reader.i32(),
        buffer_id=reader.u64(),
        offset=reader.u64(),
        nbytes=reader.u64(),
        remote_addr=reader.u64(),
        rkey_or_token=reader.u64(),
        generation=reader.u64(),
        inline_payload_offset=reader.u64(),
        inline_payload_len=reader.u64(),
        flags=reader.u64(),
    )


def decode_tensor_argument(desc: RemoteTensorDesc, buffer: BufferDescriptor) -> tuple[TensorArgType, TensorTransfer]:
    """Validate the invocation metadata against the sender's grant before resolving storage."""
    flags = desc.flags
    if not flags & TENSOR_ARG_PRESENT:
        raise ValueError("remote_wire: missing task argument metadata")
    inline = desc.address_space == RemoteAddressSpace.HOST_INLINE
    valid_flags = (
        TENSOR_ARG_PRESENT | (_TENSOR_TRANSFER_MASK << _TENSOR_TRANSFER_SHIFT) | (_TENSOR_TAG_MASK << _TENSOR_TAG_SHIFT)
    )
    if inline:
        valid_flags |= HOST_INLINE_WRITEBACK | HOST_FD | HOST_STAGED
    if flags & ~valid_flags:
        raise ValueError("remote_wire: invalid RemoteTensorDesc flags")
    try:
        tag = TensorArgType((flags >> _TENSOR_TAG_SHIFT) & _TENSOR_TAG_MASK)
        transfer = TensorTransfer((flags >> _TENSOR_TRANSFER_SHIFT) & _TENSOR_TRANSFER_MASK)
    except ValueError as exc:
        raise ValueError("remote_wire: invalid task argument metadata") from exc
    if buffer.access not in (AccessMode.READWRITE, ACCESS_MODES[_required_remote_access_for_tag(tag)]):
        raise ValueError("remote_wire: tensor direction exceeds access grant")
    if buffer.address_space == AddressSpace.DEVICE:
        if inline:
            raise ValueError("remote_wire: HOST_INLINE metadata requires a HOST tensor")
        if transfer != TensorTransfer.NONE:
            raise ValueError("remote_wire: device arguments require NONE")
    elif transfer not in (TensorTransfer.NONE, TensorTransfer.H2D) and not (
        flags & HOST_FD and transfer == TensorTransfer.MAP
    ):
        raise ValueError("remote_wire: invalid Host transfer")
    if inline and (tag != TensorArgType.INPUT) != bool(flags & HOST_INLINE_WRITEBACK):
        raise ValueError("remote_wire: HOST_INLINE argument tag disagrees with writeback")
    return tag, transfer


def _validate_desc(desc: RemoteTensorDesc, inline_payload_len: int, buffer: BufferDescriptor) -> None:
    decode_tensor_argument(desc, buffer)
    if desc.offset + desc.nbytes > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("remote_wire: RemoteTensorDesc offset+nbytes overflows")
    if desc.address_space == RemoteAddressSpace.HOST_INLINE:
        if desc.flags & HOST_STAGED:
            if (
                desc.flags & HOST_FD
                or not desc.generation
                or desc.owner_worker_id
                or desc.buffer_id
                or desc.remote_addr
                or desc.rkey_or_token
                or desc.offset
                or desc.inline_payload_offset + desc.nbytes > MAX_STAGE_BYTES
                or desc.inline_payload_len
                or not 0 < desc.nbytes <= MAX_STAGE_BYTES
            ):
                raise ValueError("remote_wire: invalid staged Host descriptor")
            return
        if (
            desc.owner_worker_id != 0
            or desc.buffer_id != 0
            or desc.remote_addr != 0
            or desc.rkey_or_token != 0
            or desc.generation != 0
        ):
            raise ValueError("remote_wire: HOST_INLINE remote handle fields must be zero")
        if desc.flags & HOST_FD:
            if desc.offset or desc.inline_payload_offset or desc.inline_payload_len or not desc.nbytes:
                raise ValueError("remote_wire: invalid shared Host descriptor")
        elif desc.inline_payload_len != desc.nbytes:
            raise ValueError("remote_wire: HOST_INLINE inline length must equal nbytes")
        if desc.inline_payload_offset + desc.inline_payload_len > inline_payload_len:
            raise ValueError("remote_wire: HOST_INLINE payload range exceeds inline arena")
    else:
        if desc.inline_payload_offset != 0 or desc.inline_payload_len != 0:
            raise ValueError("remote_wire: non-HOST_INLINE inline fields must be zero")
        if desc.owner_worker_id < 0:
            raise ValueError("remote_wire: remote descriptor owner worker must be non-negative")
        if desc.buffer_id == 0 or desc.generation == 0:
            raise ValueError("remote_wire: remote descriptor buffer_id and generation must be non-zero")


def _decode_reference_count(reader: _Reader):
    ref_count = reader.u32()
    # The high bit selects L2 registration references instead of L3 callable references.
    bindings = ()
    if ref_count & (1 << 31):
        count = ref_count & 0x7FFFFFFF
        if not 0 < count <= MAX_CALLABLE_REFERENCES:
            raise ValueError("remote_wire: invalid CCU reference count")
        bindings = tuple((reader.u64(), reader.u64(), reader.u32()) for _ in range(count))
        if any(not a or not r or c == 0xFFFFFFFF for a, r, c in bindings):
            raise ValueError("remote_wire: invalid CCU reference")
        ref_count = 0
    return ref_count, bindings


def decode_remote_task_args(data: bytes) -> RemoteTaskArgsWire:
    reader = _Reader(data)
    tensor_count = reader.u32()
    scalar_count = reader.u32()
    if tensor_count > MAX_TENSORS:
        raise ValueError("remote_wire: tensor count exceeds maximum")
    if scalar_count > MAX_SCALARS:
        raise ValueError("remote_wire: scalar count exceeds maximum")
    tensors = tuple(decode_tensor(reader) for _ in range(tensor_count))
    sidecars: list[RemoteTensorSidecar] = []
    for _ in range(tensor_count):
        present = reader.u8()
        if present not in (0, 1):
            raise ValueError("remote_wire: remote descriptor presence must be 0 or 1")
        sidecars.append(
            RemoteTensorSidecar(False, None)
            if present == 0
            else RemoteTensorSidecar(True, decode_remote_tensor_desc(reader))
        )
    scalars = tuple(reader.u64() for _ in range(scalar_count))
    domain_count = reader.u32()
    if domain_count > scalar_count:
        raise ValueError("remote_wire: too many domain contexts")
    domains = tuple(
        DomainContextBinding(reader.raw(8, "domain owner"), reader.u64(), reader.u64(), reader.u32(), reader.u32())
        for _ in range(domain_count)
    )
    indices = set()
    for binding in domains:
        if not any(binding.owner_instance_id) or binding.domain_id == 0 or binding.generation == 0:
            raise ValueError("remote_wire: invalid domain identity")
        if binding.domain_rank >= 64 or binding.scalar_index >= scalar_count or binding.scalar_index in indices:
            raise ValueError("remote_wire: invalid or duplicate domain scalar index/rank")
        if scalars[binding.scalar_index] != 0:
            raise ValueError("remote_wire: domain scalar must be an unbound placeholder")
        indices.add(binding.scalar_index)
    ref_count, bindings = _decode_reference_count(reader)
    if ref_count > MAX_CALLABLE_REFERENCES:
        raise ValueError("remote_wire: too many callable references")
    refs = tuple(reader.raw(CALLABLE_REFERENCE_BYTES, "callable reference") for _ in range(ref_count))
    inline_len = reader.u32()
    if inline_len > MAX_INLINE_PAYLOAD_BYTES:
        raise ValueError("remote_wire: inline payload exceeds maximum")
    inline_payload = reader.raw(inline_len, "inline payload")
    reader.done("RemoteTaskArgs")
    for index, tensor in enumerate(tensors):
        sidecar = sidecars[index]
        if sidecar.present:
            assert sidecar.desc is not None
            _validate_desc(sidecar.desc, len(inline_payload), tensor.buffer)
    return RemoteTaskArgsWire(tensors, tuple(sidecars), scalars, inline_payload, domains, refs, bindings)


def decode_task_payload(data: bytes) -> TaskPayloadWire:
    reader = _Reader(data)
    digest = reader.raw(CALLABLE_HASH_DIGEST_BYTES, "callable digest")
    cfg = decode_call_config(reader)
    args = decode_remote_task_args(data[reader.offset :])
    return TaskPayloadWire(digest, cfg, args)


def encode_completion(
    sequence: int, error_code: int, error_message: str, host_writeback: bytes = b"", *, admissible_sets: int = 0
) -> bytes:
    data = error_message.encode("utf-8")
    if len(data) > MAX_ERROR_BYTES:
        raise ValueError("remote_wire: completion error message too long")
    if host_writeback and (error_code or len(host_writeback) > MAX_INLINE_PAYLOAD_BYTES):
        raise ValueError("remote_wire: invalid completion writeback")
    report = struct.pack("<I", admissible_sets) if admissible_sets else b""
    return struct.pack("<QiI", int(sequence), int(error_code), len(data)) + data + report + host_writeback


_CONTROL_HEADER = struct.Struct("<III")


def decode_control(data: bytes | memoryview) -> ControlPayload:
    if len(data) < _CONTROL_HEADER.size:
        raise ValueError("remote_wire: truncated control header")
    name, control_version, command_len = _CONTROL_HEADER.unpack_from(data)
    control_name = ControlName(name)
    if control_version == 0:
        raise ValueError("remote_wire: control version must be non-zero")
    if command_len > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError("remote_wire: control payload too large")
    command_bytes = data[_CONTROL_HEADER.size :]
    if len(command_bytes) != command_len:
        raise ValueError("remote_wire: control payload length mismatch")
    if control_name not in (ControlName.WRITE_HOST_STAGE, ControlName.OPEN_HOST_INOUT):
        command_bytes = bytes(command_bytes)
    return ControlPayload(control_name, control_version, command_bytes)


def decode_register_callable_command(data: bytes) -> RegisterCallableCommand:
    reader = _Reader(data)
    target_registry = RemoteRegistryTarget(reader.u32())
    callable_kind = CallableKind(reader.u32())
    digest = reader.raw(CALLABLE_HASH_DIGEST_BYTES, "callable digest")
    payload_version = reader.u32()
    if payload_version == 0:
        raise ValueError("remote_wire: callable payload version must be non-zero")
    payload_len = reader.u32()
    if payload_len > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError("remote_wire: callable payload too large")
    payload = reader.raw(payload_len, "callable payload")
    reader.done("register callable command")
    return RegisterCallableCommand(target_registry, callable_kind, digest, payload_version, payload)


def encode_register_callable_command(
    target_registry: RemoteRegistryTarget,
    callable_kind: CallableKind,
    digest: bytes,
    payload_version: int,
    payload: bytes,
) -> bytes:
    if len(digest) != CALLABLE_HASH_DIGEST_BYTES:
        raise ValueError("remote_wire: callable digest must be 32 bytes")
    if int(payload_version) == 0:
        raise ValueError("remote_wire: callable payload version must be non-zero")
    payload_bytes = bytes(payload)
    if len(payload_bytes) > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError("remote_wire: callable payload too large")
    out = bytearray()
    out.extend(struct.pack("<II", int(target_registry), int(callable_kind)))
    out.extend(bytes(digest))
    out.extend(struct.pack("<II", int(payload_version), len(payload_bytes)))
    out.extend(payload_bytes)
    return bytes(out)


def decode_digest_callable_command(data: bytes) -> DigestCallableCommand:
    reader = _Reader(data)
    target_registry = RemoteRegistryTarget(reader.u32())
    callable_kind = CallableKind(reader.u32())
    digest = reader.raw(CALLABLE_HASH_DIGEST_BYTES, "callable digest")
    reader.done("digest callable command")
    return DigestCallableCommand(target_registry, callable_kind, digest)


def encode_digest_callable_command(
    target_registry: RemoteRegistryTarget,
    callable_kind: CallableKind,
    digest: bytes,
) -> bytes:
    if len(digest) != CALLABLE_HASH_DIGEST_BYTES:
        raise ValueError("remote_wire: callable digest must be 32 bytes")
    return struct.pack("<II", int(target_registry), int(callable_kind)) + bytes(digest)


def encode_remote_chip_callable_payload(payload: RemoteChipCallablePayload) -> bytes:
    if len(payload.blob_sha256) != CALLABLE_HASH_DIGEST_BYTES:
        raise ValueError("remote_wire: CHIP_CALLABLE blob_sha256 must be 32 bytes")
    blob_size = int(payload.blob_size)
    if blob_size <= 0:
        raise ValueError("remote_wire: CHIP_CALLABLE blob_size must be non-zero")
    location = ChipCallableBlobLocation(payload.blob_location)
    if location == ChipCallableBlobLocation.INLINE_BLOB:
        if len(payload.inline_blob) != blob_size or payload.staged_blob_token:
            raise ValueError("remote_wire: CHIP_CALLABLE inline payload fields are inconsistent")
    elif location == ChipCallableBlobLocation.STAGED_BLOB:
        if payload.inline_blob or not payload.staged_blob_token:
            raise ValueError("remote_wire: CHIP_CALLABLE staged payload fields are inconsistent")
    out = bytearray()
    _put_blob(out, payload.descriptor_bytes, MAX_CHIP_CALLABLE_DESCRIPTOR_BYTES, "CHIP_CALLABLE.descriptor_bytes")
    out.extend(struct.pack("<IQ", int(location), blob_size))
    out.extend(payload.blob_sha256)
    _put_blob(out, payload.inline_blob, MAX_FRAME_PAYLOAD_BYTES, "CHIP_CALLABLE.inline_blob")
    _put_blob(out, payload.staged_blob_token, MAX_STAGED_BLOB_TOKEN_BYTES, "CHIP_CALLABLE.staged_blob_token")
    out.extend(struct.pack("<I", 0))
    return bytes(out)


def decode_remote_chip_callable_payload(data: bytes) -> RemoteChipCallablePayload:
    reader = _Reader(data)
    descriptor_bytes = reader.blob(MAX_CHIP_CALLABLE_DESCRIPTOR_BYTES, "CHIP_CALLABLE.descriptor_bytes")
    blob_location = ChipCallableBlobLocation(reader.u32())
    blob_size = reader.u64()
    blob_sha256 = reader.raw(CALLABLE_HASH_DIGEST_BYTES, "CHIP_CALLABLE.blob_sha256")
    inline_blob = reader.blob(MAX_FRAME_PAYLOAD_BYTES, "CHIP_CALLABLE.inline_blob")
    staged_blob_token = reader.blob(MAX_STAGED_BLOB_TOKEN_BYTES, "CHIP_CALLABLE.staged_blob_token")
    if reader.u32() != 0:
        raise ValueError("remote_wire: CHIP_CALLABLE reserved field must be zero")
    reader.done("CHIP_CALLABLE payload")
    payload = RemoteChipCallablePayload(
        descriptor_bytes=descriptor_bytes,
        blob_location=blob_location,
        blob_size=blob_size,
        blob_sha256=blob_sha256,
        inline_blob=inline_blob,
        staged_blob_token=staged_blob_token,
    )
    encode_remote_chip_callable_payload(payload)
    return payload


def encode_export_buffer_result(result: ExportBufferResult) -> bytes:
    _validate_export_result_identity(result)
    _validate_access_flags(result.access_flags, "export result access_flags")
    if result.address_space not in (RemoteAddressSpace.REMOTE_WINDOW, RemoteAddressSpace.UB_LDST):
        raise ValueError("remote_wire: export result address_space is invalid")
    if result.nbytes <= 0 or result.export_id == 0:
        raise ValueError("remote_wire: export result requires non-zero nbytes and export_id")
    out = bytearray()
    out.extend(
        struct.pack(
            "<iQQIQQQQQQI",
            int(result.owner_worker_id),
            int(result.buffer_id),
            int(result.generation),
            int(result.address_space),
            int(result.offset),
            int(result.nbytes),
            int(result.export_id),
            int(result.remote_addr),
            int(result.rkey_or_token),
            int(result.ub_ldst_va),
            int(result.access_flags),
        )
    )
    _put_string(out, result.transport_profile, MAX_TRANSPORT_PROFILE_BYTES, "export result transport_profile")
    _put_blob(
        out,
        result.transport_descriptor,
        MAX_TRANSPORT_DESCRIPTOR_BYTES,
        "export result transport_descriptor",
    )
    out.extend(struct.pack("<I", 0))
    return bytes(out)


def decode_export_buffer_request(data: bytes) -> ExportBufferRequest:
    reader = _Reader(data)
    request = ExportBufferRequest(
        owner_worker_id=reader.i32(),
        buffer_id=reader.u64(),
        generation=reader.u64(),
        offset=reader.u64(),
        nbytes=reader.u64(),
        access_flags=reader.u32(),
        transport_profile=reader.string(MAX_TRANSPORT_PROFILE_BYTES, "EXPORT_BUFFER.transport_profile"),
    )
    if reader.u32() != 0:
        raise ValueError("remote_wire: EXPORT_BUFFER reserved field must be zero")
    reader.done("EXPORT_BUFFER")
    if request.owner_worker_id < 0 or request.buffer_id == 0 or request.generation == 0:
        raise ValueError("remote_wire: EXPORT_BUFFER requires live owner buffer identity")
    if request.nbytes <= 0:
        raise ValueError("remote_wire: EXPORT_BUFFER nbytes must be non-zero")
    _validate_access_flags(request.access_flags, "EXPORT_BUFFER access_flags")
    return request


def decode_export_buffer_result(data: bytes) -> ExportBufferResult:
    reader = _Reader(data)
    result = ExportBufferResult(
        owner_worker_id=reader.i32(),
        buffer_id=reader.u64(),
        generation=reader.u64(),
        address_space=RemoteAddressSpace(reader.u32()),
        offset=reader.u64(),
        nbytes=reader.u64(),
        export_id=reader.u64(),
        remote_addr=reader.u64(),
        rkey_or_token=reader.u64(),
        ub_ldst_va=reader.u64(),
        access_flags=reader.u32(),
        transport_profile=reader.string(MAX_TRANSPORT_PROFILE_BYTES, "export result transport_profile"),
        transport_descriptor=reader.blob(MAX_TRANSPORT_DESCRIPTOR_BYTES, "export result transport_descriptor"),
    )
    if reader.u32() != 0:
        raise ValueError("remote_wire: export result reserved field must be zero")
    reader.done("export result")
    _validate_export_result_identity(result)
    _validate_access_flags(result.access_flags, "export result access_flags")
    if result.address_space not in (RemoteAddressSpace.REMOTE_WINDOW, RemoteAddressSpace.UB_LDST):
        raise ValueError("remote_wire: export result address_space is invalid")
    if result.nbytes <= 0 or result.export_id == 0:
        raise ValueError("remote_wire: export result requires non-zero nbytes and export_id")
    return result


def decode_import_buffer_request(data: bytes) -> ImportBufferRequest:
    reader = _Reader(data)
    importer_worker_id = reader.i32()
    requested_access_flags = reader.u32()
    export_start = reader.offset
    if len(data) < export_start + 4:
        raise ValueError("remote_wire: IMPORT_BUFFER payload is truncated")
    export_desc = decode_export_buffer_result(data[export_start:-4])
    reader.offset = len(data) - 4
    if reader.u32() != 0:
        raise ValueError("remote_wire: IMPORT_BUFFER reserved field must be zero")
    reader.done("IMPORT_BUFFER")
    if importer_worker_id < 0:
        raise ValueError("remote_wire: IMPORT_BUFFER importer worker must be non-negative")
    _validate_access_flags(requested_access_flags, "IMPORT_BUFFER requested_access_flags")
    if requested_access_flags & ~export_desc.access_flags:
        raise ValueError("remote_wire: IMPORT_BUFFER requested access is not a subset of export access")
    return ImportBufferRequest(importer_worker_id, requested_access_flags, export_desc)


def encode_import_buffer_result(result: ImportBufferResult) -> bytes:
    _validate_import_result_identity(result)
    _validate_access_flags(result.access_flags, "import result access_flags")
    if result.address_space not in (RemoteAddressSpace.REMOTE_WINDOW, RemoteAddressSpace.UB_LDST):
        raise ValueError("remote_wire: import result address_space is invalid")
    if result.import_id == 0 or result.nbytes <= 0:
        raise ValueError("remote_wire: import result requires non-zero import_id and nbytes")
    out = bytearray()
    out.extend(
        struct.pack(
            "<iiQQQIQQQQQI",
            int(result.importer_worker_id),
            int(result.owner_worker_id),
            int(result.buffer_id),
            int(result.generation),
            int(result.import_id),
            int(result.address_space),
            int(result.offset),
            int(result.nbytes),
            int(result.remote_addr),
            int(result.rkey_or_token),
            int(result.ub_ldst_va),
            int(result.access_flags),
        )
    )
    _put_string(out, result.transport_profile, MAX_TRANSPORT_PROFILE_BYTES, "import result transport_profile")
    _put_blob(out, result.import_descriptor, MAX_TRANSPORT_DESCRIPTOR_BYTES, "import result import_descriptor")
    out.extend(struct.pack("<I", 0))
    return bytes(out)


def decode_release_import_request(data: bytes) -> ReleaseImportRequest:
    reader = _Reader(data)
    request = ReleaseImportRequest(
        importer_worker_id=reader.i32(),
        owner_worker_id=reader.i32(),
        buffer_id=reader.u64(),
        generation=reader.u64(),
        import_id=reader.u64(),
    )
    if reader.u32() != 0:
        raise ValueError("remote_wire: RELEASE_IMPORT reserved field must be zero")
    reader.done("RELEASE_IMPORT")
    if (
        request.importer_worker_id < 0
        or request.owner_worker_id < 0
        or request.buffer_id == 0
        or request.generation == 0
        or request.import_id == 0
    ):
        raise ValueError("remote_wire: RELEASE_IMPORT requires live importer and owner identity")
    return request


def _control_reply_header(
    sequence: int,
    control_name: ControlName,
    control_version: int,
    error_code: int,
    error_message: str,
    result_size: int,
) -> bytes:
    msg = error_message.encode("utf-8")
    if len(msg) > MAX_ERROR_BYTES:
        raise ValueError("remote_wire: control reply error message too long")
    if result_size > MAX_FRAME_PAYLOAD_BYTES:
        raise ValueError("remote_wire: control reply result too large")
    return (
        struct.pack("<QIIiI", int(sequence), int(control_name), int(control_version), int(error_code), len(msg))
        + msg
        + struct.pack("<I", result_size)
    )


def encode_control_reply(
    sequence: int,
    control_name: ControlName,
    control_version: int,
    error_code: int,
    error_message: str,
    result_bytes: bytes = b"",
) -> bytes:
    prefix = _control_reply_header(
        sequence, control_name, control_version, error_code, error_message, len(result_bytes)
    )
    return prefix + result_bytes


def stage_read_reply_prefix(header: FrameHeader, name: ControlName, size: int) -> bytes:
    """SLR3 headers preceding a successful stage readback."""
    reply = _control_reply_header(header.sequence, name, 1, 0, "", size)
    return _frame_header(header, len(reply) + size) + reply
