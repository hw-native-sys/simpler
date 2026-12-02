# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run application Python compute callables on a host SUB rank."""

from collections.abc import Callable
from dataclasses import dataclass

from .buffer import (
    HOST_CPU,
    AddressSpace,
    BackendKind,
    ImportContext,
    ImportRegistry,
    MappedArg,
    MappedArgs,
    TensorTransfer,
)
from .remote_l3_protocol import (
    HELLO_FEATURE_REMOTE_SUB,
    MAX_ERROR_BYTES,
    PROTOCOL_VERSION,
    ControlName,
    FrameHeader,
    FrameType,
    HelloPayload,
    ReadyState,
    RemoteRegistryTarget,
    decode_control,
    decode_task_payload,
    encode_completion,
    encode_control_reply,
    encode_hello,
)
from .remote_l3_session import _prepare_register_callable


@dataclass
class _Registration:
    fn: Callable[[MappedArgs], object]
    references: int = 1


class MpiSubExecutor:
    def __init__(self):
        self._registrations: dict[bytes, _Registration] = {}

    def close(self):
        self._registrations.clear()

    def _control(self, name, payload):
        if name == ControlName.REGISTER_SUB_CALLABLE:
            digest = payload[:32]
            actual, _kind, target, fn = _prepare_register_callable(payload[32:], {})
            if target != RemoteRegistryTarget.REMOTE_TASK_DISPATCHER or actual != digest:
                raise ValueError("SUB registration requires a matching Python callable digest")
            existing = self._registrations.get(digest)
            if existing is None:
                self._registrations[digest] = _Registration(fn)
            else:
                existing.references += 1
        elif name == ControlName.UNREGISTER_SUB_CALLABLE:
            if len(payload) != 32 or payload not in self._registrations:
                raise KeyError("SUB callable digest is not registered")
            existing = self._registrations[payload]
            existing.references -= 1
            if not existing.references:
                del self._registrations[payload]
        else:
            raise ValueError(f"unsupported SUB control {name.name}")

    def _task(self, payload):
        task = decode_task_payload(payload)
        record = self._registrations.get(task.callable_digest)
        if record is None:
            raise KeyError(f"SUB callable {task.callable_digest.hex()} is not registered")
        args = task.args
        if (
            args.inline_payload
            or args.domain_contexts
            or args.ccu_bindings
            or any(ref.present for ref in args.remote_desc)
        ):
            raise ValueError("SUB accepts named host tensors and ordinary scalars")
        registry = ImportRegistry(ImportContext(deployment=HOST_CPU))
        try:
            tensors = []
            for t, transfer in zip(args.tensors, args.transfers, strict=True):
                if (
                    transfer == TensorTransfer.MAP
                    or t.buffer.address_space != AddressSpace.HOST
                    or t.buffer.backend_kind not in (BackendKind.POSIX_SHM, BackendKind.NAMED_SHM_SLICE)
                ):
                    raise ValueError("SUB requires colocated named HOST backing")
                tensors.append(MappedArg(registry.materialize(t.buffer), t.byte_offset, t.shapes, t.strides, t.dtype))
            record.fn(MappedArgs(tensors, args.scalars))
        finally:
            registry.close()

    def serve(self, channel, manifest):
        session = manifest["session_id"]
        route = manifest["worker_id"]

        def reply(kind, seq, payload):
            channel.send_frame(FrameHeader(kind, session, route, seq), payload)

        hello = HelloPayload(
            session, route, PROTOCOL_VERSION, manifest["comm_profile"], HELLO_FEATURE_REMOTE_SUB, ReadyState.READY
        )
        reply(FrameType.HELLO, 0, encode_hello(hello))
        while True:
            frame = channel.receive_frame()
            header = frame.header
            if header.session_id != session or header.worker_id != route:
                raise ValueError("SUB session or route mismatch")
            if header.frame_type == FrameType.SHUTDOWN:
                return
            if header.frame_type == FrameType.CONTROL:
                control = decode_control(frame.payload)
                try:
                    if control.control_version != 1:
                        raise ValueError("unsupported SUB control version")
                    self._control(control.control_name, control.command_bytes)
                    error = ""
                except Exception as exc:
                    error = _error_message(exc)
                result = encode_control_reply(
                    header.sequence, control.control_name, control.control_version, bool(error), error, b""
                )
                reply(FrameType.CONTROL_REPLY, header.sequence, result)
            elif header.frame_type == FrameType.TASK:
                try:
                    self._task(frame.payload)
                    error = ""
                except Exception as exc:
                    error = _error_message(exc)
                reply(FrameType.COMPLETION, header.sequence, encode_completion(header.sequence, bool(error), error))
            else:
                raise ValueError(f"unexpected SUB frame {header.frame_type.name}")


def _error_message(exc: Exception) -> str:
    return f"sub_worker: {type(exc).__name__}: {exc}".encode("utf-8", errors="replace")[:MAX_ERROR_BYTES].decode(
        "utf-8", errors="ignore"
    )
