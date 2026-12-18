# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""MPI L3 group runner driven by one rank-0 named shared-memory mailbox."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import signal
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

from ._parent_cancel import SessionCancellation
from ._runtime_env import unpack_runtime_env
from .global_comm_domain import (
    GlobalDomainCommand,
    GlobalDomainPhase,
    GlobalDomainReleaseCommand,
    decode_descriptor_table,
    encode_descriptor_table,
    validate_descriptor_table,
)
from .mpi_group_mailbox import (
    MailboxGroupState,
    MailboxOpcode,
    MailboxRequest,
    MailboxRequestState,
    MailboxTarget,
    MpiGroupMailbox,
    MpiRankError,
    _bounded_rank_error,
    open_rank_mailbox,
)
from .remote_l3_protocol import (
    CallableKind,
    FrameHeader,
    FrameType,
    decode_frame,
    encode_frame,
)
from .remote_l3_session import (
    _format_remote_error,
    _install_manifest_dispatcher_registry,
    _install_manifest_inner_registry,
    _run_command_loop,
    _startup_deadline,
)
from .startup_artifacts import read_startup_artifacts
from .startup_preparation import (
    NodeStartupContext,
    _install_node_artifacts,
    _invoke_node_hook,
    _StartupStages,
    _validate_node_hook_completion,
)
from .worker import Worker

# Upper bound on one rank-0 park on the request word. An L4 publish wakes the
# wait immediately; the bound only caps how long a lost wake or an untracked
# state change can defer the next predicate re-check.
_REQUEST_WAIT_CHUNK_S = 1.0


class MpiGlobalDomainExchange:
    """Run Global CommDomain collectives on the dispatcher thread."""

    def __init__(self, comm: Any, *, group_worker_ids: tuple[int, ...], timeout_s: float) -> None:
        self._comm = comm
        self._rank = int(comm.Get_rank())
        self._group_worker_ids = tuple(int(worker_id) for worker_id in group_worker_ids)
        self._group_worker_id_set = set(self._group_worker_ids)
        self._timeout_s = float(timeout_s)
        if not (self._timeout_s > 0 and math.isfinite(self._timeout_s)):
            raise ValueError("MPI Global CommDomain timeout must be a positive finite number")

    def _allgather(self, payload: Any, *, operation: str, on_timeout) -> list[Any]:
        # mpi4py exposes non-blocking collectives only in the buffer-based
        # uppercase form, so the pickle-based allgather blocks. A helper
        # thread carries the blocking call while this thread owns the
        # timeout; Abort() tears the whole MPI job down, which is also what
        # unsticks a peer rank wedged inside the collective.
        result: list[list[Any]] = []
        failure: list[BaseException] = []
        done = threading.Event()

        def _gather() -> None:
            try:
                result.append(self._comm.allgather(payload))
            except BaseException as exc:  # noqa: BLE001
                failure.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=_gather, daemon=True, name=f"mpi-global-domain-{operation}")
        thread.start()
        if not done.wait(self._timeout_s):
            on_timeout()
            try:
                self._comm.Abort(1)
            except BaseException as exc:  # noqa: BLE001
                raise TimeoutError(f"MPI Global CommDomain {operation} timed out") from exc
            raise TimeoutError(f"MPI Global CommDomain {operation} timed out")
        if failure:
            raise failure[0]
        return list(result[0])

    def prepare_import(self, command: GlobalDomainCommand, inner_worker: Worker, worker_id: int) -> bytes | None:
        if command.phase is not GlobalDomainPhase.PREPARE_EXPORT:
            return None
        if {int(member.node_worker_id) for member in command.members} != self._group_worker_id_set:
            return None

        ok = True
        error_message = ""
        local_payload = b""
        release_command = GlobalDomainReleaseCommand(command.domain_id, command.generation)

        def release_local() -> None:
            inner_worker._release_global_domain_node(  # noqa: SLF001
                release_command,
                suppress_errors=True,
                unmap_only=True,
            )

        try:
            descriptors = inner_worker._prepare_global_domain_node(command, int(worker_id))  # noqa: SLF001
            local_payload = encode_descriptor_table(descriptors)
        except BaseException as exc:  # noqa: BLE001
            release_local()
            ok = False
            error_message = _format_remote_error(
                f"mpi global domain prepare rank={self._rank} worker_id={worker_id}",
                exc,
            )

        try:
            gathered = self._allgather(
                (self._rank, ok, error_message, local_payload),
                operation="prepare",
                on_timeout=release_local,
            )
        except BaseException:
            release_local()
            raise
        errors = [(rank, message) for rank, rank_ok, message, _payload in gathered if not rank_ok]
        if errors:
            if ok:
                release_local()
            rank, message = errors[0]
            raise RuntimeError(f"MPI Global CommDomain prepare failed on rank {rank}: {message}")

        try:
            descriptor_by_rank = {}
            for _rank, _ok, _message, payload in sorted(gathered, key=lambda item: int(item[0])):
                for descriptor in decode_descriptor_table(bytes(payload)):
                    if descriptor.domain_rank in descriptor_by_rank:
                        raise RuntimeError("MPI Global CommDomain exchange returned a duplicate domain rank")
                    descriptor_by_rank[descriptor.domain_rank] = descriptor
            descriptors = tuple(descriptor_by_rank[rank] for rank in range(len(command.members)))
            validate_descriptor_table(descriptors, rank_count=len(command.members), profile=command.profile)
        except BaseException:
            release_local()
            raise

        import_command = GlobalDomainCommand(
            phase=GlobalDomainPhase.IMPORT,
            domain_id=command.domain_id,
            generation=command.generation,
            name=command.name,
            profile=command.profile,
            window_size=command.window_size,
            members=command.members,
            buffers=command.buffers,
            descriptors=descriptors,
            owner_instance_id=command.owner_instance_id,
            retain_after_run=command.retain_after_run,
        )
        import_ok = True
        import_error = ""
        try:
            inner_worker._import_global_domain_node(import_command, int(worker_id))  # noqa: SLF001
        except BaseException as exc:  # noqa: BLE001
            release_local()
            import_ok = False
            import_error = _format_remote_error(
                f"mpi global domain import rank={self._rank} worker_id={worker_id}",
                exc,
            )

        try:
            statuses = self._allgather(
                (self._rank, import_ok, import_error),
                operation="import",
                on_timeout=release_local,
            )
        except BaseException:
            release_local()
            raise
        import_errors = [(rank, message) for rank, rank_ok, message in statuses if not rank_ok]
        if import_errors:
            release_local()
            rank, message = import_errors[0]
            raise RuntimeError(f"MPI Global CommDomain import failed on rank {rank}: {message}")
        return encode_descriptor_table(descriptors)


@dataclass
class _DomainRequest:
    exchange: MpiGlobalDomainExchange
    command: GlobalDomainCommand
    inner_worker: Worker
    worker_id: int
    done: threading.Event
    result: bytes | None = None
    error: BaseException | None = None

    def execute(self) -> None:
        try:
            self.result = self.exchange.prepare_import(self.command, self.inner_worker, self.worker_id)
        except BaseException as exc:  # noqa: BLE001
            self.error = exc
        finally:
            self.done.set()


class _DomainBridge:
    def __init__(self, events: queue.Queue[tuple[str, Any]], exchange: MpiGlobalDomainExchange) -> None:
        self._events = events
        self._exchange = exchange

    def prepare_import(self, command: GlobalDomainCommand, inner_worker: Worker, worker_id: int) -> bytes | None:
        request = _DomainRequest(
            self._exchange,
            command,
            inner_worker,
            int(worker_id),
            threading.Event(),
        )
        self._events.put(("domain", request))
        request.done.wait()
        if request.error is not None:
            raise request.error
        return request.result


class _InMemoryCommandConnection:
    """Socket-shaped blocking stream backed by queues, with no OS socket."""

    def __init__(self) -> None:
        self._incoming: queue.Queue[bytes] = queue.Queue()
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._recv_buffer = bytearray()

    @property
    def events(self) -> queue.Queue[tuple[str, Any]]:
        return self._events

    def recv(self, nbytes: int) -> bytes:
        while not self._recv_buffer:
            self._recv_buffer.extend(self._incoming.get())
        count = min(int(nbytes), len(self._recv_buffer))
        data = bytes(self._recv_buffer[:count])
        del self._recv_buffer[:count]
        return data

    def sendall(self, data: bytes) -> None:
        self._events.put(("reply", bytes(data)))

    def feed(self, frame: bytes) -> None:
        self._incoming.put(bytes(frame))

    def next_reply(self, timeout: float | None = None) -> bytes:
        while True:
            kind, value = self._events.get(timeout=timeout)
            if kind == "domain":
                value.execute()
                continue
            if kind == "processor_error":
                error_type, message = value
                raise RuntimeError(f"{error_type}: {message}")
            if kind != "reply":
                raise RuntimeError(f"MPI command processor emitted unknown event {kind!r}")
            return bytes(value)

    def exchange(self, frame: bytes) -> bytes:
        self.feed(frame)
        return self.next_reply()


def _manifest_startup_deadline(manifest: dict[str, Any], started: float) -> float:
    deadline = _startup_deadline(manifest)
    if "startup_deadline_monotonic" not in manifest:
        deadline -= time.monotonic() - started
    return deadline


def _load_group_manifest_from_rank0(comm: Any, manifest_path: str) -> dict[str, Any]:
    rank = int(comm.Get_rank())
    started = time.monotonic()
    budget = None
    if rank == 0:
        try:
            with open(manifest_path, encoding="utf-8") as f:
                group = json.load(f)
            manifests = group.get("rank_manifests", [])
            if manifests:
                deadline = min(_manifest_startup_deadline(item, started) for item in manifests)
                budget = _StartupStages(comm, rank, deadline)
                budget.stage = "artifact broadcast"
            group["startup_artifacts"] = read_startup_artifacts(group.get("startup_artifacts", []))
            payload = (True, group)
        except BaseException as exc:  # noqa: BLE001
            payload = (False, f"{type(exc).__name__}: {exc}")
    else:
        payload = None
    try:
        ok, value = comm.bcast(payload, root=0)
    finally:
        if budget is not None:
            budget.close()
    if not ok:
        raise RuntimeError(f"MPI L3 rank0 failed to read group manifest {manifest_path!r}: {value}")
    if not isinstance(value, dict):
        raise ValueError("MPI L3 group manifest broadcast returned a non-object payload")
    manifests = value.get("rank_manifests", [])
    if isinstance(manifests, list) and 0 <= rank < len(manifests):
        manifest = manifests[rank]
        manifest["startup_deadline_monotonic"] = _manifest_startup_deadline(manifest, started)
    return value


def _rewrite_frame_identity(
    frame_bytes: bytes,
    manifest: dict[str, Any],
    *,
    sequence: int | None = None,
) -> bytes:
    frame = decode_frame(frame_bytes)
    header = FrameHeader(
        frame_type=frame.header.frame_type,
        session_id=int(manifest["session_id"]),
        worker_id=int(manifest["worker_id"]),
        sequence=frame.header.sequence if sequence is None else int(sequence),
        flags=frame.header.flags,
    )
    return encode_frame(header, frame.payload)


def _reply_error(reply_bytes: bytes) -> tuple[str, str] | None:
    frame = decode_frame(reply_bytes)
    if frame.header.frame_type is FrameType.COMPLETION:
        if len(frame.payload) < 16:
            return ("ProtocolError", "truncated completion reply")
        _sequence, error_code, message_bytes = struct.unpack_from("<QiI", frame.payload)
        offset = 16
    elif frame.header.frame_type is FrameType.CONTROL_REPLY:
        if len(frame.payload) < 24:
            return ("ProtocolError", "truncated control reply")
        _sequence, _control, _version, error_code, message_bytes = struct.unpack_from("<QIIiI", frame.payload)
        offset = 24
    else:
        return None
    if message_bytes > len(frame.payload) - offset:
        return ("ProtocolError", "reply error message is truncated")
    if error_code == 0:
        return None
    message = frame.payload[offset : offset + message_bytes].decode("utf-8", errors="replace")
    return ("RemoteOperationError", message)


def _payload_for_rank(request: MailboxRequest, rank: int) -> bytes | None:
    if request.target is MailboxTarget.GROUP:
        return request.payloads[0]
    if request.target is MailboxTarget.RANK:
        return request.payloads[0] if rank == request.target_rank else None
    if request.target is MailboxTarget.PER_RANK:
        return request.payloads[rank]
    raise ValueError(f"unsupported MPI mailbox target {request.target}")


def _shutdown_frame(manifest: dict[str, Any]) -> bytes:
    return encode_frame(
        FrameHeader(
            frame_type=FrameType.SHUTDOWN,
            session_id=int(manifest["session_id"]),
            worker_id=int(manifest["worker_id"]),
            sequence=0,
        ),
        b"",
    )


def _select_mailbox_replies(
    request: MailboxRequest,
    gathered: list[tuple[int, bool, bytes, MpiRankError | None]],
    worker_ids: tuple[int, ...],
) -> tuple[bytes, ...]:
    def _for_request(reply: bytes, request_frame: bytes) -> bytes:
        if not reply:
            return b""
        decoded_reply = decode_frame(reply)
        decoded_request = decode_frame(request_frame)
        reply_payload = bytearray(decoded_reply.payload)
        if decoded_reply.header.frame_type in (FrameType.COMPLETION, FrameType.CONTROL_REPLY):
            if len(reply_payload) < 8:
                raise RuntimeError("MPI rank reply is truncated before its sequence field")
            struct.pack_into("<Q", reply_payload, 0, decoded_request.header.sequence)
        return encode_frame(
            FrameHeader(
                frame_type=decoded_reply.header.frame_type,
                session_id=decoded_request.header.session_id,
                worker_id=decoded_request.header.worker_id,
                sequence=decoded_request.header.sequence,
                flags=decoded_reply.header.flags,
            ),
            bytes(reply_payload),
        )

    replies_by_rank = {int(result_rank): bytes(reply) for result_rank, executed, reply, _error in gathered if executed}
    if request.target is MailboxTarget.GROUP and request.payloads and request.payloads[0]:
        requested_worker_id = int(decode_frame(request.payloads[0]).header.worker_id)
        if requested_worker_id in worker_ids:
            requested_rank = worker_ids.index(requested_worker_id)
            return (_for_request(replies_by_rank.get(requested_rank, b""), request.payloads[0]),)
    if request.target is MailboxTarget.RANK:
        return (_for_request(replies_by_rank.get(request.target_rank, b""), request.payloads[0]),)
    if request.target is MailboxTarget.PER_RANK:
        return tuple(
            _for_request(replies_by_rank.get(reply_rank, b""), request.payloads[reply_rank])
            for reply_rank in range(len(request.payloads))
        )
    return tuple(replies_by_rank[reply_rank] for reply_rank in sorted(replies_by_rank)) or (b"",)


def _group_reply_errors(gathered, origin):
    errors = [error for _, _, _, error in gathered if error is not None]
    terminal = bool(errors)
    for rank, executed, reply, _ in gathered:
        if executed and reply:
            decoded = _reply_error(reply)
            if decoded is not None:
                errors.append(MpiRankError(int(rank), *decoded))
    if origin is not None:
        errors = [origin, *(error for error in errors if _bounded_rank_error(error) != origin)]
    return tuple(errors), terminal


_GROUP_TASK_PROTOCOL = "mpi-group-task/done-decision/1"
_GROUP_DONE_TAG = 1
_GROUP_DECISION_TAG = 2


def _group_signal(message, sequence):
    received, failed = message
    if received != sequence:
        raise RuntimeError(f"MPI group expected sequence {sequence}, received {received}")
    return failed


def _coordinate_group_task(comm, sequence, poll_local, cancel_local, mailbox):
    """Notify running peers on first failure and collect their actual terminal replies."""
    peers = {p: comm.irecv(source=p, tag=_GROUP_DONE_TAG) for p in range(1, comm.Get_size())}
    decision = None
    origin = None
    while True:
        # Until the cancellation decision, progress the parent mailbox, MPI and
        # the processor queue together. None of them can wake a wait on another.
        local = poll_local(block=decision is not None and not peers)
        if local is not None and local[2] is not None and origin is None:
            origin = local[2]
            mailbox.publish_first_error(sequence, origin)
        for peer, receive in list(peers.items()):
            if decision is not None and local is not None and (origin is not None or len(peers) == 1):
                ready, message = True, receive.wait()
            else:
                ready, message = receive.test()
            if ready:
                failure = _group_signal(message, sequence)
                if failure is not None and origin is None:
                    origin = failure
                    mailbox.publish_first_error(sequence, origin)
                del peers[peer]
        cancel = origin is not None or mailbox.cancel_requested(sequence)
        done = local is not None and not peers
        if decision is None and (cancel or done):
            decision = [
                comm.isend((sequence, cancel), dest=p, tag=_GROUP_DECISION_TAG) for p in range(1, comm.Get_size())
            ]
            if cancel and local is None:
                cancel_local()
        if done:
            assert decision is not None
            for send in decision:
                send.wait()
            return local[0], local[1], origin


def _group_task_reply(comm, rank, request, payload, manifest, connection, cancellation, mailbox, command_sequence):
    """Keep MPI progress on the dispatch thread while the processor runs the local graph."""
    sequence = request.sequence_id
    result = (b"", None, None) if payload is None else None
    if payload is not None:
        try:
            connection.feed(_rewrite_frame_identity(payload, manifest, sequence=command_sequence))
        except Exception as exc:  # noqa: BLE001 -- all ranks must reach the terminal gather.
            failure = _bounded_rank_error(MpiRankError(rank, type(exc).__name__, str(exc)))
            result = b"", failure, failure

    def poll_local(*, block=False):
        nonlocal result
        # Only the dispatcher consumes this queue. A producer racing the
        # empty check is picked up on the next MPI progress iteration.
        if result is None and (block or not connection.events.empty()):
            try:
                reply = connection.next_reply(timeout=None if block else 0)
                decoded = _reply_error(reply)
                failure = _bounded_rank_error(MpiRankError(rank, *decoded)) if decoded is not None else None
                result = reply, None, failure
            except queue.Empty:
                pass
            except Exception as exc:  # noqa: BLE001 -- report malformed replies as well as processor errors.
                failure = _bounded_rank_error(MpiRankError(rank, type(exc).__name__, str(exc)))
                result = b"", failure, failure
        return result

    def cancel_local():
        cancellation.request(command_sequence)

    if rank == 0:
        return _coordinate_group_task(comm, sequence, poll_local, cancel_local, mailbox)
    decision = comm.irecv(source=0, tag=_GROUP_DECISION_TAG)
    while (local := poll_local(block=decision is None)) is None:
        if decision is not None:
            ready, message = decision.test()
            if ready:
                decision = None
                if _group_signal(message, sequence):
                    cancel_local()
    reply, error, failure = local
    comm.send((sequence, failure), dest=0, tag=_GROUP_DONE_TAG)
    if decision is not None:
        _group_signal(decision.wait(), sequence)
    return reply, error, None


def _run_group_session(  # noqa: PLR0912, PLR0915 -- startup, ordered dispatch, gather, and teardown stay linear
    *,
    dispatch_comm: Any,
    domain_comm: Any,
    group_manifest: dict[str, Any],
    manifest: dict[str, Any],
) -> int:
    rank = int(dispatch_comm.Get_rank())
    worker_ids = tuple(int(value) for value in group_manifest["worker_ids"])
    startup_deadline = _startup_deadline(manifest)
    stages = _StartupStages(dispatch_comm, rank, startup_deadline)
    mailbox: MpiGroupMailbox | None = None
    inner_worker: Worker | None = None
    connection = _InMemoryCommandConnection()
    cancellation = SessionCancellation()
    processor_thread: threading.Thread | None = None
    hook_state = None
    startup_error = ""

    def _artifacts():
        nonlocal inner_worker
        inner_worker = Worker(
            level=3,
            platform=str(manifest["platform"]),
            runtime=str(manifest.get("runtime", "tensormap_and_ringbuffer")),
            device_ids=tuple(int(value) for value in manifest.get("device_ids", ())),
            num_sub_workers=int(manifest.get("num_sub_workers", 0)),
            heap_ring_size=int(manifest["heap_ring_size"]) if manifest.get("heap_ring_size") is not None else None,
        )
        inner_worker._topology_worker_id = int(manifest["worker_id"])
        return _install_node_artifacts(group_manifest.get("startup_artifacts", []))

    def _registry():
        assert inner_worker is not None
        dispatch_registry = _install_manifest_dispatcher_registry(manifest)
        inner_handles = _install_manifest_inner_registry(manifest, inner_worker)
        return dispatch_registry, inner_handles

    def _initialize() -> None:
        nonlocal processor_thread
        assert inner_worker is not None
        worker = inner_worker
        worker.init(runtime_env=unpack_runtime_env(manifest.get("runtime_env")), _startup_deadline=startup_deadline)
        exchange = MpiGlobalDomainExchange(
            domain_comm,
            group_worker_ids=worker_ids,
            timeout_s=float(manifest["session_timeout_s"]),
        )
        bridge = _DomainBridge(connection.events, exchange)

        def _processor() -> None:
            try:
                _run_command_loop(
                    connection,  # type: ignore[arg-type]
                    manifest,
                    worker,
                    inner_handles,
                    dispatch_registry,
                    bridge.prepare_import,
                    getattr(hook_state, "task_completed", None),
                    cancellation=cancellation,
                )
            except BaseException as exc:  # noqa: BLE001
                connection.events.put(("processor_error", (type(exc).__name__, str(exc))))

        processor_thread = threading.Thread(target=_processor, name=f"simpler-mpi-command-rank-{rank}")
        processor_thread.start()
        hello = decode_frame(connection.next_reply())
        if hello.header.frame_type is not FrameType.HELLO:
            raise RuntimeError("MPI command processor did not publish HELLO")

    def _cleanup() -> bool:
        errors = []
        if processor_thread is not None:
            try:
                if processor_thread.is_alive():
                    connection.feed(_shutdown_frame(manifest))
                processor_thread.join(timeout=5.0)
            except BaseException as exc:  # noqa: BLE001 -- subsequent resources must still be closed.
                errors.append(exc)
            if processor_thread.is_alive():
                print(
                    f"MPI rank {rank} cleanup: command processor did not drain; "
                    "exiting rank while retaining live worker and hook state",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(124)
        for closeable in (inner_worker, hook_state, mailbox):
            if closeable is not None:
                try:
                    closeable.close()
                except BaseException as exc:  # noqa: BLE001 -- cleanup must preserve the original startup failure.
                    errors.append(exc)
                    if closeable is inner_worker:
                        # CLOSED rejects admission but does not prove teardown:
                        # failed close retains live fences, children and buffers.
                        # Hook-owned storage cannot be released without a drain
                        # proof; fail-stop keeps it alive until process exit.
                        try:
                            inventory = getattr(inner_worker, "_has_live_resources", None)
                            drained = (
                                callable(inventory)
                                and not inventory()
                                and not getattr(inner_worker, "_accepted_run_handles", ())
                                and not getattr(inner_worker, "_abandoned_run_handles", ())
                                and not getattr(inner_worker, "_active_ops", 0)
                            )
                        except BaseException:  # noqa: BLE001 -- an interrupted proof is not a drain proof.
                            drained = False
                        if not drained:
                            print(_format_remote_error(f"MPI rank {rank} cleanup", exc), file=sys.stderr)
                            print(
                                f"MPI rank {rank} cleanup: worker teardown is unconfirmed; "
                                "exiting rank while retaining live hook state",
                                file=sys.stderr,
                                flush=True,
                            )
                            os._exit(124)
        for error in errors:
            print(_format_remote_error(f"MPI rank {rank} cleanup", error), file=sys.stderr)
        return not errors

    def _cleanup_startup() -> bool:
        stages.close()
        cleanup = _StartupStages(dispatch_comm, rank, time.monotonic() + float(manifest["session_timeout_s"]))
        cleanup.stage = "cleanup"
        try:
            return _cleanup()
        finally:
            cleanup.close()

    try:
        artifact_roots = stages.run("artifacts", _artifacts, protocol=_GROUP_TASK_PROTOCOL)
        assert artifact_roots is not None
        artifact_context = f" artifacts [{', '.join(artifact_roots)}]" if artifact_roots else ""
        registries = stages.run("registry", _registry, error_context=artifact_context)
        assert registries is not None
        dispatch_registry, inner_handles = registries
        assert inner_worker is not None
        hook_description = manifest.get("startup_hook")
        context = NodeStartupContext(
            rank=rank,
            artifact_roots=artifact_roots,
            inner_worker=inner_worker,
            chip_handles={
                digest.hex(): handle
                for (kind, digest), handle in inner_handles.items()
                if kind == CallableKind.CHIP_CALLABLE
            },
            parameters={},
        )

        def _prepare() -> None:
            nonlocal hook_state
            hook_state = _invoke_node_hook(hook_description, context)
            _validate_node_hook_completion(hook_state)

        stages.run("hook", _prepare, error_context=artifact_context)
        stages.run("init", _initialize, error_context=artifact_context)
    except BaseException as exc:  # noqa: BLE001
        startup_error = _format_remote_error(f"MPI rank {rank} startup", exc)

    mailbox_ready = True
    mailbox_error = ""
    if rank == 0:
        try:
            mailbox = open_rank_mailbox(group_manifest["mailbox"], rank=rank)
            assert mailbox is not None
            if startup_error:
                mailbox_error = startup_error
                mailbox.mark_terminal(mailbox_error)
                mailbox_ready = False
            else:
                mailbox.publish_ready()
        except BaseException as exc:  # noqa: BLE001
            mailbox_ready = False
            mailbox_error = _format_remote_error("MPI rank 0 mailbox startup", exc)
            if mailbox is not None:
                mailbox.mark_terminal(mailbox_error)
    try:
        mailbox_ready, mailbox_error = dispatch_comm.bcast((mailbox_ready, mailbox_error), root=0)
    except BaseException:
        _cleanup_startup()
        raise
    if not mailbox_ready:
        _cleanup_startup()
        return 1
    stages.close()

    last_sequence_id = 0
    local_command_sequence = 0
    session_timeout_s = float(manifest["session_timeout_s"])
    exit_code = 0
    try:
        while True:
            if rank == 0:
                assert mailbox is not None
                request_wait_deadline = time.monotonic() + session_timeout_s
                while True:
                    request_state = mailbox.request_state
                    if request_state in (
                        MailboxRequestState.REQUEST_READY,
                        MailboxRequestState.SHUTDOWN_READY,
                    ):
                        break
                    if mailbox.group_state is MailboxGroupState.TERMINAL:
                        break
                    now = time.monotonic()
                    if request_state is MailboxRequestState.IDLE:
                        request_wait_deadline = now + session_timeout_s
                    elif now >= request_wait_deadline:
                        mailbox.mark_terminal(f"MPI group mailbox request lane stalled in state {request_state.name}")
                        break
                    mailbox.wait_request_state(
                        request_state,
                        timeout_s=min(_REQUEST_WAIT_CHUNK_S, max(request_wait_deadline - now, 0.0)),
                    )
                if mailbox.group_state is MailboxGroupState.TERMINAL:
                    request = None
                else:
                    try:
                        request = mailbox.accept_request(last_sequence_id=last_sequence_id)
                        last_sequence_id = request.sequence_id
                    except Exception as exc:
                        mailbox.mark_terminal(_format_remote_error("MPI rank 0 mailbox request", exc))
                        request = None
            else:
                request = None
            request = dispatch_comm.bcast(request, root=0)
            if request is None:
                exit_code = 1
                break

            local_reply = b""
            local_error: MpiRankError | None = None
            payload = None
            origin = None
            try:
                payload = _payload_for_rank(request, rank)
                if request.opcode is MailboxOpcode.PING:
                    local_reply = b""
                elif request.opcode is MailboxOpcode.SHUTDOWN:
                    assert payload is not None
                    connection.feed(_rewrite_frame_identity(payload, manifest))
                elif request.opcode is MailboxOpcode.TASK:
                    if payload is not None:
                        local_command_sequence += 1
                    local_reply, local_error, origin = _group_task_reply(
                        dispatch_comm,
                        rank,
                        request,
                        payload,
                        manifest,
                        connection,
                        cancellation,
                        mailbox,
                        local_command_sequence,
                    )
                elif payload is not None:
                    local_command_sequence += 1
                    local_reply = connection.exchange(
                        _rewrite_frame_identity(payload, manifest, sequence=local_command_sequence)
                    )
            except BaseException as exc:  # noqa: BLE001
                local_error = MpiRankError(rank, type(exc).__name__, str(exc))

            gathered = dispatch_comm.gather((rank, payload is not None, local_reply, local_error), root=0)
            terminal_dispatch_failure = False
            if rank == 0:
                assert mailbox is not None and gathered is not None
                errors, terminal_dispatch_failure = _group_reply_errors(gathered, origin)
                if errors:
                    mailbox.fail_request(
                        sequence_id=request.sequence_id,
                        errors=errors,
                        terminal=terminal_dispatch_failure,
                    )
                    if terminal_dispatch_failure:
                        exit_code = 1
                elif request.opcode is MailboxOpcode.SHUTDOWN:
                    mailbox.complete_shutdown(sequence_id=request.sequence_id)
                    mailbox.publish_closed()
                else:
                    replies = _select_mailbox_replies(request, gathered, worker_ids)
                    mailbox.complete_request(sequence_id=request.sequence_id, payloads=replies)
            terminal_dispatch_failure = dispatch_comm.bcast(terminal_dispatch_failure, root=0)
            if terminal_dispatch_failure:
                break
            if request.opcode is MailboxOpcode.SHUTDOWN:
                break
    finally:
        if not _cleanup():
            exit_code = 1
    return exit_code


def _raise_keyboard_interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-manifest", required=True)
    ns = parser.parse_args(argv)

    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        from mpi4py import MPI  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("simpler.mpi_l3_session requires mpi4py inside the mpirun Python environment") from exc

    if MPI.Query_thread() < MPI.THREAD_SERIALIZED:
        raise RuntimeError("MPI_THREAD_SERIALIZED or higher is required for the domain exchange helper")

    world = MPI.COMM_WORLD
    group_manifest = _load_group_manifest_from_rank0(world, ns.group_manifest)
    rank_manifests = group_manifest.get("rank_manifests")
    if not isinstance(rank_manifests, list):
        raise ValueError("MPI L3 group manifest requires a rank_manifests list")
    world_size = int(world.Get_size())
    rank = int(world.Get_rank())
    if len(rank_manifests) != world_size or int(group_manifest.get("world_size", -1)) != world_size:
        raise ValueError("MPI L3 group manifest world size does not match MPI_COMM_WORLD")
    if len(group_manifest.get("worker_ids", ())) != world_size:
        raise ValueError("MPI L3 group manifest worker_ids must match MPI_COMM_WORLD size")

    dispatch_comm = world.Dup()
    domain_comm = world.Dup()
    try:
        return _run_group_session(
            dispatch_comm=dispatch_comm,
            domain_comm=domain_comm,
            group_manifest=group_manifest,
            manifest=dict(rank_manifests[rank]),
        )
    finally:
        domain_comm.Free()
        dispatch_comm.Free()


if __name__ == "__main__":
    sys.exit(main())
