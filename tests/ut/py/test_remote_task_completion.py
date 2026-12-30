# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Direct MPI task staging, ordered completion and cleanup."""

import contextlib
import ctypes
import queue
import socket
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _task_interface import _ChipRunCancelledBeforeLaunch
from simpler import Worker, WorkerSpec, mpi_direct_runtime, remote_l3_session
from simpler._parent_cancel import SessionCancellation, bind_parent_run
from simpler.callable_identity import CallableHandle
from simpler.mpi_direct_topology import MpiDirectExecutorSpec
from simpler.remote_l3_protocol import ControlName, Frame, FrameHeader, FrameType, StageAck, decode_frame, encode_frame
from simpler.task_interface import CallConfig, TaskArgs


def _mock_chip_registration(monkeypatch):
    digest = bytes.fromhex("ab" * 32)
    handle = Mock(spec=CallableHandle)
    monkeypatch.setattr(remote_l3_session, "_resolve_chip_handle", lambda _, key: handle if key == digest else None)
    return digest


def _channel(commands, replies):
    return Mock(
        receive_frame=Mock(side_effect=commands),
        send_frame=lambda header, payload: replies.append(Frame(header, payload)),
    )


def _nested_commands(outcome):
    def command(kind, sequence, payload=b""):
        return Frame(FrameHeader(kind, 1, 3, sequence), payload)

    commands = [command(FrameType.TASK, 16, b"16")]
    staging = [command(FrameType.TASK_STAGE, 41, b"17")]
    if outcome == "late_launch":
        commands.append(command(FrameType.TASK_LAUNCH, 41))
    elif outcome not in ("cancel_before", "serial"):
        staging.append(command(FrameType.TASK_LAUNCH, 41))
    if outcome in ("cancel_before", "cancel_after", "cancel_binding"):
        staging.append(command(FrameType.TASK_CANCEL, 41))
    elif outcome != "shutdown":
        commands.append(command(FrameType.TASK_ACTIVATE, 17, struct.pack("<Q", 41)))
    commands.append(command(FrameType.SHUTDOWN, 18))
    return commands, staging


@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "feedback",
        "front_failed",
        "next_abandoned",
        "next_failed",
        "cancel_before",
        "cancel_after",
        "cancel_binding",
        "cleanup_failed",
        "handoff",
        "shutdown",
        "serial",
        "narrow",
        "late_launch",
    ],
)
def test_mpi_nested_child_owns_each_run_until_ordered_reply(monkeypatch, outcome):
    digest = bytes.fromhex("ab" * 32)
    session = SessionCancellation()
    replies = []
    events = []
    cleanup_errors = []
    worker = Mock(level=3, _mpi_host_links=())
    worker._can_submit_dispatched.side_effect = [outcome != "serial", outcome != "narrow"]
    worker._defer_abandoned_input_release.return_value = outcome == "next_abandoned"
    command_thread = threading.current_thread()
    entered = threading.Event()
    cancel_seen = threading.Event()
    delivered = threading.Event()
    early = outcome not in ("cancel_before", "serial", "narrow", "late_launch")
    cancel_while_building = outcome in ("cancel_after", "handoff", "shutdown")

    def cancel(run_id):
        events.append(("cancel", run_id))
        cancel_seen.set()

    def release(buffer):
        events.append(("release", buffer))
        if buffer == 16 and outcome == "cleanup_failed":
            raise RuntimeError("private copy busy")

    worker.release_buffer.side_effect = release
    orch = Mock()
    orch._request_parent_cancel.side_effect = cancel

    commands, staging = _nested_commands(outcome)

    def submit(_fn, args, _cfg):
        run_id = args.scalar(0)
        assert (threading.current_thread() is command_thread) == (run_id == 16 or not early)
        if run_id == 17 and outcome == "cancel_binding":
            entered.set()
            assert delivered.wait(5)
        events.append(("entry", run_id))
        bind_parent_run(worker, orch, run_id)
        if run_id == 17:
            entered.set()
            if early and outcome != "success":
                # The application releases the second kernel only once it
                # receives the first result. Simulate its TaskCompletion.wait().
                assert delivered.wait(5)
            if cancel_while_building:
                assert cancel_seen.wait(5)
            events.append(("built", run_id))
            if outcome == "next_failed":
                raise RuntimeError("callback failed")
        run = Mock(finalized=False, _finalization_abandoned=False)

        def wait():
            assert not staging
            run.finalized = True
            events.append(("terminal", run_id))
            if run_id == 16 and outcome == "front_failed":
                raise RuntimeError("first run failed")
            if run_id == 17 and outcome == "next_abandoned":
                run._finalization_abandoned = True
                raise RuntimeError("last device access unknown")
            if run_id == 17 and cancel_while_building:
                raise RuntimeError("second run cancelled")

        run.wait.side_effect = wait
        return run

    def materialize(wire, *_args, **_kwargs):
        args = TaskArgs()
        args.add_scalar(wire.idx)
        return args, [wire.idx]

    @contextlib.contextmanager
    def borrow(_worker, args, _refs, _installed):
        try:
            yield
        finally:
            events.append(("unborrow", args.scalar(0)))

    def send(header, payload):
        replies.append(Frame(header, payload))
        if header.frame_type == FrameType.COMPLETION:
            events.append(("reply", header.sequence))
            if header.sequence == 16:
                delivered.set()
                if outcome == "handoff":
                    session.request(17)

    def wait_any(runs, timeout):
        if early and (not staging or staging[0].header.frame_type == FrameType.TASK_CANCEL):
            assert entered.wait(5)
        return None if staging else runs[0]

    worker.wait_any.side_effect = wait_any
    worker._submit_dispatched.side_effect = submit
    conn = Mock(receive_frame=Mock(side_effect=commands), poll_parent_stage=lambda: staging.pop(0), send_frame=send)
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda payload: SimpleNamespace(
            callable_digest=digest, args=SimpleNamespace(idx=int(payload), callable_refs=()), config=CallConfig()
        ),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", materialize)
    monkeypatch.setattr(remote_l3_session, "borrow_arguments", borrow)
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, worker: prefix)
    remote_l3_session._run_command_loop(
        conn,
        {"session_id": 1, "worker_id": 3, "staging_grant": 2},
        worker,
        dispatch_registry={digest: lambda *args: None},
        cancellation=session,
        cleanup_errors=cleanup_errors,
        poll_staging=True,
        forward_mapped_host=True,
    )
    if outcome == "next_abandoned":
        completions = [f for f in replies if f.header.frame_type == FrameType.COMPLETION]
        assert [struct.unpack_from("<Qi", f.payload) for f in completions] == [
            (16, 0),
            (17, remote_l3_session.L3_RECLAMATION_UNCONFIRMED),
        ]
        assert b"last device access unknown" in completions[1].payload
        assert ("release", 17) not in events
        worker._defer_abandoned_input_release.call_args.args[1]()
        assert events.count(("release", 17)) == 1
        return
    _check_nested_events(outcome, events, replies, cleanup_errors)


def _check_nested_events(outcome, events, replies, cleanup_errors):
    cancelled = outcome in ("cancel_before", "cancel_after", "cancel_binding")
    cancel_while_building = outcome in ("cancel_after", "handoff", "shutdown")
    assert [value for op, value in events if op == "entry"] == ([16] if outcome == "cancel_before" else [16, 17])
    if outcome in ("serial", "narrow", "late_launch"):
        assert events.index(("reply", 16)) < events.index(("entry", 17))
    elif outcome == "cancel_binding":
        assert events.index(("reply", 16)) < events.index(("entry", 17)) < events.index(("release", 16))
        assert ("built", 17) not in events
        assert ("terminal", 17) not in events
    elif outcome != "cancel_before":
        assert events.index(("entry", 17)) < events.index(("terminal", 16))
        if outcome != "success":
            assert events.index(("reply", 16)) < events.index(("built", 17)) < events.index(("release", 16))
    if outcome not in ("cancel_before", "cancel_binding", "next_failed"):
        assert events.index(("reply", 16)) < events.index(("terminal", 17)) < events.index(("unborrow", 17))
        assert events.index(("unborrow", 17)) < events.index(("release", 17))
    assert events.index(("terminal", 16)) < events.index(("unborrow", 16)) < events.index(("reply", 16))
    assert sorted(value for op, value in events if op == "unborrow") == (
        [16] if outcome == "cancel_before" else [16, 17]
    )
    assert sorted(value for op, value in events if op == "release") == [16, 17]
    if outcome == "cleanup_failed":
        (failure,) = cleanup_errors
        assert "sequence=16" in str(failure)
        assert str(failure.__cause__) == "private copy busy"
    else:
        assert not cleanup_errors
    if cancel_while_building:
        assert events.index(("cancel", 17)) < events.index(("built", 17))
    assert [value for op, value in events if op == "cancel"] == ([17] if cancel_while_building else [])
    statuses = [struct.unpack_from("<Qi", f.payload) for f in replies if f.header.frame_type == FrameType.COMPLETION]
    assert statuses == [(16, int(outcome == "front_failed"))] + (
        [] if cancelled or outcome == "shutdown" else [(17, int(outcome in ("next_failed", "handoff")))]
    )
    stages = [f.payload[0] for f in replies if f.header.frame_type == FrameType.TASK_STAGE_ACK]
    assert stages == [StageAck.VALIDATED if outcome == "serial" else StageAck.PREPARED] + (
        [StageAck.CANCELLED] if cancelled else []
    )


@pytest.mark.parametrize("fatal, protected", [(False, None), (True, None), (True, "export"), (True, "native")])
def test_l2_task_rejection_or_terminal_failure(monkeypatch, fatal, protected):
    digest = _mock_chip_registration(monkeypatch)
    frames = iter(
        (
            Frame(FrameHeader(FrameType.TASK, 1, 3, 1), b"reject" if not fatal else b"run"),
            Frame(FrameHeader(FrameType.TASK, 1, 3, 2), b"run"),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b""),
        )
    )
    received = []
    replies = []
    worker = Mock(
        level=2,
        _global_node_domains={},
        _mpi_native_contexts={1: object()} if protected == "native" else {},
        _buffer_exports={1: object()} if protected == "export" else {},
    )
    if fatal:
        worker._run_dispatched.side_effect = RuntimeError("device execution failed")

    def read():
        frame = next(frames)
        received.append(frame.header.frame_type)
        return frame

    def materialize(payload, *_args, **_kwargs):
        if payload == b"reject":
            raise ValueError("stale buffer reference")
        return TaskArgs(), []

    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda payload: SimpleNamespace(callable_digest=digest, args=payload, config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", materialize)
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, _worker: prefix)
    conn = _channel(read, replies)

    def run():
        remote_l3_session._run_command_loop(
            conn,
            {"session_id": 1, "worker_id": 3, "mpi_worker_path": "L4/L3[1]/L2[3]", "device_ids": [5]},
            worker,
        )

    if fatal and not protected:
        with pytest.raises(RuntimeError, match="device execution failed"):
            run()
        worker._close_framework.assert_called_once()
        assert received == [FrameType.TASK]
        assert [reply.header.frame_type for reply in replies] == [FrameType.HELLO]
    else:
        run()
        worker._close_framework.assert_not_called()
        assert received == [FrameType.TASK, FrameType.TASK, FrameType.SHUTDOWN]
        assert [struct.unpack_from("<Qi", reply.payload)[1] for reply in replies[1:]] == [1, int(fatal)]
        assert b"path=L4/L3[1]/L2[3] device=5" in replies[1].payload
        if protected:
            assert b"device execution failed" in replies[1].payload
            assert b"task admission is closed" in replies[2].payload
    worker._run_dispatched.assert_called_once()


@pytest.mark.parametrize(
    ("native_prepare", "early_launch", "cancel"),
    [(False, False, True), (False, False, False), (True, False, False), (True, True, False)],
)
def test_l2_prepares_successor_during_execution_and_waits_for_activation(
    monkeypatch, native_prepare, early_launch, cancel
):
    digest = _mock_chip_registration(monkeypatch)
    commands = iter(
        (
            Frame(FrameHeader(FrameType.TASK, 1, 3, 1), b"first"),
            Frame(
                FrameHeader(FrameType.TASK_CANCEL if cancel else FrameType.TASK_ACTIVATE, 1, 3, 2 if not cancel else 9),
                b"" if cancel else struct.pack("<Q", 9),
            ),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b""),
        )
    )
    events = []
    replies = []
    staged_backing = Mock()

    class FirstRun:
        @property
        def done(self):
            return "materialize-next" in events

        def wait(self):
            events.append("finish-first")

    def submit(*_args):
        if not events or "finish-first" not in events:
            events.append("execute-first")
            return FirstRun()
        events.append("execute-next")
        return SimpleNamespace(done=True, wait=Mock())

    def materialize(payload, *_args, **_kwargs):
        events.append(f"materialize-{payload.decode()}")
        return TaskArgs(), [staged_backing] if payload == b"next" else []

    native = SimpleNamespace(
        preparation_disposition=SimpleNamespace(name="NATIVE_PREPARED"),
        activate=lambda: events.append("activate-next"),
        launched=True,
    )
    successor = SimpleNamespace(_run_id=2)

    def run_task(
        _worker, target, args, config, sequence, *, stage_command, staged_run=None, activate=None, report_progress=None
    ):
        if activate is not None:
            activate()
        if staged_run is not None:
            assert staged_run[0] is successor
            events.append("execute-next")
            return
        run = submit(target, args, config)
        if sequence == 1:
            stage_command(Frame(FrameHeader(FrameType.TASK_STAGE, 1, 3, 9), b"next"))
            receipt = replies[-1]
            assert receipt.header.frame_type == FrameType.TASK_STAGE_ACK
            assert receipt.header.sequence == 9
            assert StageAck(receipt.payload[0]) == (StageAck.PREPARED if native_prepare else StageAck.VALIDATED)
            assert "finish-first" not in events
            assert not any(frame.header.frame_type == FrameType.COMPLETION for frame in replies)
            if early_launch:
                stage_command(Frame(FrameHeader(FrameType.TASK_LAUNCH, 1, 3, 9), b""))
            run.wait()

    worker = Mock(
        level=2,
        _global_node_domains={},
        _chip_worker=Mock(_run_slot_grant=2, _admissible_run_resource_sets=2 if native_prepare else 1),
    )
    worker._submit_cancellable_l2.return_value = successor, Mock()
    worker._chip_run_for.return_value = native
    worker.release_buffer.side_effect = lambda _: events.append("release-next")
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda payload: SimpleNamespace(callable_digest=digest, args=payload, config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", materialize)
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, _worker: prefix)
    conn = _channel(commands, replies)
    remote_l3_session._run_command_loop(
        conn,
        {"session_id": 1, "worker_id": 3, "staging_grant": 2},
        worker,
        run_task=run_task,
        poll_staging=True,
    )
    expected = ["materialize-first", "execute-first", "materialize-next"]
    if early_launch:
        expected.append("activate-next")
    expected.append("finish-first")
    if native_prepare and not early_launch:
        expected.append("activate-next")
    if not cancel:
        expected.append("execute-next")
    assert events == [*expected, "release-next"]
    completions = [frame.header.sequence for frame in replies if frame.header.frame_type == FrameType.COMPLETION]
    assert completions == ([1] if cancel else [1, 2])
    assert [
        int.from_bytes(frame.payload[16:20], "little")
        for frame in replies
        if frame.header.frame_type == FrameType.COMPLETION
    ] == [2 if native_prepare else 1] * len(completions)
    receipts = [frame.payload[0] for frame in replies if frame.header.frame_type == FrameType.TASK_STAGE_ACK]
    assert receipts == ([1, 3] if cancel else [2 if native_prepare else 1])


@pytest.mark.skipif(not hasattr(socket, "MSG_CMSG_CLOEXEC"), reason="Linux Direct MPI Host FD transport")
@pytest.mark.parametrize("failure", ["mapping", "descriptor", "rollback"])
def test_staging_import_rejection_rolls_back_and_drains_before_retry(monkeypatch, failure):
    late_error = failure != "mapping"
    worker = Mock(level=2, _chip_worker=Mock(_run_slot_grant=2))
    backing = Mock()
    first = Mock()
    second = Mock()
    worker._new_mpi_host_buffer.side_effect = [first, second if late_error else ValueError("mapping refused"), backing]
    imports = remote_l3_session._HostImports(worker, True)
    if failure == "rollback":
        worker.release_buffer.side_effect = [RuntimeError("unmap failed"), None]
    if late_error:
        close_fd = remote_l3_session.os.close
        closed = []

        def fail_after_close(fd):
            close_fd(fd)
            closed.append(fd)
            if len(closed) == 2:
                raise OSError("descriptor close failed")

        monkeypatch.setattr(remote_l3_session, "os", SimpleNamespace(close=fail_after_close, environ={}))
    monkeypatch.setattr(remote_l3_session, "_HostImports", lambda *_: imports)
    replies = []
    keys = [struct.pack("<QQI", 1, i, 1) for i in (1, 2, 3)]
    previous = Mock()
    imports.imports[keys[2]] = previous
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with sender, receiver:
        receiver.setblocking(False)
        imports.link = receiver
        commands = []
        for token, batch in enumerate((keys, keys[:1]), start=1):
            for key in batch:
                socket.send_fds(sender, [key], [sender.fileno()])
            data = b"".join(key + struct.pack("<QB", 8, remote_l3_session.AccessMode.READWRITE) for key in batch)
            commands.append(Frame(FrameHeader(FrameType.TASK_IMPORT_FD, 1, 3, token), data))
        commands.append(Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b""))
        with (
            pytest.raises(RuntimeError, match="descriptor close failed.*unmap failed")
            if failure == "rollback"
            else contextlib.nullcontext()
        ):
            remote_l3_session._run_command_loop(
                _channel(commands, replies),
                {"session_id": 1, "worker_id": 3, "staging_grant": 2, "mpi_local_stage": True},
                worker,
                poll_staging=True,
            )
    released = [call.args[0] for call in worker.release_buffer.call_args_list]
    assert released == ([second, first] if late_error else [first])
    if failure == "rollback":
        assert not replies[1:]
        assert imports.imports == {keys[1]: second, keys[2]: previous}
        return
    assert [frame.payload for frame in replies[1:]] == [b"\x06", b"\x05"]
    assert imports.imports == {keys[0]: backing, keys[2]: previous}
    imports.release(keys[0])
    worker.release_buffer.assert_called_with(backing)


def test_early_launch_preserves_control_order_and_rejects_wrong_activation(monkeypatch):
    channel = mpi_direct_runtime._ExecutorChannel(None, None, Mock(worker_id=3, parent_rank=0), 1, 1.0)
    control = encode_frame(FrameHeader(FrameType.CONTROL, 1, 3, 2), b"control")
    activation = encode_frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, 3), struct.pack("<Q", 10))
    incoming = iter([control, activation])
    monkeypatch.setattr(channel, "_poll_command", lambda: next(incoming))
    assert channel.defer_early_launch(9)
    assert channel.receive_frame() == decode_frame(control)
    with pytest.raises(RuntimeError, match="invalid MPI activation"):
        channel.defer_early_launch(9)


def _l2_executor_setup(monkeypatch, platform, runtime):
    digest = _mock_chip_registration(monkeypatch)
    worker = Mock(
        level=2,
        _global_node_domains={},
        _mpi_native_contexts={},
        _buffer_exports={},
        _chip_worker=Mock(_run_slot_grant=3, _admissible_run_resource_sets=3),
    )
    worker._mpi_staging_grant = 3
    spec = MpiDirectExecutorSpec(
        level=2,
        worker_id=3,
        rank=1,
        host="127.0.0.1",
        platform=platform,
        runtime=runtime,
        device_ids=(0,),
        comm_profile="sim",
        global_device_ranks=(0,),
    )
    topology = Mock(controller_level=3, heartbeat_interval_s=1, session_timeout_s=5)
    topology.children_of.return_value = (spec,)
    topology.device_members.return_value = ()
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda payload: SimpleNamespace(callable_digest=digest, args=payload, config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, _worker: prefix)
    return worker, spec, topology


@pytest.mark.parametrize(
    ("first", "second", "cancel"),
    [(True, True, True), (True, True, False), (False, True, False), (False, True, True), (True, False, False)],
)
def test_ccu_prepares_successor_but_serializes_mission_ownership(monkeypatch, first, second, cancel):
    worker, spec, _ = _l2_executor_setup(monkeypatch, "a5", "host_build_graph")
    digest = _mock_chip_registration(monkeypatch)
    if first:
        commands, staging = _nested_commands("cancel_after" if cancel else "success")
    else:
        commands, staging = _nested_commands("cancel_before" if cancel else "serial")
    events, replies = [], []

    def decode(payload):
        token = int(payload)
        use_ccu = first if token == 16 else second
        args = SimpleNamespace(ccu_bindings=((3, token, 0),) if use_ccu else (), token=token)
        return SimpleNamespace(callable_digest=digest, args=args, config=CallConfig())

    def prepare(bindings):
        token = bindings[0][1]
        events.append(("prepare", token))
        return token, SimpleNamespace(
            started=False,
            begin=lambda: events.append(("begin", token)),
            finish=lambda: events.append(("finish", token)),
            discard=lambda: events.append(("discard", token)),
        )

    def submit(_target, args, _cfg, **kwargs):
        if args.ccu_bindings:
            assert kwargs["dispatch_id"] == args.token
        return Mock(_run_id=args.token), Mock()

    def native(token):
        return SimpleNamespace(
            launched=False,
            preparation_disposition=SimpleNamespace(name="NATIVE_PREPARED"),
            activate=lambda: events.append(("activate", token)),
            abandon=lambda: events.append(("abandon", token)),
        )

    def run_task(_worker, _target, args, _cfg, sequence, *, stage_command, activate=None, **kwargs):
        if activate:
            activate()
        if sequence == 16:
            for frame in staging:
                stage_command(frame)
            assert ("activate", 17) not in events
            assert ("begin", 17) not in events
        events.append(("returned", args.token))

    worker._prepare_mpi_ccu.side_effect = prepare
    worker._submit_cancellable_l2.side_effect = submit
    worker._chip_run_for.side_effect = native
    monkeypatch.setattr(remote_l3_session, "decode_task_payload", decode)
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda args, *a, **kw: (args, []))
    remote_l3_session._run_command_loop(
        _channel(iter(commands), replies),
        {"session_id": 1, "worker_id": spec.worker_id, "local_mpi_chip": True, "staging_grant": 3},
        worker,
        run_task=run_task,
        poll_staging=True,
    )
    if not first and cancel:
        worker._prepare_mpi_ccu.assert_not_called()
        return
    if not first:
        assert events.index(("returned", 16)) < events.index(("prepare", 17))
    elif second:
        assert events.index(("prepare", 17)) < events.index(("returned", 16))
    if cancel:
        assert events.index(("abandon", 17)) < events.index(("discard", 17))
        assert ("begin", 17) not in events
    else:
        end = ("finish", 16) if first else ("returned", 16)
        assert events.index(end) < events.index(("activate", 17))
        if second:
            assert events.index(end) < events.index(("begin", 17)) < events.index(("activate", 17))
            assert events[-1] == ("finish", 17)


def _mock_ccu_terminal_chip(monkeypatch, worker, fault, successor, events):
    digest = _mock_chip_registration(monkeypatch)

    def decode(payload):
        token = int(payload)
        plain = (fault == "ordinary_front" and token == 16) or (fault == "host_only" and token == 17)
        args = SimpleNamespace(ccu_bindings=() if plain else ((3, token, 0),), token=token)
        return SimpleNamespace(callable_digest=digest, args=args, config=CallConfig())

    def prepare(bindings):
        token = bindings[0][1]
        if token == 17 and fault == "fenced":
            worker._chip_worker.communication_cleanup_confirmed.return_value = False
            raise RuntimeError("CCU run-set preparation failed")
        if token == 17 and fault == "prepare":
            raise RuntimeError("prepare failed")
        ccu = Mock(started=False)
        ccu.begin.side_effect = lambda: events.append(("begin", token))
        if fault == "begin":

            def fail_begin():
                ccu.started = True
                raise RuntimeError("partial begin")

            ccu.begin.side_effect = fail_begin
        if fault in ("finish", "host_only", "cached_refusal") and token == 16:
            ccu.finish.side_effect = RuntimeError("CCU release fenced")
        if fault in ("discard", "refusal") or (
            token == 17 and fault in ("cancel", "ordinary_front", "cancel_refused", "cancel_cached")
        ):
            ccu.discard.side_effect = RuntimeError("discard failed")
        return token, ccu

    def submit(_target, args, _cfg, **_kwargs):
        if fault == "unpublished":
            worker._source_context_failed = True
            raise RuntimeError("unpublished native failure")
        if fault == "refusal" or (fault == "cancel_refused" and args.token == 17):
            raise remote_l3_session.RunPreparationRefused("reservation refused")
        run = Mock(_run_id=args.token, _terminal=False, finalized=True, _finalization_abandoned=False)
        if fault in ("begin", "abandon", "front_prepare") or (
            fault in ("cached_refusal", "cancel_cached") and args.token == 17
        ):
            run.finalized = False

            def finalize():
                events.append(("wait", args.token))
                run._terminal = run.finalized = True
                run._finalization_abandoned = False
                if fault in ("cached_refusal", "cancel_cached"):
                    run._finalization_error = remote_l3_session.RunPreparationRefused("native refusal")
                    raise run._finalization_error

            run.wait.side_effect = finalize
        if args.token == 16 and successor:
            run.wait.side_effect = [TimeoutError(), None]
            if fault == "fenced":
                run.finalized = False
                run.wait.side_effect = [TimeoutError(), RuntimeError("reclamation fence")]
            if fault == "ordinary_front":

                def wait(**kwargs):
                    if run.wait.call_count == 1:
                        raise TimeoutError
                    run._terminal = True
                    run._finalization_abandoned = False
                    run._finalization_error = RuntimeError("ordinary front failed")
                    raise run._finalization_error

                run.wait.side_effect = wait
        return run, Mock()

    def release(token):
        events.append(("release", token))
        if fault == "release" and token == 16 and events.count(("release", token)) <= 2:
            raise RuntimeError("unmap failed")

    def native(token):
        handle = Mock(launched=False, _owner_recovery_required=False)
        handle.preparation_disposition.name = "NATIVE_PREPARED"
        if token == 17 and fault in ("cached_refusal", "cancel_cached"):
            handle.preparation_disposition.name = "VALIDATED_ONLY"
        handle.activate.side_effect = lambda: events.append(("activate", token))
        if token == 17 and fault == "finish":
            handle.abandon.side_effect = RuntimeError("reclamation fenced")
        if fault == "abandon":
            handle.abandon.side_effect = RuntimeError("native abandon failed")
        if fault == "front_prepare":
            handle.preparation_disposition.name = "VALIDATED_ONLY"
            handle._prepare_front.side_effect = RuntimeError("native preparation failed")
        return handle

    worker._prepare_mpi_ccu.side_effect = prepare
    worker._submit_cancellable_l2.side_effect = submit
    worker._chip_run_for.side_effect = native
    worker.release_buffer.side_effect = release
    worker._chip_worker.control_ccu_terminal.side_effect = lambda op: events.append(("stop", op))
    if fault == "fenced":

        def stop_missions(op):
            events.append(("stop", op))
            if op == 12:
                raise RuntimeError("CCU cleanup unconfirmed")

        worker._chip_worker.control_ccu_terminal.side_effect = stop_missions
    worker._chip_worker.reclaim_stopped_ccu_owners.side_effect = lambda: events.append(("stop", 13))
    monkeypatch.setattr(remote_l3_session, "decode_task_payload", decode)
    monkeypatch.setattr(
        remote_l3_session,
        "_materialize_task_args",
        lambda args, *a, **kw: (args, [args.token, 99] if fault == "release" else [args.token]),
    )


def _cross_run_parent(monkeypatch, spec, completed, replies, controls, confirmations):
    from simpler.worker import RunHandle  # noqa: PLC0415

    parent = Worker(WorkerSpec(3))
    # Route L3 barrier controls through the L2 command loop. Only the native
    # fence, transport and device are simulated.

    def wait_for(run, timeout):
        if not completed[run].wait(timeout):
            return False
        if struct.unpack_from("<Qi", replies[run])[1]:
            raise RuntimeError(replies[run][12:].decode(errors="replace"))
        return True

    def control(chip, command, payload):
        assert (chip, command) == (3, ControlName.CHIP_CCU)
        sequence = 20 + struct.unpack_from("<I", payload, 16)[0]
        wire = struct.pack("<III", command, 1, len(payload)) + payload
        controls.put(Frame(FrameHeader(FrameType.CONTROL, 1, chip, sequence), wire))
        reply = confirmations.get(timeout=5)
        assert struct.unpack_from("<QIIiII", reply) == (sequence, command, 1, 0, 0, len(payload))
        return reply[28:]

    parent._orch = Mock()
    parent._orch._wait_run_for.side_effect = wait_for
    parent._orch._run_cancel_cleanup_failed.return_value = False
    parent._orch._run_l2_draining.return_value = True
    parent._worker = Mock()
    parent._mpi_direct_worker_ids = [3]
    parent._mpi_direct_session = Mock()
    parent._mpi_direct_session.topology.children_of.return_value = (spec,)
    monkeypatch.setattr(parent, "_global_domain_control", control)
    storage = parent._create_buffer_locked(8)
    plain = RunHandle(parent, 16, (), completion=16)
    successor = RunHandle(parent, 17, (), completion=17)
    successor._resources.ccu_domains[9] = Mock()
    callbacks: dict[int, list] = {16: [], 17: []}
    plain._completion_callback = callbacks[16].append
    successor._completion_callback = callbacks[17].append
    views = [parent._pin_mpi_host_view_locked(storage.to_descriptor(), h._resources) for h in (plain, successor)]
    parent._accepted_run_handles.update((plain, successor))
    return parent, plain, successor, storage, views, callbacks


@pytest.mark.parametrize("order", ["plain_first", "ccu_first", "close"])
def test_ccu_rollback_cannot_interrupt_plain_run_host_lifetime(monkeypatch, order):
    worker, spec, _ = _l2_executor_setup(monkeypatch, "a5", "tensormap_and_ringbuffer")
    events = []
    _mock_ccu_terminal_chip(monkeypatch, worker, "ordinary_front", True, events)
    worker._config = {"platform": "a5"}
    worker._mpi_ccu_phase = 0
    worker._mpi_ccu_control = Worker._mpi_ccu_control.__get__(worker)
    worker._stop_mpi_ccu = Worker._stop_mpi_ccu.__get__(worker)
    commands, staging = _nested_commands("serial")
    stage = encode_frame(staging[0].header, bytes(staging[0].payload))
    channel = mpi_direct_runtime._ExecutorChannel(None, None, spec, 1, 1.0)
    incoming = iter((None, stage))
    monkeypatch.setattr(channel, "_poll_command", lambda: next(incoming, None))
    staged, allow_retirement = threading.Event(), threading.Event()
    completed = {run: threading.Event() for run in (16, 17)}
    front = Mock(_run_id=16, _terminal=False)

    def wait(**kwargs):
        if front.wait.call_count == 1:
            raise TimeoutError
        assert allow_retirement.wait(5)
        front._terminal = True

    def rollback_failed(bindings):
        assert front._terminal
        worker._chip_worker.communication_cleanup_confirmed.return_value = False
        raise RuntimeError("CCU rollback unconfirmed")

    front.wait.side_effect = wait
    worker._submit_cancellable_l2.side_effect = None
    worker._submit_cancellable_l2.return_value = (front, Mock())
    worker._prepare_mpi_ccu.side_effect = rollback_failed
    replies, receipts = {}, []
    controls, confirmations = queue.Queue(), queue.Queue()
    for command in commands[:-1]:
        controls.put(command)
    parent, plain, successor, storage, views, callbacks = _cross_run_parent(
        monkeypatch, spec, completed, replies, controls, confirmations
    )

    def send(header, payload):
        if header.frame_type == FrameType.TASK_STAGE_ACK:
            receipts.append(payload)
            staged.set()
        elif header.frame_type == FrameType.COMPLETION:
            replies[header.sequence] = payload
            completed[header.sequence].set()
        elif header.frame_type == FrameType.CONTROL_REPLY:
            assert views[1].nbytes == 8
            confirmations.put(payload)

    conn = Mock(receive_frame=lambda: controls.get(timeout=5), send_frame=send)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(
            remote_l3_session._run_command_loop,
            conn,
            {"session_id": 1, "worker_id": 3, "local_mpi_chip": True, "staging_grant": 3},
            worker,
            run_task=channel.run_l2_task,
            poll_staging=True,
        )
        try:
            assert staged.wait(5)
            worker._prepare_mpi_ccu.assert_not_called()
            assert receipts == [bytes([StageAck.VALIDATED])]
            for handle in (plain, successor):
                with pytest.raises(TimeoutError):
                    handle.wait(timeout=0)
            assert [v.nbytes for v in views] == [8, 8]
            assert worker._mpi_ccu_phase == 0
        finally:
            allow_retirement.set()
        if order == "ccu_first":
            with pytest.raises(RuntimeError, match="CCU rollback unconfirmed"):
                successor.wait(timeout=5)
            assert views[0].nbytes == 8
            assert worker._mpi_ccu_phase == 3
            plain.wait(timeout=5)
        else:
            plain.wait(timeout=5)
            assert views[1].nbytes == 8
            assert worker._mpi_ccu_phase == 0
            with pytest.raises(RuntimeError, match="CCU rollback unconfirmed"):
                if order == "close":
                    parent.close()
                else:
                    successor.wait(timeout=5)
        controls.put(Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 34), b""))
        result.result(timeout=5)

    assert front._terminal
    assert struct.unpack_from("<Qi", replies[16]) == (16, 0)
    assert b"CCU rollback unconfirmed" in replies[17]
    assert worker._mpi_ccu_phase == 3
    assert [op for name, op in events if name == "stop"] == [11, 12, 13]
    assert events.index(("stop", 13)) < events.index(("release", 17))
    assert not parent._accepted_run_handles
    assert callbacks[16] == [None]
    assert len(callbacks[17]) == 1 and "CCU rollback unconfirmed" in str(callbacks[17][0])
    for view in views:
        with pytest.raises(ValueError, match="released memoryview"):
            _ = view.nbytes
    if order != "close":
        storage.close()
        parent.close()


def _ccu_drain_commands(fault, successor):
    commands, staging = _nested_commands("shutdown")
    shutdown = commands.pop()
    polling = []

    def stop(op, allocation=0, *, version=1, flags=0):
        payload = struct.pack("<QQI32si", allocation, 0, op, bytes(32), 0)
        wire = struct.pack("<III", ControlName.CHIP_CCU, version, len(payload)) + payload
        commands.append(Frame(FrameHeader(FrameType.CONTROL, 1, 3, 30 + len(commands), flags=flags), wire))

    if fault == "invalid":
        commands.clear()
        stop(11, 7)
        stop(12)
        stop(11, version=2)
        stop(11, flags=1)
    elif successor:
        polling = [None, encode_frame(staging[0].header, bytes(staging[0].payload))]
        if fault == "participant":
            stop(11)
        if fault == "prepare":
            commands.append(Frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, 17), struct.pack("<Q", 41)))
        else:
            commands.append(Frame(FrameHeader(FrameType.TASK_CANCEL, 1, 3, 41), b""))
    elif fault not in ("refusal", "begin", "front_prepare", "unpublished"):
        polling.append(encode_frame(FrameHeader(FrameType.PEER_CANCEL, 1, 3, 16), b""))
    commands.append(Frame(FrameHeader(FrameType.TASK, 1, 3, 39), b"18"))
    if fault != "invalid":
        for op in (11, 12, 13, 13):
            stop(op)
    commands.append(shutdown)
    return commands, polling


_CCU_SUCCESSOR_FAULTS = (
    "finish",
    "participant",
    "cancel",
    "ordinary_front",
    "host_only",
    "prepare",
    "cached_refusal",
    "fenced",
    "cancel_refused",
    "cancel_cached",
)


@pytest.mark.parametrize(
    "fault",
    [
        *_CCU_SUCCESSOR_FAULTS,
        "discard",
        "refusal",
        "release",
        "invalid",
        "begin",
        "abandon",
        "front_prepare",
        "unpublished",
    ],
)
def test_ccu_terminal_drain_through_executor(monkeypatch, fault, caplog):
    worker, spec, _ = _l2_executor_setup(monkeypatch, "a5", "host_build_graph")
    worker._mpi_native_contexts = {1: (0, 1)}
    worker._config = {"platform": "a5"}
    worker._mpi_ccu_phase = 0
    worker._mpi_ccu_control = Worker._mpi_ccu_control.__get__(worker)
    worker._stop_mpi_ccu = Worker._stop_mpi_ccu.__get__(worker)
    events, replies = [], []
    channel = mpi_direct_runtime._ExecutorChannel(None, None, spec, 1, 1.0)
    successor = fault in _CCU_SUCCESSOR_FAULTS
    if fault == "host_only":
        worker._chip_worker._admissible_run_resource_sets = 1
    commands, polling = _ccu_drain_commands(fault, successor)
    monkeypatch.setattr(channel, "_poll_command", lambda: polling.pop(0) if polling else None)

    _mock_ccu_terminal_chip(monkeypatch, worker, fault, successor, events)
    remote_l3_session._run_command_loop(
        _channel(iter(commands), replies),
        {"session_id": 1, "worker_id": 3, "local_mpi_chip": True, "staging_grant": 3},
        worker,
        run_task=channel.run_l2_task,
        poll_staging=True,
    )
    results = [f.payload for f in replies if f.header.frame_type == FrameType.COMPLETION]
    controls = [
        struct.unpack_from("<i", f.payload, 16)[0] for f in replies if f.header.frame_type == FrameType.CONTROL_REPLY
    ]
    if fault == "invalid":
        assert controls == [1, 1, 1, 1] and worker._mpi_ccu_phase == 0
        assert ("activate", 18) in events and not any(event == "stop" for event, _ in events)
        return
    if fault == "fenced":
        assert controls == [0, 1, 1, 1]
        assert events == [("begin", 16), ("activate", 16), ("stop", 11), ("stop", 12)]
        assert len(results) == 2 and b"admission is closed" in results[-1]
        return
    assert controls == ([0, 0, 1, 0] if fault == "release" else [0] * (4 + int(fault == "participant")))
    assert [op for name, op in events if name == "stop"] == [11, 12, 13]
    assert len(results) == (3 if fault == "prepare" else 2) and b"admission is closed" in results[-1]
    assert ("activate", 18) not in events
    if fault == "unpublished":
        assert b"unpublished native failure" in results[0]
        assert events[-2:] == [("stop", 13), ("release", 16)]
    elif fault in ("begin", "front_prepare", "abandon"):
        assert {
            "begin": b"partial begin",
            "front_prepare": b"native preparation failed",
            "abandon": b"native abandon failed",
        }[fault] in results[0]
        assert events[-2:] == [("wait", 16), ("release", 16)]
    elif successor:
        assert ("begin", 17) not in events and ("activate", 17) not in events
        assert events.count(("release", 17)) == 1
        if fault == "finish":
            assert b"CCU release fenced" in results[0]
        if fault == "ordinary_front":
            assert b"ordinary front failed" in results[0]
        assert events.index(("stop", 13)) < events.index(("release", 17))
        if fault == "prepare":
            assert b"prepare failed" in results[1]
            return
        if fault in ("cached_refusal", "cancel_cached"):
            assert events.count(("wait", 17)) == 1
            assert "worker=3 token=41" in caplog.text and "native refusal" in caplog.text
        if fault in ("cancel", "cancel_refused", "cancel_cached"):
            assert "worker=3 token=41" in caplog.text and "discard failed" in caplog.text
        if fault == "cancel_refused":
            assert "reservation refused" in caplog.text
        assert [f.payload for f in replies if f.header.frame_type == FrameType.TASK_STAGE_ACK] == [
            bytes(
                [
                    StageAck.VALIDATED
                    if fault in ("ordinary_front", "host_only", "cancel_refused", "cached_refusal", "cancel_cached")
                    else StageAck.PREPARED
                ]
            ),
            bytes([StageAck.RETAINED]),
        ]
    else:
        assert (b"reservation refused" if fault == "refusal" else b"peer failed before CCU activation") in results[0]
        assert (b"unmap failed" if fault == "release" else b"discard failed") in results[0]
        if fault == "release":
            assert events.count(("release", 99)) == 1
        assert events[-1] == ("release", 16)


def _l2_command_stream(monkeypatch, fault, handoff, cancelled, *, expect_host_none, staged_backing=None):
    output = ctypes.create_string_buffer(b"successor")

    def materialize(payload, *_args, host_writebacks, chip_host_none, **_kwargs):
        assert chip_host_none is expect_host_none
        if (handoff or staged_backing is not None) and payload == b"next":
            host_writebacks.append(SimpleNamespace(base=ctypes.addressof(output), nbytes=len(output.value)))
            if staged_backing is not None:
                return TaskArgs(), [staged_backing]
        return TaskArgs(), []

    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", materialize)
    replies = []
    incoming = []

    def enqueue(kind, token, payload=b""):
        incoming.append(encode_frame(FrameHeader(kind, 1, 3, token), payload))

    def send(_channel, raw, tag):
        if tag != mpi_direct_runtime.COMMAND_REPLY_TAG:
            return
        frame = decode_frame(raw)
        replies.append(frame)
        if handoff and frame.header.frame_type == FrameType.COMPLETION and frame.header.sequence == 1:
            enqueue(FrameType.TASK_LAUNCH, 9)
            if fault == "duplicate_launch":
                enqueue(FrameType.TASK_LAUNCH, 9)
            enqueue(FrameType.TASK_ACTIVATE, 2, struct.pack("<Q", 9))
            if cancelled:
                enqueue(FrameType.PEER_CANCEL, 2)

    def receive(_mpi, _world, _parent, tag=None, frames=None):
        assert frames is None  # Only SUB commands may borrow reusable frame storage.
        if incoming:
            return Mock(Get_tag=lambda: mpi_direct_runtime.COMMAND_REQUEST_TAG), incoming.pop(0)
        if tag is None:
            return Mock(Get_tag=lambda: mpi_direct_runtime.LIFECYCLE_TAG), encode_frame(
                FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b""
            )
        return None

    enqueue(FrameType.TASK, 1, b"front")
    monkeypatch.setattr(mpi_direct_runtime, "_receive_frame", receive)
    monkeypatch.setattr(mpi_direct_runtime._ExecutorChannel, "_send", send)
    return output, replies, incoming, enqueue


@pytest.mark.parametrize("outcome", ["drained", "late_front_cancel", "front_complete", "unconfirmed"])
def test_mpi_cancel_communicating_successor_keeps_front_progress(monkeypatch, outcome):
    from simpler.worker import RunHandle  # noqa: PLC0415

    worker, spec, topology = _l2_executor_setup(monkeypatch, "a5sim", "host_build_graph")
    backing = Mock()
    output, replies, incoming, enqueue = _l2_command_stream(
        monkeypatch, "", False, False, expect_host_none=True, staged_backing=backing
    )
    owner = Worker(WorkerSpec(2, device_id=0), platform="a5sim")
    front, successor = RunHandle(owner, 1, ()), RunHandle(owner, 2, ())
    active = Mock(launched=True)
    native = Mock(
        launched=False,
        preparation_disposition=SimpleNamespace(name="NATIVE_PREPARED"),
        _owner_recovery_required=outcome == "unconfirmed",
        lane_poisoned=False,
    )
    owner._accept_l2_run(1, active, front)
    owner._accept_l2_run(2, native, successor)
    worker._chip_run_for.side_effect = owner._chip_run_for
    cancel_front, cancel_next = Mock(), Mock()
    worker._submit_cancellable_l2.side_effect = [(front, cancel_front), (successor, cancel_next)]

    def activate():
        native.launched = True
        fast.sendall(b"B")
        with pytest.raises(BlockingIOError):
            fast.recv(1)

    def poll_front(_timeout):
        if not replies:
            enqueue(FrameType.TASK_STAGE, 9, b"next")
        elif not native.launched:
            assert replies[-1].payload == bytes([StageAck.PREPARED])
            enqueue(FrameType.TASK_LAUNCH, 9)
        elif not cancel_next.called:
            # The slow peer fails Prepare only once the fast peer is waiting for a response.
            assert slow.recv(1) == b"B"
            enqueue(FrameType.TASK_CANCEL, 9)
            if outcome == "late_front_cancel":
                enqueue(FrameType.PEER_CANCEL, 1)
            return outcome == "front_complete"
        elif not incoming:
            return True
        return False

    def wait_next(timeout):
        # A native FIFO wait on B blocks on A. A late PEER_CANCEL for A
        # must still reach its owner while B retires.
        if not front.finalized or not cancel_next.called:
            assert timeout >= 0, "unbounded successor wait blocks front cancellation"
            return False
        assert fast.recv(1) == b""
        worker.release_buffer.assert_not_called()
        raise RuntimeError("peer failed during Prepare")

    def check_release(_backing):
        assert successor.finalized
        assert replies[-1].header.frame_type == FrameType.COMPLETION

    worker.release_buffer.side_effect = check_release
    active.wait.side_effect = poll_front
    native.activate.side_effect = activate
    native.wait.side_effect = wait_next
    fast, slow = socket.socketpair()
    with fast, slow:
        fast.setblocking(False)
        slow.setblocking(False)
        cancel_next.side_effect = lambda: fast.shutdown(socket.SHUT_RD)
        with (
            pytest.raises(RuntimeError, match="peer failed during Prepare")
            if outcome == "unconfirmed"
            else contextlib.nullcontext()
        ):
            assert mpi_direct_runtime._run_executor(None, None, topology, 1, spec, worker) == 0
    cancel_next.assert_called_once_with()
    native.abandon.assert_not_called()
    assert cancel_front.called == (outcome == "late_front_cancel")
    assert front.finalized and successor.finalized
    assert owner._source_context_failed == (outcome == "unconfirmed")
    with pytest.raises(RuntimeError, match="peer failed during Prepare"):
        successor.wait()
    expected = [(FrameType.TASK_PROGRESS, 1), (FrameType.TASK_STAGE_ACK, 9), (FrameType.COMPLETION, 1)]
    if outcome == "unconfirmed":
        worker.release_buffer.assert_not_called()
    else:
        worker.release_buffer.assert_called_once_with(backing)
        expected.append((FrameType.TASK_STAGE_ACK, 9))
        assert replies[-1].payload == bytes([StageAck.CANCELLED])
    assert [(r.header.frame_type, r.header.sequence) for r in replies] == expected
    assert struct.unpack_from("<i", replies[2].payload, 8)[0] == 0
    assert output.value not in replies[2].payload


@pytest.mark.parametrize(
    "fault",
    [
        "cancel",
        "prepare",
        "unconfirmed",
        "promote",
        "handoff",
        "peer_cancel",
        "peer_cancel_domain",
        "peer_cancel_unconfirmed",
        "peer_cancel_job_failure",
        "duplicate_launch",
    ],
)
@pytest.mark.parametrize(
    ("platform", "runtime"),
    [("a2a3sim", "tensormap_and_ringbuffer"), ("a5sim", "tensormap_and_ringbuffer"), ("a5sim", "host_build_graph")],
)
def test_mpi_l2_progress_keeps_front_owned_until_drain(monkeypatch, fault, platform, runtime):
    worker, spec, topology = _l2_executor_setup(monkeypatch, platform, runtime)
    if fault == "peer_cancel_domain":
        worker._global_node_domains = {1: Mock()}
    cancelled = fault.startswith("peer_cancel")
    handoff = cancelled or fault in ("handoff", "duplicate_launch")
    output, replies, incoming, enqueue = _l2_command_stream(
        monkeypatch, fault, handoff, cancelled, expect_host_none=runtime == "host_build_graph"
    )
    front, successor, cancel = Mock(_run_id=1, _terminal=False), Mock(_run_id=2), Mock()
    chip = Mock(
        launched=False,
        preparation_disposition=SimpleNamespace(name="VALIDATED_ONLY" if fault == "promote" else "NATIVE_PREPARED"),
    )
    peer_cancel = Mock()
    failure = Mock() if fault == "peer_cancel_job_failure" else None
    if failure is not None:
        failure.requested.is_set.return_value = False
    launches = []

    def activate():
        if failure is not None:
            failure.requested.is_set.return_value = True
        if not peer_cancel.called:
            launches.append(9)

    chip.activate.side_effect = activate
    if cancelled:
        error = _ChipRunCancelledBeforeLaunch("peer failed before launch")
        chip._owner_recovery_required = fault == "peer_cancel_unconfirmed"
        successor.configure_mock(_terminal=True, _finalization_abandoned=False, _finalization_error=error)
        successor.wait.side_effect = error
    worker._chip_run_for.side_effect = lambda i: SimpleNamespace(launched=True) if i == 1 else chip
    worker._submit_cancellable_l2.side_effect = [
        (front, cancel),
        RuntimeError("B submit failed") if fault in ("prepare", "unconfirmed") else (successor, peer_cancel),
    ]

    def wait(**_options):
        # Release the commands only at explicit polling boundaries.
        assert front.wait.call_count <= 8
        assert all(r.header.frame_type != FrameType.COMPLETION for r in replies)
        if front.wait.call_count == 1:
            enqueue(FrameType.TASK_STAGE, 9, b"next")
            raise TimeoutError
        if fault in ("prepare", "unconfirmed"):
            cancel.assert_called_once_with()
            if fault == "unconfirmed":
                raise TimeoutError
            return
        if handoff:
            return
        if front.wait.call_count == 2:
            chip.preparation_disposition.name = "NATIVE_PREPARED"
            enqueue(FrameType.TASK_LAUNCH, 9)
            if fault == "cancel":
                enqueue(FrameType.TASK_STAGE, 10, b"later")
                enqueue(FrameType.TASK_CANCEL, 9)
                enqueue(FrameType.TASK_CANCEL, 10)
            raise TimeoutError
        if incoming or (fault == "cancel" and not chip.abandon.called):
            raise TimeoutError

    front.wait.side_effect = wait

    def execute():
        return mpi_direct_runtime._run_executor(None, None, topology, 1, spec, worker, failure=failure)

    if fault in ("peer_cancel_unconfirmed", "peer_cancel_job_failure"):
        with pytest.raises(RuntimeError, match="retirement unconfirmed" if failure is None else "MPI job is closing"):
            execute()
        assert not launches
        assert [r.header.sequence for r in replies if r.header.frame_type == FrameType.COMPLETION] == [1]
        return
    if fault == "duplicate_launch":
        with pytest.raises(RuntimeError, match="unactivated native preparation"):
            execute()
        assert not launches
        assert [r.header.sequence for r in replies if r.header.frame_type == FrameType.COMPLETION] == [1]
        chip.abandon.assert_called_once_with()
        successor.wait.assert_called_once_with()
        return
    if fault in ("prepare", "unconfirmed"):
        with pytest.raises(RuntimeError, match="drain unconfirmed" if fault == "unconfirmed" else "B submit failed"):
            execute()
        assert front.wait.call_count == 2
        front.wait.assert_called_with(timeout=5)
        assert not any(r.header.frame_type == FrameType.COMPLETION for r in replies)
        return
    assert execute() == 0
    assert [r.payload for r in replies if r.header.frame_type == FrameType.TASK_PROGRESS] == (
        [b"", struct.pack("<Q", 9)] if fault == "promote" else [b""]
    )
    if handoff:
        assert launches == ([] if cancelled else [9])
        completions = [r for r in replies if r.header.frame_type == FrameType.COMPLETION]
        assert [r.header.sequence for r in completions] == [1, 2]
        assert struct.unpack_from("<i", completions[1].payload, 8)[0] == int(cancelled)
        worker._close_framework.assert_not_called()
        assert completions[1].payload.endswith(output.value) == (fault == "handoff")
        successor.wait.assert_called_once()
        chip.abandon.assert_not_called()
        return
    if fault == "cancel":
        chip.activate.assert_not_called()
        assert [
            (r.header.sequence, r.payload[0]) for r in replies if r.header.frame_type == FrameType.TASK_STAGE_ACK
        ] == [(9, 2), (10, 4), (9, 3), (10, 3)]
    else:
        chip.activate.assert_called_once_with()
    chip.abandon.assert_called_once_with()
    successor.wait.assert_called_once_with()


@pytest.mark.parametrize(
    "fault", ["wrong_token", "out_of_order", "duplicate", "unnegotiated", "extra", "short", "truncated_stage"]
)
def test_mpi_bad_stage_command_never_confirms_execution(monkeypatch, fault):
    digest = _mock_chip_registration(monkeypatch)
    stage = Frame(FrameHeader(FrameType.TASK_STAGE, 1, 3, 7), digest)
    activate = Frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, 1), struct.pack("<Q", 7))
    frames = [stage]
    if fault == "truncated_stage":
        frames[0] = Frame(stage.header, b"x")
    if fault == "out_of_order":
        frames.append(Frame(FrameHeader(FrameType.TASK_STAGE, 1, 3, 8), digest))
    if fault == "duplicate":
        frames.append(activate)
    if fault == "extra":
        frames.append(Frame(FrameHeader(FrameType.TASK_CANCEL, 1, 3, 7), b"extra"))
    else:
        token = 8 if fault in ("wrong_token", "out_of_order") else 7
        frames.append(
            Frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, 2), b"x" if fault == "short" else struct.pack("<Q", token))
        )
    commands = iter(frames)
    replies = []
    worker = Mock(level=2, _chip_worker=Mock(_run_slot_grant=3, _admissible_run_resource_sets=1))
    if fault != "truncated_stage":
        monkeypatch.setattr(
            remote_l3_session,
            "decode_task_payload",
            lambda _: SimpleNamespace(callable_digest=digest, args=[], config=CallConfig()),
        )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *_a, **_k: (TaskArgs(), []))
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, _worker: prefix)
    with pytest.raises((RuntimeError, ValueError), match="activation|staging|callable digest"):
        remote_l3_session._run_command_loop(
            _channel(commands, replies),
            {"session_id": 1, "worker_id": 3, "staging_grant": 3},
            worker,
            run_task=Mock(),
            poll_staging=fault != "unnegotiated",
        )
    assert [r.header.sequence for r in replies if r.header.frame_type == FrameType.COMPLETION] == (
        [1] if fault == "duplicate" else []
    )


@pytest.mark.parametrize("depth", [3, 4, 5, 8])
@pytest.mark.parametrize("cancel_middle", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_l2_deep_queue_keeps_fifo_and_releases_each_slot(monkeypatch, depth, cancel_middle, native):
    digest = _mock_chip_registration(monkeypatch)
    tokens = list(range(10, 10 + depth - 1))
    frames = [Frame(FrameHeader(FrameType.TASK, 1, 3, 1), b"front")]
    cancelled = tokens[len(tokens) // 2] if cancel_middle else None
    if cancelled is not None:
        frames.append(Frame(FrameHeader(FrameType.TASK_CANCEL, 1, 3, cancelled), b""))
    active = [token for token in tokens if token != cancelled]
    frames.extend(
        Frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, seq), struct.pack("<Q", token))
        for seq, token in enumerate(active, 2)
    )
    frames.append(Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, depth + 1), b""))
    commands = iter(frames)
    replies = []
    backings = {token: Mock() for token in tokens}
    events = []

    def materialize(payload, *_args, **_kwargs):
        events.append(payload)
        return TaskArgs(), [] if payload == b"front" else [backings[int(payload)]]

    def run_task(_worker, _target, _args, _config, sequence, *, stage_command, staged_run=None, report_progress=None):
        assert (staged_run is not None) == (native and sequence > 1)
        if sequence == 1:
            for token in tokens:
                stage_command(Frame(FrameHeader(FrameType.TASK_STAGE, 1, 3, token), str(token).encode()))
        if native and sequence <= len(active):
            token = active[sequence - 1]
            if sequence > 1:
                stage_command(Frame(FrameHeader(FrameType.TASK_PREPARE, 1, 3, token), b""))
            stage_command(Frame(FrameHeader(FrameType.TASK_LAUNCH, 1, 3, token), b""))
        events.append(sequence)

    worker = Mock(
        level=2,
        _global_node_domains={},
        _chip_worker=Mock(_run_slot_grant=depth, _admissible_run_resource_sets=depth if native else 1),
    )
    worker._submit_cancellable_l2.return_value = SimpleNamespace(_run_id=2), Mock()
    chip_run = worker._chip_run_for.return_value
    chip_run.preparation_disposition = SimpleNamespace(name="NATIVE_PREPARED")
    chip_run.launched = True
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda payload: SimpleNamespace(callable_digest=digest, args=payload, config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", materialize)
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, _worker: prefix)
    conn = _channel(commands, replies)
    remote_l3_session._run_command_loop(
        conn,
        {"session_id": 1, "worker_id": 3, "staging_grant": depth},
        worker,
        run_task=run_task,
        poll_staging=True,
    )
    assert events == [b"front", *(str(token).encode() for token in tokens), *range(1, len(active) + 2)]
    releases = [call.args[0] for call in worker.release_buffer.call_args_list]
    order = ([cancelled] if cancelled is not None else []) + active
    assert releases == [backings[token] for token in order]
    receipts = [frame for frame in replies if frame.header.frame_type == FrameType.TASK_STAGE_ACK]
    assert [frame.header.sequence for frame in receipts] == (
        tokens + ([cancelled] if cancelled is not None else []) + (active[1:] if native else [])
    )
    expected = [2] + [4] * (len(tokens) - 1) if native else [1] * len(tokens)
    assert [frame.payload[0] for frame in receipts] == (
        expected + ([3] if cancel_middle else []) + ([2] * (len(active) - 1) if native else [])
    )
    assert chip_run.activate.call_count == (len(active) if native else 0)


def test_l2_activation_refusal_retires_published_handle_and_reports_identity(monkeypatch):
    from simpler.task_interface import RunPreparationRefused  # noqa: PLC0415
    from simpler.worker import RunHandle  # noqa: PLC0415

    digest = _mock_chip_registration(monkeypatch)
    worker = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim")
    run = RunHandle(worker, 42, ())
    native = Mock(preparation_disposition=SimpleNamespace(name="VALIDATED_ONLY"))
    native.activate.side_effect = RunPreparationRefused("activation refused")
    native.wait.side_effect = RunPreparationRefused("stored refusal")
    worker._accept_l2_run(42, native, run)
    monkeypatch.setattr(worker, "_chip_worker", Mock(_run_slot_grant=2, _admissible_run_resource_sets=2))
    monkeypatch.setattr(worker, "_submit_cancellable_l2", Mock(return_value=(run, Mock())))
    backing = Mock()
    released = Mock()
    channel = mpi_direct_runtime._ExecutorChannel(None, None, Mock(worker_id=3, parent_rank=0), 1, 1.0)
    monkeypatch.setattr(channel, "_poll_command", lambda: None)
    monkeypatch.setattr(worker, "release_buffer", released)
    commands = iter(
        (
            Frame(FrameHeader(FrameType.TASK_STAGE, 1, 3, 9), digest),
            Frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, 4), struct.pack("<Q", 9)),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 5), b""),
        )
    )
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda _: SimpleNamespace(callable_digest=digest, args=[], config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *_a, **_kw: (TaskArgs(), [backing]))
    replies = []
    remote_l3_session._run_command_loop(
        _channel(commands, replies),
        {"session_id": 1, "worker_id": 3, "staging_grant": 2},
        worker,
        run_task=channel.run_l2_task,
        poll_staging=True,
    )
    assert run not in worker._accepted_run_handles and worker._chip_run_for(42) is None
    native.wait.assert_called_once()
    released.assert_called_once_with(backing)
    assert replies[-1].header.frame_type == FrameType.COMPLETION
    assert b"activation refused" in replies[-1].payload
    assert f"sequence=4 token=9 hashid={digest.hex()}".encode() in replies[-1].payload


@pytest.mark.parametrize(
    ("launched", "timeout", "retirement"),
    [
        (False, False, "ok"),
        (True, False, "ok"),
        (True, True, "ok"),
        (False, False, "task_error"),
        (True, False, "task_error"),
        (True, True, "task_error"),
        (True, False, "unknown"),
        (True, False, "unknown_activate"),
        (True, False, "unknown_cancel"),
    ],
)
@pytest.mark.parametrize("protected", [False, True])
def test_failed_front_retires_native_successor_before_closing_worker(
    monkeypatch, launched, timeout, retirement, protected
):
    digest = _mock_chip_registration(monkeypatch)
    worker = Mock(
        level=2,
        _global_node_domains={1: Mock()} if protected else {},
        _mpi_native_contexts={},
        _buffer_exports={},
        _chip_worker=Mock(_run_slot_grant=3, _admissible_run_resource_sets=3),
    )
    production = retirement in ("unknown_activate", "unknown_cancel")
    if production:
        worker._buffer_exports = {1: Mock()}
    events = []
    successor = Mock(_run_id=2)

    def wait(**options):
        if options:
            assert options["timeout"] > 0
            events.append("drain")
            if timeout:
                raise TimeoutError
        else:
            events.append("wait")
        if retirement != "ok":
            successor._terminal = True
            successor._finalization_abandoned = False
            successor._finalization_error = RuntimeError("successor lane error")
            raise successor._finalization_error

    successor.wait.side_effect = wait
    worker._submit_cancellable_l2.return_value = successor, lambda: events.append("cancel")
    native = worker._chip_run_for.return_value
    native.preparation_disposition = SimpleNamespace(name="NATIVE_PREPARED")
    native.launched = launched
    native._owner_recovery_required = retirement.startswith("unknown")
    native.abandon.side_effect = lambda: events.append("abandon")
    worker._close_framework.side_effect = lambda: events.append("close")
    worker.release_buffer.side_effect = lambda _: events.append("release")

    def run_task(*_args, stage_command, report_progress=None):
        for token in (2, 3):
            stage_command(Frame(FrameHeader(FrameType.TASK_STAGE, 1, 3, token), b"next"))
        if launched:
            stage_command(Frame(FrameHeader(FrameType.TASK_LAUNCH, 1, 3, 2), b""))
        raise RuntimeError("front task failed")

    frames = iter(
        [
            Frame(FrameHeader(FrameType.TASK, 1, 3, 1), b"front"),
            Frame(FrameHeader(FrameType.TASK_LAUNCH, 1, 3, 2), b""),
            Frame(FrameHeader(FrameType.TASK_PREPARE, 1, 3, 3), b""),
            Frame(FrameHeader(FrameType.TASK_CANCEL, 1, 3, 2), b""),
            Frame(FrameHeader(FrameType.TASK_STAGE, 1, 3, 4), b"next"),
            Frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, 2), struct.pack("<Q", 3)),
            Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b""),
        ]
    )
    if production:
        followup = (
            Frame(FrameHeader(FrameType.TASK_ACTIVATE, 1, 3, 2), struct.pack("<Q", 2))
            if retirement == "unknown_activate"
            else Frame(FrameHeader(FrameType.TASK_CANCEL, 1, 3, 2), b"")
        )
        frames = iter([next(frames), followup, Frame(FrameHeader(FrameType.SHUTDOWN, 1, 3, 3), b"")])
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda payload: SimpleNamespace(callable_digest=digest, args=payload, config=CallConfig()),
    )
    monkeypatch.setattr(
        remote_l3_session,
        "_materialize_task_args",
        lambda payload, *_args, **_kwargs: (TaskArgs(), [Mock()] if payload == b"next" else []),
    )
    monkeypatch.setattr(remote_l3_session, "_level_capture_prefix", lambda prefix, _worker: prefix)
    replies = []

    cleanup_errors = [] if production else None

    def execute():
        remote_l3_session._run_command_loop(
            _channel(frames, replies),
            {"session_id": 1, "worker_id": 3, "staging_grant": 3},
            worker,
            run_task=run_task,
            poll_staging=True,
            cleanup_errors=cleanup_errors,
        )

    if production:
        with pytest.raises(RuntimeError, match="failed staging drain"):
            execute()
        assert cleanup_errors == [successor._finalization_error]
        assert events == ["drain", "release"]
        assert [r.header.sequence for r in replies if r.header.frame_type == FrameType.COMPLETION] == [1]
        assert not any(r.payload == b"\x03" for r in replies)
        return
    if retirement == "unknown":
        with pytest.raises(RuntimeError, match="successor lane error"):
            execute()
        assert events == ["drain", "release"]  # Only the queued sibling was safe.
        assert not any(r.payload == b"\x03" for r in replies)
        return
    if protected:
        execute()
        assert [r.payload[0] for r in replies if r.header.frame_type == FrameType.TASK_STAGE_ACK] == [2, 4, 1, 3, 1]
        assert [r.header.sequence for r in replies if r.header.frame_type == FrameType.COMPLETION] == [1, 2]
        assert native.activate.call_count == int(launched)
        worker._submit_cancellable_l2.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="front task failed"):
            execute()
    retirement = ["drain"] if launched else ["abandon", "wait"]
    if timeout:
        retirement += ["cancel", "wait"]
    assert events == retirement + ["release", "release"] + ([] if protected else ["close"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
