# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""MPI endpoint ownership across facade teardown and caller descriptor closure."""

import gc
import os
import queue
import shutil
import subprocess
import sys
import threading
from contextlib import ExitStack
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from _task_interface import MAX_RING_DEPTH, _MpiDirectTag, _MpiDirectTransportHub, _Worker
from simpler import mpi_direct_runtime as runtime
from simpler import remote_l3_protocol as wire
from simpler.mpi_chip_progress import MpiChipProgress
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_limits import MAX_FRAME_BYTES


def test_native_worker_owns_heap_descriptors_independently_of_the_python_caller():
    with ExitStack() as caller:
        fds = []
        for index in range(MAX_RING_DEPTH):
            fd = os.memfd_create(f"mpi-worker-lifetime-{index}")
            caller.callback(os.close, fd)
            os.ftruncate(fd, 65536)
            fds.append(fd)
        native = _Worker(3, 65536, fds)
        retained = native._shared_heap_fds()
        assert len(retained) == len(fds)
        assert all(src != dup and os.fstat(src).st_ino == os.fstat(dup).st_ino for src, dup in zip(fds, retained))
    for fd in retained:
        assert os.fstat(fd).st_size == 65536
    del native
    gc.collect()
    for fd in retained:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_partial_heap_registration_preserves_caller_owned_descriptors():
    with ExitStack() as caller:
        fds = []
        for index in range(MAX_RING_DEPTH):
            fd = os.memfd_create(f"mpi-worker-partial-{index}")
            caller.callback(os.close, fd)
            os.ftruncate(fd, 15 if index == MAX_RING_DEPTH - 1 else 65536)
            fds.append(fd)
        with pytest.raises(ValueError, match="shared backing does not cover"):
            _Worker(3, 65536, fds)
        assert [os.fstat(fd).st_size for fd in fds] == [65536] * (MAX_RING_DEPTH - 1) + [15]


@pytest.mark.parametrize("role", ["sub", "chip", "l3"])
@pytest.mark.parametrize("explicit_close", [False, True])
def test_rank_route_survives_caller_handle_release_through_worker_shutdown(role, explicit_close):
    session, rank = 17, 1
    route = (1 << 30) if role == "sub" else 0
    flags = {"sub": wire.HELLO_FEATURE_REMOTE_SUB, "chip": wire.HELLO_FEATURE_REMOTE_CHIP, "l3": 0}[role]
    native = _Worker(3 if role != "l3" else 4, 65536)
    hub = _MpiDirectTransportHub(MAX_FRAME_BYTES)
    hub.register_route(route, rank, session, "sim")
    hello = wire.HelloPayload(session, route, wire.PROTOCOL_VERSION, "sim", flags, wire.ReadyState.READY)
    hub.deliver(
        rank,
        int(_MpiDirectTag.LIFECYCLE.value),
        wire.encode_frame(wire.FrameHeader(wire.FrameType.HELLO, session, route, 0), wire.encode_hello(hello)),
    )
    if role == "sub":
        native.add_mpi_sub_worker(0, session, hub, 5, 5)
    else:
        native.add_remote_l3_mpi(0, session, "mpi", hub, 5, 5, 2 if role == "chip" else 3)
    native.init()
    if explicit_close:
        native.close()
        frame = hub.poll_outbound(0)
        assert frame is not None
        _, dest, tag, encoded = frame
        assert dest == rank and tag == _MpiDirectTag.LIFECYCLE
        assert wire.decode_frame(encoded).header.frame_type == wire.FrameType.SHUTDOWN
    else:
        del hub
        gc.collect()
        del native
        gc.collect()


@pytest.mark.parametrize("grant", [1, 2])
def test_mpi_chip_cancellation_reaches_its_bound_native_word_and_strong_completion(grant):
    native = Mock()
    native.launched = True
    native._execution_ended = False
    native.lease_identity = (0, 1, 11)
    native.done.return_value = False
    run = Mock()
    worker = Mock()
    worker._chip_worker = SimpleNamespace(admissible_run_resource_sets=grant)
    worker._stage_mpi_chip_task.return_value = (run, native)
    frames = []
    conn = SimpleNamespace(send_frame=lambda h, p: frames.append(wire.Frame(h, p)))
    progress = MpiChipProgress(worker, conn, {"session_id": 1, "worker_id": 0}, grant)
    progress.stage(11, False, None, None, None, [], [], dispatch=None)
    native.enable_peer_cancel.assert_called_once()
    progress.cancel(12)
    native.request_peer_cancel.assert_not_called()
    progress.cancel(11)
    native.request_peer_cancel.assert_called_once()
    progress.poll()
    assert not run.wait.called
    assert [frame.header.frame_type for frame in frames] == ([wire.FrameType.TASK_PROGRESS] if grant > 1 else [])
    native.done.return_value = True
    native._execution_ended = True
    progress.poll()
    run.wait.assert_called_once()
    assert frames[-1].header.frame_type == wire.FrameType.COMPLETION
    assert frames[-1].payload == wire.encode_completion(11, 0, "", grant if grant > 1 else 0)
    assert not progress.tasks


def test_terminal_send_failure_preserves_transport_error_and_does_not_retire_twice():
    worker, conn = Mock(), Mock()
    conn.send_frame.side_effect = ConnectionError("rank is gone")
    progress = MpiChipProgress(worker, conn, {"session_id": 3, "worker_id": 1}, 1)
    run, native = Mock(), Mock()
    worker._stage_mpi_chip_task.return_value = (run, native)
    native.launched = True
    native.done.return_value = True
    native._execution_ended = True
    progress.stage(4, False, None, None, None, [], [], dispatch=None)
    with pytest.raises(ConnectionError, match="rank is gone"):
        progress.poll()
    run.wait.assert_called_once()
    conn.send_frame.assert_called_once()
    assert not progress.tasks


@pytest.mark.parametrize(
    ("grant", "fault", "message"),
    [
        (1, None, ""),
        (2, None, ""),
        (2, "route", "identity mismatch"),
        (2, "budget", "pending frame budget"),
        (1, "timeout", "session deadline"),
    ],
)
def test_explicit_observation_drives_chip_on_owner_while_parent_control_remains_live(
    monkeypatch, grant, fault, message
):
    owner = threading.get_ident()
    entered, heartbeat, cancelled = threading.Event(), threading.Event(), threading.Event()
    requests = queue.Queue()
    replies = []

    def reply(tag, data, _timeout):
        if tag == runtime.HEALTH_TAG:
            if entered.is_set():
                heartbeat.set()
        else:
            replies.append(wire.decode_frame(data))

    channel = runtime._ExecutorFrameChannel(
        None,
        None,
        MpiDirectTopology.local("a2a3sim", device_ids=(0,)).executors[0],
        7,
        0.01,
        progress=cast(runtime._ControllerProgress, SimpleNamespace(parent_requests=requests, reply_to_parent=reply)),
        max_pending_frame_bytes=1 if fault == "budget" else MAX_FRAME_BYTES,
    )
    run, native, worker = Mock(), Mock(), Mock()
    native.launched = True
    native.done.return_value = False
    native._execution_ended = False
    native.lease_identity = (0, 1, 11)
    worker._chip_worker.admissible_run_resource_sets = grant
    worker._stage_mpi_chip_task.return_value = (run, native)
    queue_ = MpiChipProgress(worker, channel, {"session_id": 7, "worker_id": 0}, grant)
    backing = object()
    queue_.stage(11, False, None, None, None, [], [backing], dispatch=None)
    native.enable_peer_cancel.assert_called_once()

    def submit(kind, seq, route=0):
        frame = wire.encode_frame(wire.FrameHeader(kind, 7, route, seq), b"")
        requests.put((SimpleNamespace(Get_tag=lambda: runtime.COMMAND_REQUEST_TAG), frame))

    cancel = queue_.cancel

    def track_cancel(seq):
        accepted = cancel(seq)
        if accepted:
            assert threading.get_ident() != owner
            native.request_peer_cancel.assert_called_once()
            cancelled.set()
        return accepted

    monkeypatch.setattr(queue_, "cancel", track_cancel)
    if fault == "timeout":
        monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: 100 if heartbeat.is_set() else 0))

    def block_on_driver():
        assert threading.get_ident() == owner
        entered.set()
        assert heartbeat.wait(5), "no rank heartbeat while device wait held the owner"
        assert not run.wait.called and not worker.release_buffer.called
        assert not any(r.header.frame_type == wire.FrameType.COMPLETION for r in replies)
        if fault == "route":
            submit(wire.FrameType.TASK_CANCEL, 11, route=9)
        elif fault == "budget":
            submit(wire.FrameType.TASK, 12)
        elif fault is None:
            submit(wire.FrameType.TASK, 12)
            submit(wire.FrameType.TASK_CANCEL, 12)
            submit(wire.FrameType.TASK_CANCEL, 11)
        assert cancelled.wait(5), "driver did not receive cancellation during explicit observation"
        native._execution_ended = True
        return True

    native.wait.side_effect = block_on_driver
    channel._start_health()
    try:
        queue_.poll()
        native.wait.assert_not_called()
        queue_.observe(11)
        queue_.poll()
        native.wait.assert_called_once()
        run.wait.assert_called_once()
        worker.release_buffer.assert_called_once_with(backing)
        assert not queue_.tasks
        assert [r.payload[0] for r in replies if r.header.frame_type == wire.FrameType.TASK_PROGRESS] == (
            [1, 3] if grant > 1 else []
        )
        completions = [r for r in replies if r.header.frame_type == wire.FrameType.COMPLETION]
        assert len(completions) == 1
        assert int.from_bytes(completions[0].payload[8:12], "little") == int(fault is not None)
        assert message.encode() in completions[0].payload
        if fault is None:
            deferred = [channel.receive_frame().header for _ in range(2)]
            assert [(r.frame_type, r.sequence) for r in deferred] == [
                (wire.FrameType.TASK, 12),
                (wire.FrameType.TASK_CANCEL, 12),
            ]
            assert not channel.has_command()
        else:
            with pytest.raises((RuntimeError, TimeoutError, BufferError), match=message):
                channel.has_command()
            with pytest.raises((RuntimeError, TimeoutError, BufferError), match=message):
                channel.receive_frame()
    finally:
        channel.close()


def test_stage_arriving_during_execution_poll_precedes_blocking_observation():
    requests = queue.Queue()
    receipts = []
    transport = SimpleNamespace(
        parent_requests=requests,
        reply_to_parent=lambda tag, data, timeout: receipts.append(wire.decode_frame(data)),
    )
    channel = runtime._ExecutorFrameChannel(
        None,
        None,
        MpiDirectTopology.local("a2a3sim", device_ids=(0,)).executors[0],
        7,
        1,
        progress=cast(runtime._ControllerProgress, transport),
    )
    worker, first, second = Mock(), Mock(), Mock()
    worker._chip_worker.admissible_run_resource_sets = 2
    worker._stage_mpi_chip_task.side_effect = [(Mock(), first), (Mock(), second)]
    first.launched, first._execution_ended, first.lease_identity = True, False, (0, 1, 11)
    second.launched, second._execution_ended, second.lease_identity = False, False, (1, 1, 12)
    second.preparation_disposition.value = 2
    second.done.return_value = False
    progress = MpiChipProgress(worker, channel, {"session_id": 7, "worker_id": 0}, 2)
    progress.stage(11, False, None, None, None, [], [], dispatch=None)
    progress.observe(11)

    def publish_stage():
        frame = wire.encode_frame(wire.FrameHeader(wire.FrameType.TASK_STAGE, 7, 0, 12), b"")
        requests.put((SimpleNamespace(Get_tag=lambda: runtime.COMMAND_REQUEST_TAG), frame))
        return False

    first.done.side_effect = publish_stage
    progress.poll()
    first.wait.assert_not_called()
    assert channel.has_command()
    frame = channel.receive_frame()
    assert frame.header.frame_type == wire.FrameType.TASK_STAGE
    progress.stage(frame.header.sequence, True, None, None, None, [], [], dispatch=None)
    assert receipts[-1].header.sequence == 12 and receipts[-1].payload[:2] == bytes((0, 2))

    def finish_first():
        first._execution_ended = True
        return True

    first.done.side_effect = None
    first.done.return_value = False
    first.wait.side_effect = finish_first
    progress.poll()
    first.wait.assert_called_once()
    assert receipts[-1].header.frame_type == wire.FrameType.COMPLETION
    assert receipts[-1].header.sequence == 11
    assert list(progress.tasks) == [12]


def _rank_sequence_probe():
    from mpi4py import MPI  # noqa: PLC0415
    from simpler.mpi_direct_runtime import COMMAND_REQUEST_TAG, _ExecutorFrameChannel  # noqa: PLC0415

    world = MPI.COMM_WORLD
    cases = (
        (wire.FrameType.TASK, 10, 0, b"first", None),
        (wire.FrameType.TASK_STAGE, 11, 0, b"second", None),
        (wire.FrameType.TASK_ACTIVATE, 11, 0, b"", None),
        (wire.FrameType.TASK_CANCEL, 10, 0, b"", None),
        (wire.FrameType.TASK, 10, 0, b"stale", "reused an MPI command sequence"),
        (wire.FrameType.TASK, 12, 9, b"wrong rank", "identity mismatch"),
        (wire.FrameType.TASK, 12, 0, b"third", None),
    )
    if world.rank == 0:
        for kind, sequence, owner, payload, _ in cases:
            frame = wire.encode_frame(wire.FrameHeader(kind, 7, owner, sequence), payload)
            world.Send([frame, MPI.BYTE], dest=1, tag=COMMAND_REQUEST_TAG)
    else:
        endpoint = _ExecutorFrameChannel(
            MPI, world, MpiDirectTopology.local("a2a3sim", device_ids=(0,)).executors[0], 7, 1
        )
        native = Mock()
        native.launched = False
        native._execution_ended = False
        native.lease_identity = (0, 1, 11)
        native.preparation_disposition.value = 1
        native.done.return_value = False
        worker = Mock()
        worker._chip_worker.admissible_run_resource_sets = 2
        worker._stage_mpi_chip_task.return_value = (Mock(), native)
        receipts = []
        queue = MpiChipProgress(
            worker,
            SimpleNamespace(send_frame=lambda h, p: receipts.append(wire.Frame(h, p))),
            {"session_id": 7, "worker_id": 0},
            2,
        )
        for kind, sequence, _, payload, error in cases:
            if error:
                with pytest.raises(RuntimeError, match=error):
                    endpoint.receive_frame()
            else:
                received = endpoint.receive_frame()
                assert (received.header.frame_type, received.header.sequence, received.payload) == (
                    kind,
                    sequence,
                    payload,
                )
                if kind == wire.FrameType.TASK_STAGE:
                    queue.stage(sequence, True, None, None, None, [], [], dispatch=None)
                    assert receipts[-1].payload[:2] == b"\x00\x01"
                    native.preparation_disposition.value = 2
                elif kind == wire.FrameType.TASK_ACTIVATE:
                    queue.activate(sequence)
                    queue.poll()
                    assert receipts[-1].payload[:2] == b"\x00\x02"
                    assert queue.tasks[sequence].activated
                    native.activate.assert_called_once()
                elif kind == wire.FrameType.TASK_CANCEL:
                    queue.cancel(sequence)
                    native.request_peer_cancel.assert_not_called()
        native.launched = True
        native._execution_ended = True
        native.done.return_value = True
        queue.poll()
        assert not queue.tasks
        assert [r.header.sequence for r in receipts] == [11] * 5
        assert receipts[-1].header.frame_type == wire.FrameType.COMPLETION

    world.Barrier()
    # The parent issues cancellation only after a real heartbeat from the blocked chip rank.
    if world.rank == 0:
        status = MPI.Status()
        message = world.mprobe(source=1, tag=runtime.HEALTH_TAG, status=status)
        heartbeat = bytearray(status.Get_count(MPI.BYTE))
        message.Recv([heartbeat, MPI.BYTE])
        assert wire.decode_frame(bytes(heartbeat)).header.frame_type == wire.FrameType.HEALTH
        frame = wire.encode_frame(wire.FrameHeader(wire.FrameType.TASK_CANCEL, 7, 0, 17), b"")
        world.Send([frame, MPI.BYTE], dest=1, tag=COMMAND_REQUEST_TAG)
    else:
        endpoint = _ExecutorFrameChannel(
            MPI, world, MpiDirectTopology.local("a2a3sim", device_ids=(0,)).executors[0], 7, 0.01
        )
        owner = threading.get_ident()
        cancelled = threading.Event()

        def chip_wait():
            assert threading.get_ident() == owner
            endpoint._start_health()
            assert cancelled.wait(5), "MPI cancel did not reach a blocked owner"
            return True

        def chip_cancel(sequence):
            assert threading.get_ident() != owner and sequence == 17
            cancelled.set()
            return True

        try:
            assert endpoint.wait_for_chip_observation(chip_wait, chip_cancel, lambda: None) == (True, None)
        finally:
            endpoint.close()


def test_two_mpi_ranks_reject_replay_and_wrong_route_before_submission():
    mpirun = shutil.which("mpiexec") or shutil.which("mpirun")
    if not mpirun:
        return pytest.skip("MPI launcher is unavailable")
    pytest.importorskip("mpi4py")
    source = f"import runpy; runpy.run_path({__file__!r})['_rank_sequence_probe']()"
    subprocess.run([mpirun, "-n", "2", sys.executable, "-c", source], check=True, timeout=30)
