# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import base64
import json
import socket
import struct
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import WorkerSpec, remote_l3_session
from simpler import mpi_direct_runtime as runtime_mod
from simpler import remote_l3_protocol as wire
from simpler._worker_tree import resolve_launch_plan
from simpler.callable_identity import CallableHandle
from simpler.mpi_direct_cleanup import (
    MpiDirectCleanupLedger,
    MpiDirectCleanupReport,
    _CleanupReceiver,
    _RankCleanupReporter,
    _RankFailureDrain,
)
from simpler.mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV, _gate_recv, _gate_send
from simpler.mpi_direct_topology import MpiDirectTopology, mpi_deployment


def _topology(spec, platform="a2a3sim"):
    plan, _ = resolve_launch_plan(spec, {"platform": platform, "transport": "mpi"})
    return MpiDirectTopology.from_dict(mpi_deployment(plan))


def _subworker_spec():
    return _topology(WorkerSpec(3, children=[WorkerSpec(kind="sub")])).executor_for_rank(1)


def _chunk_view(result: bytes | memoryview) -> memoryview:
    assert isinstance(result, memoryview)
    return result


@pytest.mark.parametrize("receiving", [False, True])
def test_subworker_transfer_yields_to_failure_drain(receiving):
    spec = _subworker_spec()
    failure = _RankFailureDrain(Mock())
    mpi = Mock()
    mpi.Status.return_value.Get_count.return_value = 256
    world = Mock()
    request = world.improbe.return_value.Irecv.return_value if receiving else world.Isend.return_value

    def transfer_pending():
        failure.requested.set()
        return False

    request.Test.side_effect = transfer_pending
    channel = runtime_mod._ExecutorChannel(mpi, world, spec, 42, 1.0, failure=failure)
    with pytest.raises(RuntimeError, match="MPI job is closing"):
        if receiving:
            channel.receive_frame()
        else:
            channel.send_frame(wire.FrameHeader(wire.FrameType.CONTROL_REPLY, 42, spec.worker_id, 1), b"pending")
    channel.close()
    request.Wait.assert_not_called()
    interrupted = failure.interrupted_transfer
    assert interrupted is not None
    assert interrupted[0] is request
    assert isinstance(interrupted[1], (bytes, memoryview))
    assert len(interrupted[1]) == (256 if receiving else wire.FRAME_HEADER_BYTES + len(b"pending"))


def test_host_stage_rejects_subworker_private_images():
    stage = remote_l3_session._HostStage(Mock(), local=False)
    with pytest.raises(ValueError, match="unsupported Host stage command"):
        stage.control(wire.ControlName.OPEN_SUB_INOUT, struct.pack("<Q", 1) + b"x")
    assert not stage.views
    stage.close()


def test_single_chunk_inout_copies_input_and_closes_only_after_success():
    name = wire.ControlName
    stage = remote_l3_session._ChunkStage()
    size = wire.STAGE_CHUNK_BYTES
    token = struct.pack("<Q", 9)
    raw = bytearray(token + b"x" * size)
    for invalid in (token, bytes(raw) + b"x"):
        with pytest.raises(ValueError):
            stage.control(name.OPEN_SUB_INOUT, invalid)
    assert stage.control(name.OPEN_SUB_INOUT, memoryview(raw)) == b""
    assert stage.views[0].offset == 0 and stage.views[0].written == size
    raw[8] = 0
    assert stage.views[0].backing.storage[0] == ord("x")
    with pytest.raises(ValueError):
        stage.control(name.OPEN_SUB_INOUT, bytes(raw))
    with pytest.raises(ValueError):
        stage.control(name.CLOSE_SUB_INOUT, token)
    assert stage.views
    assert stage.control(name.CLOSE_HOST_STAGE, token) == b""
    assert not stage.views
    with pytest.raises(ValueError):
        stage.control(name.OPEN_SUB_INOUT, bytes(raw))
    token = struct.pack("<Q", 10)
    stage.control(name.OPEN_SUB_INOUT, token + b"abc")
    stage.complete = True
    stage.views[0].backing.storage[1] = ord("x")
    for invalid in (struct.pack("<Q", 9), token + b"x"):
        with pytest.raises(ValueError):
            stage.control(name.CLOSE_SUB_INOUT, invalid)
    with _chunk_view(stage.control(name.CLOSE_SUB_INOUT, token)) as result:
        assert not stage.views
        assert result == b"axc"
    with pytest.raises(ValueError):
        stage.control(name.CLOSE_SUB_INOUT, token)
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 11, 1, 0, 3, 3))
    stage.complete = True
    with pytest.raises(ValueError):
        stage.control(name.CLOSE_SUB_INOUT, struct.pack("<Q", 11))
    stage.close()


@pytest.mark.parametrize("reclamation", ["native", "unavailable", "refused"])
def test_subworker_take_releases_only_acknowledged_pages_and_rejects_replay(monkeypatch, reclamation):
    if reclamation == "unavailable":
        monkeypatch.setattr(remote_l3_session, "_create_memfd", Mock(side_effect=OSError("memfd unavailable")))
    reclaimed = False
    native_punch = remote_l3_session._punch_hole

    def reclaim(fd, offset, length):
        nonlocal reclaimed
        reclaimed = reclamation != "refused" and native_punch(fd, offset, length)
        return reclaimed

    punch = Mock(side_effect=reclaim)
    monkeypatch.setattr(remote_l3_session, "_punch_hole", punch)
    name = wire.ControlName
    stage = remote_l3_session._ChunkStage()
    size = wire.STAGE_CHUNK_BYTES
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 7, 1, 0, 128 << 20, 2))
    image = stage.views[0].backing
    image.storage[: size + 3] = b"x" * size + b"end"
    first = struct.pack("<QIQI", 7, 0, 0, size)
    last = struct.pack("<QIQI", 7, 0, size, 3)
    with pytest.raises(ValueError):
        stage.control(name.TAKE_SUB_CHUNK, first)
    stage.complete = True
    with pytest.raises(ValueError):
        stage.control(name.TAKE_SUB_CHUNK, last)
    with _chunk_view(stage.control(name.TAKE_SUB_CHUNK, first)) as data:
        assert data == b"x" * size
    punch.assert_not_called()
    for cmd in (name.TAKE_SUB_CHUNK, name.READ_HOST_STAGE):
        with pytest.raises(ValueError):
            stage.control(cmd, first)
    with _chunk_view(stage.control(name.TAKE_SUB_CHUNK, last)) as data:
        assert data == b"end"
    if image.fd is None:
        punch.assert_not_called()
        assert image.storage[:size] == b"x" * size
    else:
        punch.assert_called_once_with(image.fd, 0, size)
        assert image.storage[:size] == (bytes(size) if reclaimed else b"x" * size)
    assert stage.control(name.CLOSE_HOST_STAGE, struct.pack("<Q", 7)) == b""


@pytest.mark.parametrize("unsupported", [False, True])
def test_subworker_take_preserves_unaligned_tail(monkeypatch, unsupported):
    stage = remote_l3_session._ChunkStage()
    name = wire.ControlName
    size = wire.STAGE_CHUNK_BYTES
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 9, 1, 0, 128 << 20, 2))
    view = stage.views[0]
    view.offset = 3
    view.size = size + 4
    view.backing.storage[size - 1 : size + 7] = b"@payload"
    stage.complete = True
    if unsupported:
        monkeypatch.setattr(remote_l3_session, "_punch_hole", lambda *_: False)
    with _chunk_view(stage.control(name.TAKE_SUB_CHUNK, struct.pack("<QIQI", 9, 0, 0, size - 4))):
        pass
    with _chunk_view(stage.control(name.TAKE_SUB_CHUNK, struct.pack("<QIQI", 9, 0, size - 4, 8))) as result:
        assert result == b"@payload"
    stage.close()


def test_subworker_take_falls_back_to_private_storage_without_memfd(monkeypatch):
    def unavailable():
        raise OSError("memfd unavailable")

    monkeypatch.setattr(remote_l3_session, "_create_memfd", unavailable)
    stage = remote_l3_session._ChunkStage()
    name = wire.ControlName
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 17, 1, 0, 128 << 20, 3))
    image = stage.views[0].backing
    assert image.fd is None
    image.storage[4095:4098] = b"abc"
    stage.complete = True
    with _chunk_view(stage.control(name.TAKE_SUB_CHUNK, struct.pack("<QIQI", 17, 0, 0, 4096))) as result:
        assert result[-1] == ord("a")
    with _chunk_view(stage.control(name.TAKE_SUB_CHUNK, struct.pack("<QIQI", 17, 0, 4096, 2))) as result:
        assert result == b"bc"
    assert image.storage[4095:4098] == b"abc"
    stage.close()


def test_subworker_reuses_frame_without_aliasing_stage():
    spec = _subworker_spec()
    mpi = Mock()
    world = Mock()
    channel = runtime_mod._ExecutorChannel(mpi, world, spec, 42, 1.0, failure=_RankFailureDrain(Mock()))
    stage = remote_l3_session._ChunkStage()
    name = wire.ControlName
    size = wire.STAGE_CHUNK_BYTES
    stage.control(name.OPEN_HOST_STAGE, struct.pack("<QIIQI", 7, 1, 0, size, 3))
    chunk = struct.pack("<QIQI", 7, 0, 0, size)
    data = b"x" * size
    request = struct.pack("<III", name.WRITE_HOST_STAGE, 1, len(chunk) + size) + chunk + data
    uploaded = wire.encode_frame(wire.FrameHeader(wire.FrameType.CONTROL, 42, spec.worker_id, 3), request)
    mpi.Status.return_value.Get_count.return_value = len(uploaded)
    mpi.Status.return_value.Get_tag.return_value = runtime_mod.COMMAND_REQUEST_TAG

    def receive(buffers):
        buffers[0][:] = uploaded
        return Mock(Test=Mock(return_value=True))

    world.improbe.return_value.Irecv.side_effect = receive
    command = wire.decode_control(channel.receive_frame().payload)
    assert isinstance(command.command_bytes, memoryview)
    assert command.command_bytes.readonly
    storage = command.command_bytes.obj
    stage.control(command.control_name, command.command_bytes)
    stage.complete = True
    with _chunk_view(stage.control(name.READ_HOST_STAGE, chunk)) as result:
        channel.send_stage_read(4, name.READ_HOST_STAGE, result)
    sent = world.Isend.call_args.args[0][0]
    assert sent.obj is storage
    payload = wire.encode_control_reply(4, name.READ_HOST_STAGE, 1, 0, "", data)
    assert sent == wire.encode_frame(wire.FrameHeader(wire.FrameType.CONTROL_REPLY, 42, spec.worker_id, 4), payload)
    sent[-1] = 0
    assert stage.control(name.READ_HOST_STAGE, chunk) == data
    stage.close()


def test_subworker_releases_chunk_before_next_receive(monkeypatch):
    spec = SimpleNamespace(worker_id=1, public_worker_id=1, host="localhost", rank=1, comm_profile="sim")
    size = wire.STAGE_CHUNK_BYTES
    token = 7

    class Channel:
        previous = None
        replies = 0

        def receive_frame(self):
            assert self.previous is None or self.previous() is None
            if self.replies == 0:
                name = wire.ControlName.OPEN_HOST_STAGE
                data = struct.pack("<QIIQI", token, 1, 0, size, 1)
            elif self.replies == 1:
                name = wire.ControlName.WRITE_HOST_STAGE
                data = struct.pack("<QIQI", token, 0, 0, size) + bytes(size)
            else:
                return wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 42, 1, 0), b"")
            payload = struct.pack("<III", name, 1, len(data)) + data
            frame = wire.Frame(wire.FrameHeader(wire.FrameType.CONTROL, 42, 1, self.replies + 1), payload)
            self.previous = weakref.ref(frame)
            return frame

        def send_frame(self, header, payload):
            if header.frame_type == wire.FrameType.CONTROL_REPLY:
                assert struct.unpack_from("<i", payload, 16)[0] == 0
                self.replies += 1

        def close(self):
            pass

    channel = Channel()
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", lambda *_args, **_kwargs: channel)
    topology = SimpleNamespace(heartbeat_interval_s=1)
    assert runtime_mod._run_subworker_executor(None, None, topology, 42, spec, None, None) == 0
    assert channel.replies == 2


def test_a2a3_fatal_run_notifies_controller_before_device_close(monkeypatch):
    host = "127.0.0.1"
    topology = _topology(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), "a2a3")
    ledger = MpiDirectCleanupLedger(topology, "job", 42)
    digest = bytes(32)
    handle = CallableHandle("sha256:" + digest.hex(), "CHIP_CALLABLE", "LOCAL_CHIP")
    target = object()
    monkeypatch.setattr(remote_l3_session, "_prepare_chip_callable", lambda *_: target)

    def control(sequence, name, command):
        payload = struct.pack("<III", name, 1, len(command)) + command
        return wire.encode_frame(wire.FrameHeader(wire.FrameType.CONTROL, 42, 0, sequence), payload)

    key = wire.RemoteRegistryTarget.REMOTE_CHIP_WORKER, wire.CallableKind.CHIP_CALLABLE, digest
    prepare = control(
        1, wire.ControlName.PREPARE_REGISTER_CALLABLE, wire.encode_register_callable_command(*key, 1, b"")
    )
    commit = control(2, wire.ControlName.COMMIT_REGISTER_CALLABLE, wire.encode_digest_callable_command(*key))
    # One TASK with the default CallConfig and empty arguments.
    payload = digest + bytes(struct.calcsize("<8iI")) + bytes(struct.calcsize("<5I"))
    task = wire.encode_frame(wire.FrameHeader(wire.FrameType.TASK, 42, 0, 3), payload)
    status = SimpleNamespace(Get_tag=lambda: runtime_mod.COMMAND_REQUEST_TAG)
    incoming = iter([(status, frame) for frame in (prepare, commit, task)])

    def receive(_mpi, _world, _source, tag=None, _frames=None):
        return next(incoming) if tag is None else None

    monkeypatch.setattr(runtime_mod, "_receive_frame", receive)
    error = RuntimeError("fatal device error")
    run = SimpleNamespace(
        _run_id=1,
        _terminal=True,
        _finalization_abandoned=False,
        _finalization_error=error,
        wait=Mock(side_effect=error),
    )
    worker = Mock(
        level=2,
        _mpi_staging_grant=1,
        _chip_worker=SimpleNamespace(_run_slot_grant=1),
        _global_node_domains={},
        _mpi_native_contexts={},
        _buffer_exports={},
    )
    worker.register.return_value = handle
    worker._submit_cancellable_l2.return_value = run, Mock()
    worker._chip_run_for.return_value = SimpleNamespace(_owner_recovery_required=False)
    with _CleanupReceiver(host, "token", ledger) as receiver:
        root, chip = [_RankCleanupReporter(host, receiver.port, "token", r) for r in ledger.snapshot().values()]
        controller = _RankFailureDrain(root)
        controller.start(watch_deadline=time.monotonic() + 5)

        def close_device():
            # The controller must stop timing the outstanding command even if reset blocks.
            assert receiver.wait_for_failure(0)
            assert controller.requested.wait(2)
            assert ledger.snapshot()[1].cleanup == "unknown"

        worker._close_framework.side_effect = close_device
        try:
            with pytest.raises(RuntimeError, match="fatal device error"):
                runtime_mod._run_executor(
                    SimpleNamespace(Exception=OSError, BYTE=object()),
                    Mock(),
                    topology,
                    42,
                    topology.executors[0],
                    worker,
                    chip,
                    failure=_RankFailureDrain(chip),
                )
        finally:
            controller.close()
        worker.register.assert_called_once_with(target)
        worker._close_framework.assert_called_once()
        assert receiver.failure and "fatal device error" in receiver.failure
        assert ledger.snapshot()[1].cleanup == "succeeded"


_ROOT, _OWN, _OTHER = "192.0.2.10", "192.0.2.20", "192.0.2.21"


@pytest.mark.parametrize("launcher_rank", [0, 1], ids=["chip", "cpu"])
@pytest.mark.parametrize(
    ("hosts", "local", "expected_error"),
    [
        pytest.param((_ROOT, _OWN, _OTHER), [_OWN, _OTHER], "one IP address per physical host", id="aliases"),
        pytest.param((_ROOT, _OWN, _OTHER), ["192.0.2.30"], "not assigned", id="no-match"),
        pytest.param((_ROOT, _OWN, _OTHER), [_ROOT], "not assigned", id="controller-only"),
        pytest.param((_ROOT, _OWN, _OTHER), [_OTHER], "not assigned", id="other-rank-only"),
        pytest.param((_ROOT, _OWN, _OTHER), [_OWN], None, id="own-address"),
        pytest.param((_ROOT, "127.0.0.2", _OTHER), [_ROOT], "not assigned", id="unassigned-child"),
        pytest.param((_OWN, _OWN, _OWN), [_OTHER], "not assigned", id="single-host"),
    ],
)
def test_executor_checks_all_hosts_before_mpi_join(monkeypatch, launcher_rank, hosts, local, expected_error):
    root, own, other = hosts
    chip, cpu = (own, other) if launcher_rank == 0 else (other, own)
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [root])
    topology = _topology(
        WorkerSpec(
            3,
            host=root,
            children=[WorkerSpec(2, host=chip, device_id=0), WorkerSpec(kind="sub", host=cpu, worker_id=7)],
        )
    )
    manifest = topology.runtime_manifest(42)
    manifest.update(startup_timeout_s=5, session_timeout_s=5)
    data = base64.urlsafe_b64encode(json.dumps(manifest).encode()).decode()
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: local)
    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "token")
    monkeypatch.setattr(runtime_mod, "_launcher_rank", lambda: launcher_rank)

    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(5)
        host, port = listener.getsockname()
        rank = pool.submit(runtime_mod.run_runtime, data, startup_host=host, startup_port=port)
        with listener.accept()[0] as peer:
            deadline = time.monotonic() + 5
            report = _gate_recv(peer, deadline)
            # Stop at the gate before admitting any device.
            _gate_send(peer, {"token": "token", "state": "failed", "error": "stop at gate", "cleanup_timeout_s": 5})
            assert _gate_recv(peer, deadline)["state"] == "cleaned"
        if expected_error:
            assert report["state"] == "failed"
            error = str(report["error"])
            assert own in error
            if expected_error == "one IP address per physical host":
                assert other in error and root not in error
            else:
                assert f"rank {launcher_rank + 1}" in error
            with pytest.raises(ValueError, match=expected_error):
                rank.result(timeout=5)
        else:
            assert report["state"] == "ready"
            with pytest.raises(RuntimeError, match="stop at gate"):
                rank.result(timeout=5)


@pytest.mark.parametrize("resources_remain", [False, True])
def test_l2_reports_rollback_when_gate_rejects_startup(monkeypatch, resources_remain):
    topology = _topology(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]))
    worker = SimpleNamespace(
        init=Mock(),
        close=Mock(),
        _has_live_resources=lambda: resources_remain,
    )

    def reject(*_args, cleanup, **_kwargs):
        cleanup()
        raise RuntimeError("startup gate rejected rank")

    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "token")
    monkeypatch.setattr(runtime_mod, "_launcher_rank", lambda: 0)
    monkeypatch.setattr(runtime_mod, "_assert_native_wire_constants", lambda: None)
    monkeypatch.setattr(runtime_mod, "_create_rank_worker", lambda *_args: worker)
    monkeypatch.setattr(runtime_mod, "_pre_mpi_gate", reject)
    ledger = MpiDirectCleanupLedger(topology, "job", 42)
    with _CleanupReceiver("127.0.0.1", "token", ledger) as receiver:
        manifest = topology.runtime_manifest(42)
        manifest["cleanup_report"] = {"job_id": "job", "port": receiver.port}
        data = base64.urlsafe_b64encode(json.dumps(manifest).encode("utf-8")).decode("ascii")
        with pytest.raises(RuntimeError, match="startup gate rejected rank"):
            runtime_mod.run_runtime(data, startup_host="127.0.0.1", startup_port=1)

    worker.init.assert_not_called()
    worker.close.assert_called_once()
    report = ledger.snapshot()[1]
    assert report.sequence == 2
    assert report.command == "not_observed"
    assert report.cleanup == ("failed" if resources_remain else "succeeded")
    assert bool(report.failures) == resources_remain
    assert ledger.snapshot()[0].cleanup == "unknown"


@pytest.mark.parametrize("buffer_fails", [False, True])
@pytest.mark.parametrize("worker_fails", [False, True])
def test_fatal_command_error_is_independent_of_release_result(monkeypatch, buffer_fails, worker_fails):
    topology = _topology(WorkerSpec(4, children=[WorkerSpec(3, children=[WorkerSpec(kind="sub")])]))
    command_error = RuntimeError("controller SLR3 frame identity mismatch")

    def loop(*_args, cleanup_errors=None, cancellation):
        if buffer_fails and cleanup_errors is not None:
            cleanup_errors.append(RuntimeError("buffer release failed"))
        raise command_error

    monkeypatch.setitem(sys.modules, "simpler.remote_l3_session", SimpleNamespace(_run_command_loop=loop))
    channel = Mock(shutdown_observed=False)
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", Mock(return_value=channel))
    worker = Mock(close=Mock(side_effect=RuntimeError("worker release failed") if worker_fails else None))
    records = []
    reporter = _RankCleanupReporter("127.0.0.1", 1, "token", MpiDirectCleanupReport("job", 1, 1, 0, "L3"))
    monkeypatch.setattr(reporter, "_send", records.append)

    with pytest.raises(RuntimeError) as raised:
        runtime_mod._run_executor(None, None, topology, 1, topology.executors[0], worker, reporter)
    assert raised.value is command_error
    worker.close.assert_called_once()
    channel.close.assert_called_once()
    assert len(records) == 1
    report = records[0]
    assert report.command == "not_observed"
    assert report.cleanup == ("failed" if buffer_fails or worker_fails else "succeeded")
    assert all("identity mismatch" not in failure for failure in report.failures)
    assert any("buffer release failed" in failure for failure in report.failures) == buffer_fails
    assert any("worker release failed" in failure for failure in report.failures) == worker_fails
