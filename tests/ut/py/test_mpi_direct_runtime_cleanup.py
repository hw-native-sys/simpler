# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import base64
import json
import socket
import struct
import sys
import time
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

    def receive(_mpi, _world, _source, tag=None):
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
    worker._register_direct.return_value = handle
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
        worker._register_direct.assert_called_once_with(target)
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
