# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415 -- bootstrap tests import optional native dependencies at point of use
import dataclasses
import json
import socket
import struct
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from simpler import mpi_direct_runtime as runtime
from simpler import mpi_direct_supervisor as supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.startup_preparation import NodeStartupHook


def topology():
    return MpiDirectTopology.from_dict(
        {
            "controller_host": "127.0.0.1",
            "executor_ranks": [
                {"rank": 1, "worker_id": 0, "host": "127.0.0.1", "platform": "a2a3sim", "enable_sdma": True}
            ],
        }
    )


def test_bootstrap_stream_transfers_bytes_larger_than_gate():
    from simpler.mpi_direct_bootstrap import encode_startup, receive_startup, send_startup

    record = {"startup_artifacts": [{"payload": bytes(range(256)) * 2048}], "parameters": {"x": 1}}
    payload = encode_startup(record)
    left, right = socket.socketpair()
    with left, right:
        errors = []

        def send():
            try:
                send_startup(left, payload, time.monotonic() + 5)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=send)
        thread.start()
        assert receive_startup(right, time.monotonic() + 5) == record
        thread.join(5)
        assert not thread.is_alive() and not errors


def test_direct_startup_checks_artifact_count_before_encoding_and_installing(monkeypatch):
    from simpler import startup_preparation
    from simpler.mpi_direct_bootstrap import encode_startup
    from simpler.startup_artifacts import MAX_ARTIFACTS

    descriptions = [{}] * (MAX_ARTIFACTS + 1)
    install = Mock()
    monkeypatch.setattr(startup_preparation, "install_startup_artifacts", install)
    with pytest.raises(ValueError, match="artifact count exceeds limit"):
        encode_startup({"startup_artifacts": descriptions})
    with pytest.raises(ValueError, match="artifact count exceeds limit"):
        startup_preparation._install_node_artifacts(descriptions)
    install.assert_not_called()


def test_bootstrap_rejects_oversized_frame_before_reading_body():
    from simpler.mpi_direct_bootstrap import MAX_STARTUP_BYTES, receive_startup

    left, right = socket.socketpair()
    with left, right:
        left.sendall(struct.pack("!Q32s", MAX_STARTUP_BYTES + 1, b"0" * 32))
        with pytest.raises(ValueError, match="length"):
            receive_startup(right, time.monotonic() + 1)


def test_bootstrap_rejects_hash_mismatch():
    from simpler.mpi_direct_bootstrap import receive_startup

    left, right = socket.socketpair()
    with left, right:
        left.sendall(struct.pack("!Q32s", 2, b"0" * 32) + b"{}")
        with pytest.raises(ValueError, match="digest"):
            receive_startup(right, time.monotonic() + 1)


def test_executor_bootstrap_stages_before_init(monkeypatch):
    from simpler import remote_l3_session, startup_preparation
    from simpler.remote_l3_protocol import CallableKind

    events = []
    worker = SimpleNamespace(init=lambda **kw: events.append(("init", kw)))
    handle = object()
    monkeypatch.setattr(
        startup_preparation, "_install_node_artifacts", lambda x: events.append("artifacts") or {"abc": "root"}
    )
    monkeypatch.setattr(
        remote_l3_session,
        "_install_manifest_inner_registry",
        lambda m, w: events.append("registry") or {(CallableKind.CHIP_CALLABLE, b"abc"): handle},
    )
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda m: {})

    def hook(desc, context):
        events.append("hook")
        assert context.rank == 0
        assert context.chip_handles == {b"abc".hex(): handle}
        return "state"

    monkeypatch.setattr(startup_preparation, "_invoke_node_hook", hook)
    state = runtime._prepare_executor(worker, topology().executors[0], {}, 123)
    assert state[2] == "state"
    assert events == ["artifacts", "registry", "hook", ("init", {"_startup_deadline": 123})]
    assert topology().executors[0].enable_sdma is True


@pytest.mark.parametrize("drained", [False, True])
def test_hook_close_requires_proven_worker_drain(monkeypatch, drained):
    events = []
    worker = SimpleNamespace(close=lambda: events.append("worker"), _has_live_resources=lambda: not drained)
    hook = SimpleNamespace(close=lambda: events.append("hook"))
    if drained:
        runtime._close_executor_resources(worker, hook)
        assert events == ["worker", "hook"]
    else:
        with pytest.raises(RuntimeError, match="unconfirmed"):
            runtime._close_executor_resources(worker, hook)
        assert events == ["worker"]


def test_authenticated_gate_serves_record_then_waits_for_ready():
    from simpler.mpi_direct_bootstrap import encode_startup, receive_startup
    from simpler.mpi_direct_protocol import _gate_recv, _gate_send

    topo = topology()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    port = listener.getsockname()[1]
    errors = []

    def serve():
        try:
            supervisor._startup_gate(
                topo,
                "secret",
                listener,
                Mock(poll=lambda: None),
                {0: encode_startup({"parameters": {"hello": "world"}})},
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve)
    thread.start()
    deadline = time.monotonic() + 5
    with socket.create_connection(("127.0.0.1", port)) as peer:
        _gate_send(peer, {"token": "secret", "rank": 0, "state": "bootstrap"})
        assert _gate_recv(peer, deadline)["state"] == "bootstrap"
        assert receive_startup(peer, deadline) == {"parameters": {"hello": "world"}}
    peers = [socket.create_connection(("127.0.0.1", port)) for _ in range(2)]
    try:
        for rank, peer in enumerate(peers):
            _gate_send(peer, {"token": "secret", "rank": rank, "state": "ready"})
        for peer in peers:
            assert _gate_recv(peer, deadline)["state"] == "go_mpi"
    finally:
        for peer in peers:
            peer.close()
    thread.join(5)
    assert not thread.is_alive() and not errors


def test_executor_forwards_bootstrap_registry_and_completion(monkeypatch):
    import sys

    captured = {}
    callback = Mock()
    hook = SimpleNamespace(task_completed=callback, close=Mock())
    worker = SimpleNamespace(close=Mock(), _has_live_resources=lambda: False)

    def loop(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setitem(sys.modules, "simpler.remote_l3_session", SimpleNamespace(_run_command_loop=loop))
    monkeypatch.setattr(runtime, "_ExecutorFrameChannel", lambda *args, **kwargs: SimpleNamespace(close=Mock()))
    inner, dispatch = {"inner": 1}, {"dispatch": 1}
    assert (
        runtime._run_executor(
            None, None, topology(), 1, topology().executors[0], worker, startup_state=(dispatch, inner, hook)
        )
        == 0
    )
    assert captured["args"][3:5] == (inner, dispatch)
    assert captured["kwargs"]["task_completed"] == callback
    hook.close.assert_called_once()


def test_controller_worker_installs_initial_registry(monkeypatch):
    from simpler import remote_l3_session
    from simpler import worker as worker_mod

    context = object.__new__(runtime.MpiDirectControllerContext)
    context.topology = SimpleNamespace(controller_level=4, endpoint_owners=())
    context._startup_record = {"parameters": {"x": 1}, "inner_l3_worker": []}
    context.startup_registry = {}
    context.attach = Mock()
    worker = object()
    monkeypatch.setattr(worker_mod, "Worker", lambda **kw: worker)
    expected = {"handle": "value"}
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda record, target: expected)
    assert context.create_worker() is worker
    assert context.startup_registry == expected


def test_failed_prefork_init_retains_hook_for_cleanup(monkeypatch):
    from simpler import remote_l3_session, startup_preparation

    hook = SimpleNamespace(close=Mock())
    monkeypatch.setattr(startup_preparation, "_install_node_artifacts", lambda _: {})
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda *a: {})
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda *a: {})
    monkeypatch.setattr(startup_preparation, "_invoke_node_hook", lambda *a: hook)
    state = [None]
    worker = SimpleNamespace(init=Mock(side_effect=TimeoutError("init deadline")))
    with pytest.raises(TimeoutError, match="init deadline"):
        runtime._prepare_executor(worker, topology().executors[0], {}, 123, state)
    assert state[0] is hook
    hook.close.assert_not_called()


@pytest.mark.parametrize("raises_on_read", [False, True])
def test_invalid_completion_retains_hook_for_ordered_cleanup(monkeypatch, raises_on_read):
    from simpler import remote_l3_session

    events = []

    class HookState:
        @property
        def task_completed(self):
            if raises_on_read:
                raise RuntimeError("task_completed property failure")
            return 42

        def close(self):
            events.append("hook")

    monkeypatch.setitem(sys.modules, "test_hook", SimpleNamespace(hook=lambda _: HookState()))
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda *a: {})
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda *a: {})
    worker = SimpleNamespace(init=Mock(), close=lambda: events.append("worker"), _has_live_resources=lambda: False)
    state = [None]
    record = {"startup_hook": {"import_path": "test_hook:hook", "parameters": {}}}
    with pytest.raises((TypeError, RuntimeError), match="task_completed"):
        runtime._prepare_executor(worker, topology().executors[0], record, 123, state)
    worker.init.assert_not_called()
    runtime._close_executor_resources(worker, state[0])
    assert events == ["worker", "hook"]


@pytest.mark.parametrize("mode", ["ready", "late", "no_ack"])
def test_rank_failure_waits_for_peer_cleanup(mode):
    from simpler.mpi_direct_protocol import _gate_recv, _gate_send

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    port = listener.getsockname()[1]
    errors = []

    spec = replace(topology(), session_timeout_s=0.5 if mode == "no_ack" else 5)

    def serve():
        try:
            supervisor._startup_gate(spec, "secret", listener, Mock(poll=lambda: None))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve)
    thread.start()
    with ExitStack() as sockets:
        deadline = time.monotonic() + 5

        def connect(rank, state, error=""):
            peer = sockets.enter_context(socket.create_connection(("127.0.0.1", port)))
            _gate_send(peer, {"token": "secret", "rank": rank, "state": state, "error": error})
            return peer

        ready = connect(0, "ready") if mode != "late" else None
        failed = connect(1, "failed", "hook failure")
        response = _gate_recv(failed, deadline)
        assert response["state"] == "failed"
        assert "rank 1" in response["error"] and "hook failure" in response["error"]
        _gate_send(failed, {"token": "secret", "state": "cleaned"})
        assert thread.is_alive()
        if ready is None:
            ready = connect(0, "ready")
        response = _gate_recv(ready, deadline)
        assert response["state"] == "failed"
        if mode != "no_ack":
            _gate_send(ready, {"token": "secret", "state": "cleaned"})
        thread.join(2)
    assert not thread.is_alive()
    assert len(errors) == 1 and "hook failure" in str(errors[0])


def test_startup_deadline_drains_ready_and_late_ranks_without_reopening_admission(monkeypatch):
    topo = replace(topology(), startup_timeout_s=60, session_timeout_s=5)
    now = [10.0]
    token = "gate-token"
    bootstrap = Mock(inbox=[{"token": token, "rank": 1, "state": "bootstrap"}])
    ready = Mock(inbox=[{"token": token, "rank": 0, "state": "ready"}])
    late = Mock(inbox=[{"token": token, "rank": 1, "state": "ready"}])
    admitted = []
    received_acks = []
    accepted = iter([bootstrap, ready, None, late])

    def accept():
        peer = next(accepted)
        if peer is None:
            now[0] += topo.startup_timeout_s
            raise socket.timeout()
        return peer, None

    def send(peer, msg):
        if msg["state"] == "bootstrap":
            assert peer is bootstrap
            return
        admitted.append(msg["state"])
        assert msg["cleanup_timeout_s"] == topo.session_timeout_s
        peer.inbox.append({"token": token, "state": "cleaned"})

    def receive(peer, _deadline):
        message = peer.inbox.pop(0)
        if message["state"] == "cleaned":
            received_acks.append(peer)
        return message

    monkeypatch.setattr(supervisor, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(supervisor, "_gate_send", send)
    monkeypatch.setattr(supervisor, "_gate_recv", receive)
    monkeypatch.setattr(supervisor, "send_startup", Mock())
    with pytest.raises(TimeoutError, match=r"ready=\[0\], missing=\[1\], bootstrapped=\[1\]"):
        supervisor._startup_gate(topo, token, Mock(accept=accept), Mock(poll=lambda: None), {})
    assert admitted == ["failed", "failed"]
    assert received_acks == [ready, late]
    ready.close.assert_called_once()
    late.close.assert_called_once()


def _hold_startup_window(context):
    from multiprocessing.shared_memory import SharedMemory  # noqa: PLC0415

    window = SharedMemory(create=True, size=32)
    with socket.create_connection(("127.0.0.1", context.parameters["port"]), timeout=30) as peer:
        peer.sendall(window.name.encode() + b"\n")
        assert peer.recv(1) == b"R"

    def close():
        window.close()
        window.unlink()

    return SimpleNamespace(close=close)


def test_real_mpi_deadline_preserves_cleanup_of_ready_and_bootstrapped_ranks(monkeypatch):
    import os  # noqa: PLC0415
    import select  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    from multiprocessing.shared_memory import SharedMemory  # noqa: PLC0415

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        return pytest.skip("MPI launcher unavailable")
    pytest.importorskip("mpi4py")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    spec = replace(topology(), startup_timeout_s=60, session_timeout_s=10)
    reports = {}
    ready = set()
    allocated = []
    receive, send = supervisor._gate_recv, supervisor._gate_send
    with socket.socket() as hook:
        hook.bind(("127.0.0.1", 0))
        hook.listen(1)

        def receive_ready(peer, deadline):
            msg = receive(peer, deadline)
            if msg.get("state") == "ready":
                ready.add(msg["rank"])
            return msg

        # Advance only when rank 0 is waiting and rank 1's hook owns an actual POSIX window.
        expired = False

        def monotonic():
            nonlocal expired
            if not expired and 0 in ready and select.select([hook], [], [], 0)[0]:
                expired = True
            return time.monotonic() + (spec.startup_timeout_s if expired else 0)

        def reject_and_release(peer, message):
            send(peer, message)
            if message["state"] == "failed" and not allocated:
                with hook.accept()[0] as client:
                    client.settimeout(10)
                    name = client.makefile("rb").readline().strip().decode()
                    assert name
                    allocated.append(name)
                    client.sendall(b"R")

        monkeypatch.setattr(supervisor, "time", SimpleNamespace(monotonic=monotonic))
        monkeypatch.setattr(supervisor, "_gate_recv", receive_ready)
        monkeypatch.setattr(supervisor, "_gate_send", reject_and_release)
        hook_record = {
            "startup_hook": {
                "import_path": "tests.ut.py.test_mpi_direct_bootstrap:_hold_startup_window",
                "parameters": {"port": hook.getsockname()[1]},
            }
        }
        with pytest.raises(TimeoutError, match=r"ready=\[0\], missing=\[1\], bootstrapped=\[0, 1\]"):
            supervisor.run_supervisor(
                spec, "unused:main", mpirun_path=launcher, startup_by_rank={1: hook_record}, cleanup_reports=reports
            )
    assert expired and ready == {0, 1} and len(allocated) == 1
    assert set(reports) == {0, 1}
    assert all(r.sequence == 2 and r.cleanup == "succeeded" and r.command == "not_observed" for r in reports.values())
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=allocated[0])


def test_executor_failstops_when_hook_storage_is_still_live(monkeypatch):
    import sys

    worker = SimpleNamespace(close=Mock(), _has_live_resources=lambda: True)
    hook = SimpleNamespace(close=Mock())
    monkeypatch.setitem(
        sys.modules, "simpler.remote_l3_session", SimpleNamespace(_run_command_loop=lambda *a, **k: None)
    )
    monkeypatch.setattr(runtime, "_ExecutorFrameChannel", lambda *args, **kwargs: SimpleNamespace(close=Mock()))

    def exit_rank(code):
        raise SystemExit(code)

    monkeypatch.setattr(runtime.os, "_exit", exit_rank)
    with pytest.raises(SystemExit) as error:
        runtime._run_executor(None, None, topology(), 1, topology().executors[0], worker, startup_state=({}, {}, hook))
    assert error.value.code == 124
    hook.close.assert_not_called()


def test_startup_codec_supports_local_launcher_file():
    from simpler.mpi_direct_bootstrap import decode_startup, encode_startup

    record = {"startup_by_rank": {"0": {"parameters": {"nested": [b"binary", {}, 1, None]}}}}
    assert decode_startup(encode_startup(record)) == record


@pytest.mark.parametrize(("controller_entry", "fail_startup"), [("context", False), ("context", True), ("app", False)])
def test_real_mpi_bootstraps_packaged_controller_and_prefork_hooks(tmp_path, controller_entry, fail_startup):
    import gzip
    import hashlib
    import io
    import json
    import random
    import shutil
    import tarfile
    import textwrap

    mpirun = shutil.which("mpiexec") or shutil.which("mpirun")
    if not mpirun:
        return pytest.skip("MPI launcher unavailable")
    assert mpirun is not None
    pytest.importorskip("mpi4py")
    prefix = "direct_bootstrap_artifact"
    source = (
        textwrap.dedent("""
        import pathlib
        import time
        from simpler.task_interface import TaskArgs
        from simpler.worker import RemoteCallable, Worker
        class State:
            def __init__(self, context):
                self.context = context
                self.completed = 0
                if context.parameters['reject']:
                    self.task_completed = 42
            def task_completed(self):
                self.completed += 1
            def close(self):
                if self.context.parameters['fail_startup']:
                    assert self.completed == 0
                    time.sleep(0.3)
                else:
                    assert self.completed == 1
                assert not self.context.inner_worker._has_live_resources()
                pathlib.Path(self.context.parameters['marker']).write_text('closed')
        def hook(context):
            assert not context.inner_worker._initialized
            assert context.rank == context.parameters['node_index']
            return State(context)
        def orch(_orch, args, _config):
            assert args.scalar(0) == 42
        def main(context):
            assert context.startup_parameters == {'answer': 42}
            worker = context.create_worker(num_sub_workers=0)
            handle = worker.register(RemoteCallable('direct_bootstrap_artifact.entry:orch'),
                                     workers=[spec.worker_id for spec in context.topology.executors])
            worker.init()
            dispatch(worker, handle, [spec.worker_id for spec in context.topology.executors])
        def app():
            worker = Worker.current()
            assert worker is Worker.current()
            handle = worker.register(RemoteCallable('direct_bootstrap_artifact.entry:orch'), workers=[0, 1])
            dispatch(worker, handle, [0, 1])
        def dispatch(worker, handle, worker_ids):
            def parent(orch, _args, config):
                for worker_id in worker_ids:
                    args = TaskArgs()
                    args.add_scalar(42)
                    orch.submit_next_level(handle, args, config, worker=worker_id)
            worker.run(parent)
    """).encode()
        + b"\n# "
        + random.Random(42).randbytes(128000).hex().encode()
    )
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        info = tarfile.TarInfo("entry.py")
        info.size = len(source)
        archive.addfile(info, io.BytesIO(source))
    payload = gzip.compress(stream.getvalue(), mtime=0)
    artifact = {
        "protocol_version": 1,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "module_prefix": prefix,
        "payload": payload,
    }
    manifest = {
        "controller_host": "127.0.0.1",
        "startup_timeout_s": 30,
        "session_timeout_s": 10,
        "executor_ranks": [
            {"rank": rank, "worker_id": rank - 1, "host": "127.0.0.1", "platform": "a2a3sim"} for rank in (1, 2)
        ],
    }
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(manifest))
    records: dict[int, dict[str, Any]] = {rank: {"startup_artifacts": [artifact]} for rank in (0, 1, 2)}
    records[0]["parameters"] = {"answer": 42}
    for rank in (1, 2):
        records[rank]["startup_hook"] = {
            "import_path": prefix + ".entry:hook",
            "parameters": {
                "node_index": rank - 1,
                "marker": str(tmp_path / str(rank)),
                "fail_startup": fail_startup,
                "reject": fail_startup and rank == 1,
            },
        }
    reports = {}

    def run():
        return supervisor.run_supervisor(
            str(topology_path),
            prefix + (".entry:app" if controller_entry == "app" else ".entry:main"),
            controller_entry=controller_entry,
            mpirun_path=mpirun,
            startup_by_rank=records,
            cleanup_reports=reports,
        )

    if fail_startup:
        with pytest.raises(RuntimeError, match="rank 1.*task_completed must be callable"):
            run()
        assert all(report.command == "not_observed" for report in reports.values())
    else:
        assert run() == 0
    assert set(reports) == {0, 1, 2}
    assert all(report.sequence == 2 and report.cleanup == "succeeded" for report in reports.values())
    assert all((tmp_path / str(rank)).read_text() == "closed" for rank in (1, 2))


@pytest.mark.parametrize("stale_context", [{}, {"platform": "wrong", "runtime": "wrong"}])
def test_executor_registry_uses_topology_descriptor_context(monkeypatch, stale_context):
    from simpler import remote_l3_session, startup_preparation

    captured = []
    monkeypatch.setattr(startup_preparation, "_install_node_artifacts", lambda _: {})
    monkeypatch.setattr(startup_preparation, "_invoke_node_hook", lambda *args: None)
    monkeypatch.setattr(
        remote_l3_session, "_install_manifest_inner_registry", lambda record, worker: captured.append(record) or {}
    )
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda record: {})
    worker = SimpleNamespace(init=Mock())
    spec = topology().executors[0]
    record = {"inner_l3_worker": [], **stale_context}
    runtime._prepare_executor(worker, spec, record, 123)
    assert captured[0]["platform"] == spec.platform
    assert captured[0]["runtime"] == spec.runtime
    assert record == {"inner_l3_worker": [], **stale_context}


@pytest.mark.parametrize("stale_context", [{}, {"platform": "wrong", "runtime": "wrong"}])
def test_controller_registry_uses_requested_worker_descriptor_context(monkeypatch, stale_context):
    from simpler import remote_l3_session
    from simpler import worker as worker_mod

    context = object.__new__(runtime.MpiDirectControllerContext)
    context.topology = SimpleNamespace(controller_level=4, endpoint_owners=())
    context._startup_record = {"inner_l3_worker": [], **stale_context}
    context.attach = Mock()
    worker = object()
    monkeypatch.setattr(worker_mod, "Worker", lambda **kwargs: worker)
    captured = []
    monkeypatch.setattr(
        remote_l3_session, "_install_manifest_inner_registry", lambda record, target: captured.append(record) or {}
    )
    assert context.create_worker(platform="a2a3sim", runtime="host_build_graph") is worker
    assert captured[0]["platform"] == "a2a3sim"
    assert captured[0]["runtime"] == "host_build_graph"
    assert context._startup_record == {"inner_l3_worker": [], **stale_context}


def test_hook_is_frozen_and_snapshots_nested_json():
    parameters = {"nested": {"devices": [1, 2]}, "optional": None}
    hook = NodeStartupHook("user_module:Factory.prepare", parameters)
    parameters["nested"]["devices"].append(3)
    expected = {
        "import_path": "user_module:Factory.prepare",
        "parameters": {"nested": {"devices": [1, 2]}, "optional": None},
    }
    assert json.loads(json.dumps(hook.to_manifest())) == expected
    exported = hook.to_manifest()
    exported["parameters"]["nested"]["devices"].clear()
    assert hook.to_manifest() == expected
    with pytest.raises(dataclasses.FrozenInstanceError):
        hook.import_path = "other:prepare"


@pytest.mark.parametrize(
    "target", ["", "module", "module:", ":prepare", "a/b:prepare", "a:1bad", "a:<locals>.f", "a::f"]
)
def test_hook_rejects_non_import_paths(target):
    with pytest.raises(ValueError, match="import"):
        NodeStartupHook(target)


@pytest.mark.parametrize(
    "parameters",
    [
        None,
        [],
        {1: "bad"},
        {"value": float("nan")},
        {"value": float("inf")},
        {"nested": {"bad": object()}},
        {"tuple": (1, 2)},
    ],
)
def test_hook_rejects_non_json_object_or_nonfinite_parameters(parameters):
    with pytest.raises((TypeError, ValueError), match="JSON|json|parameter|finite"):
        NodeStartupHook("user_module:prepare", parameters)
