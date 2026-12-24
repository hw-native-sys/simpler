# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415 -- bootstrap tests import optional native dependencies at point of use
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
            "executor_ranks": [{"rank": 1, "worker_id": 0, "host": "127.0.0.1", "platform": "a2a3sim"}],
        }
    )


@pytest.mark.parametrize("value", [True, False])
def test_executor_rejects_removed_sdma_option(value):
    from simpler.mpi_direct_topology import MpiDirectExecutorSpec

    with pytest.raises(ValueError, match="enable_sdma"):
        MpiDirectExecutorSpec.from_dict(
            {"rank": 1, "worker_id": 0, "host": "127.0.0.1", "platform": "a2a3", "enable_sdma": value}
        )


def _register_hook_program(context):
    from simpler.task_interface import ChipCallable
    from simpler.worker import RemoteCallable

    worker = context.inner_worker
    kind = context.parameters["kind"]
    if kind == "chip":
        worker.register(ChipCallable.build(signature=[], func_name="x", binary=b"x", children=[]))
    elif kind == "dispatcher":
        worker.register(RemoteCallable("app:orch"), workers=[0, 1])
    else:
        worker.register(lambda args: None)
        if kind == "sub":
            worker.register(lambda args: 1)


def _prepared_scheduler(kind, **settings):
    from simpler import Worker, WorkerSpec

    if kind == "chip":
        stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
    elif kind == "sub":
        stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    else:
        stage = WorkerSpec(4, children=[WorkerSpec(3, children=[WorkerSpec(kind="sub")]) for _ in range(2)])
    assert stage.level is not None
    with Worker(WorkerSpec(stage.level + 1, children=[stage]), platform="a2a3sim", transport="mpi", **settings) as root:
        assert root._owned_mpi_launch is not None
        tree = root._owned_mpi_launch.topology
    (spec,) = tree.children_of(0)
    worker = runtime._create_rank_worker(tree, spec)
    worker._configure_mpi_direct(tree, 1, Mock(), parent_rank=spec.rank, start_progress=Mock())
    hook = NodeStartupHook(f"{__name__}:_register_hook_program", {"kind": kind})
    runtime._prepare_executor(worker, spec, {"startup_hook": hook.to_manifest()}, None)
    worker._startup_deadline = 10.0
    native = Mock()
    worker._worker = native
    return worker, native


@pytest.mark.parametrize(
    ("kind", "expiry", "prepared", "committed", "aborted", "released"),
    [
        ("chip", "payload", [], [], [], []),
        ("chip", "prepare", [0], [], [0], []),
        ("chip", "commit", [0, 1], [0], [1], [0]),
        ("dispatcher", "prepare", [0], [], [0], []),
        ("dispatcher", "commit", [0, 1], [0], [1], [0]),
        ("nested", "prepare", [0], [], [0], []),
        ("nested", "commit", [0, 1], [0], [1], [0]),
    ],
)
def test_hook_registration_obeys_startup_deadline(monkeypatch, kind, expiry, prepared, committed, aborted, released):
    worker, native = _prepared_scheduler(kind)
    now = 0.0
    build = worker._mpi_chip_payload

    def finish(event, result):
        nonlocal now
        if event == expiry:
            now = 10.0
        return result

    monkeypatch.setattr("simpler.worker._monotonic", lambda: now)
    monkeypatch.setattr(worker, "_mpi_chip_payload", lambda *args: finish("payload", build(*args)))
    native.remote_prepare_register.side_effect = lambda *_: finish("prepare", SimpleNamespace(ok=True))
    native.remote_commit_register.side_effect = lambda *_: finish("commit", SimpleNamespace(ok=True))
    native.remote_abort_register.return_value = native.remote_unregister.return_value = SimpleNamespace(ok=True)
    with pytest.raises(TimeoutError, match="startup deadline"):
        worker._publish_initial_mpi_direct_callables()
    if kind == "nested":
        assert native.remote_prepare_register.call_args.args[3][0] == 1
    for command, slots in (
        (native.remote_prepare_register, prepared),
        (native.remote_commit_register, committed),
        (native.remote_abort_register, aborted),
        (native.remote_unregister, released),
    ):
        assert [call.args[0] for call in command.call_args_list] == slots
    assert not worker._uncertain_hashids


def test_hook_subworker_keeps_mpi_reply_timeout_but_stops_new_registrations(monkeypatch):
    worker, native = _prepared_scheduler("sub", py_control_timeout_s=7.0)
    now = 8.0

    def acknowledge(*args, **kwargs):
        nonlocal now
        now = 10.0
        return [SimpleNamespace(ok=True)]

    monkeypatch.setattr("simpler.worker._monotonic", lambda: now)
    send = native.broadcast_control_all
    send.side_effect = acknowledge
    with pytest.raises(TimeoutError, match="startup deadline"):
        worker._publish_initial_mpi_subworker_callables()
    send.assert_called_once()
    assert send.call_args.kwargs["timeout_s"] == 7.0


def test_startup_hook_snapshots_nested_parameters():
    devices = [1, 2]
    hook = NodeStartupHook("app:Factory.prepare", {"devices": devices})
    devices.append(3)
    hook.to_manifest()["parameters"]["devices"].clear()
    assert hook.to_manifest() == {"import_path": "app:Factory.prepare", "parameters": {"devices": [1, 2]}}


@pytest.mark.parametrize(
    "target, parameters",
    [("app", {}), ("app:<locals>.f", {}), ("app:prepare", []), ("app:prepare", {"values": [float("inf")]})],
)
def test_startup_hook_rejects_invalid_import_or_json(target, parameters):
    with pytest.raises(ValueError, match="import_path|JSON"):
        NodeStartupHook(target, parameters)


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
    assert events == ["artifacts", "registry", "hook", ("init", {"runtime_env": None, "_startup_deadline": 123})]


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
    monkeypatch.setattr(runtime, "_ExecutorChannel", Mock(return_value=SimpleNamespace(close=Mock())))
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
    context.topology = topology()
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


def test_executor_failstops_when_hook_storage_is_still_live(monkeypatch):
    import sys

    worker = SimpleNamespace(close=Mock(), _has_live_resources=lambda: True)
    hook = SimpleNamespace(close=Mock())
    monkeypatch.setitem(
        sys.modules, "simpler.remote_l3_session", SimpleNamespace(_run_command_loop=lambda *a, **k: None)
    )
    monkeypatch.setattr(runtime, "_ExecutorChannel", Mock(return_value=SimpleNamespace(close=Mock())))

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


@pytest.mark.parametrize("fail_startup", [False, True])
@pytest.mark.direct_mpi
def test_real_mpi_bootstraps_packaged_controller_and_prefork_hooks(tmp_path, fail_startup, require_mpi):
    import gzip
    import hashlib
    import io
    import json
    import random
    import tarfile
    import textwrap

    mpirun = require_mpi()
    prefix = "direct_bootstrap_artifact"
    source = (
        textwrap.dedent("""
        import pathlib
        import time
        from simpler.task_interface import TaskArgs
        from simpler.worker import RemoteCallable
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
            def parent(orch, _args, config):
                for spec in context.topology.executors:
                    args = TaskArgs()
                    args.add_scalar(42)
                    orch.submit_next_level(handle, args, config, worker=spec.worker_id)
            worker.run(worker.register(parent, kind="orch"))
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
            prefix + ".entry:main",
            mpirun_path=mpirun,
            startup_by_rank=records,
            cleanup_reports=reports,
        )

    if fail_startup:
        with pytest.raises(RuntimeError, match="rank 1.*task_completed must be callable"):
            run()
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
    manifest = topology().runtime_manifest(1)
    manifest["executor_ranks"][0]["runtime_env"] = {"ring_task_window": 64}
    spec = MpiDirectTopology.from_dict(manifest).executors[0]
    record = {"inner_l3_worker": [], **stale_context}
    runtime._prepare_executor(worker, spec, record, 123)
    assert worker.init.call_args.kwargs["runtime_env"].ring_task_window == [64] * 4
    assert captured[0]["platform"] == spec.platform
    assert captured[0]["runtime"] == spec.runtime
    assert record == {"inner_l3_worker": [], **stale_context}


@pytest.mark.parametrize("stale_context", [{}, {"platform": "wrong", "runtime": "wrong"}])
def test_controller_registry_uses_requested_worker_descriptor_context(monkeypatch, stale_context):
    from simpler import remote_l3_session
    from simpler import worker as worker_mod

    context = object.__new__(runtime.MpiDirectControllerContext)
    context.topology = topology()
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


@pytest.mark.parametrize("after_port", [False, True])
def test_application_disconnect_before_join_drains_prepared_scheduler(after_port):
    from concurrent.futures import ThreadPoolExecutor

    from simpler.mpi_direct_protocol import _gate_recv, _gate_send

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    controller, supervisor_socket = socket.socketpair()
    joined = threading.Event()
    cleaned = threading.Event()

    def join(port):
        assert port == "test-port"
        joined.set()

    def cleanup():
        cleaned.set()
        return True

    with ThreadPoolExecutor(max_workers=2) as pool, supervisor_socket, controller:
        gate = pool.submit(
            supervisor._startup_gate,
            replace(topology(), session_timeout_s=5),
            "secret",
            listener,
            Mock(poll=lambda: None),
            {},
            external=(supervisor_socket, {}),
        )
        rank = pool.submit(runtime._pre_mpi_gate, *listener.getsockname(), "secret", 1, 10, join=join, cleanup=cleanup)
        assert _gate_recv(controller, time.monotonic() + 5)["state"] == "prepared"
        if after_port:
            _gate_send(controller, {"mpi_port": "test-port"})
            assert joined.wait(5)
        controller.close()
        with pytest.raises(ConnectionError):
            gate.result(timeout=6)
        assert cleaned.is_set()
        with pytest.raises(RuntimeError, match="peer closed"):
            rank.result(timeout=5)
