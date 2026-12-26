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
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import Worker, WorkerSpec
from simpler import mpi_direct_runtime as runtime
from simpler import mpi_direct_supervisor as supervisor
from simpler._worker_tree import resolve_launch_plan
from simpler.mpi_direct_topology import MpiDirectTopology, mpi_deployment


def topology(*, single=False):
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    if not single:
        spec = WorkerSpec(4, children=[spec])
    plan, _ = resolve_launch_plan(spec, {"platform": "a2a3sim", "transport": "mpi"})
    return MpiDirectTopology.from_dict(mpi_deployment(plan))


@pytest.mark.parametrize("value", [True, False])
def test_executor_rejects_removed_sdma_option(value):
    from simpler.mpi_direct_topology import MpiDirectExecutorSpec

    with pytest.raises(ValueError, match="enable_sdma"):
        MpiDirectExecutorSpec.from_dict(
            {"rank": 1, "worker_id": 0, "host": "127.0.0.1", "platform": "a2a3", "enable_sdma": value}
        )


def _registered_root(kind):
    from simpler.task_interface import ChipCallable

    if kind == "chip":
        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
    else:
        spec = WorkerSpec(4, children=[WorkerSpec(3, children=[WorkerSpec(kind="sub")]) for _ in range(2)])
    worker = Worker(spec, platform="a2a3sim", transport="mpi")
    if kind == "chip":
        worker.register(ChipCallable.build(signature=[], func_name="x", binary=b"x", children=[]))
    elif kind == "dispatcher":
        worker.register("app:orch", kind="orch", level=3)
    else:
        worker.register(lambda args: None, kind="sub", level=2)
    return worker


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
def test_registration_obeys_startup_deadline(monkeypatch, kind, expiry, prepared, committed, aborted, released):
    from simpler._scoped_registration import Registration

    worker = _registered_root(kind)
    (registration,) = worker._scoped_handles.values()
    native = Mock()
    monkeypatch.setattr(worker, "_worker", native)
    now = 0.0
    build = Registration._direct_payload

    def finish(event, result):
        nonlocal now
        if event == expiry:
            now = 10.0
        return result

    monkeypatch.setattr("simpler.worker._monotonic", lambda: now)
    monkeypatch.setattr(Registration, "_direct_payload", lambda *args: finish("payload", build(*args)))
    native.remote_prepare_register.side_effect = lambda *_: finish("prepare", SimpleNamespace(ok=True))
    native.remote_commit_register.side_effect = lambda *_: finish("commit", SimpleNamespace(ok=True))
    native.remote_abort_register.return_value = native.remote_unregister.return_value = SimpleNamespace(ok=True)
    with pytest.raises(TimeoutError, match="startup deadline"):
        registration.publish(worker, deadline=10.0)
    if kind == "nested":
        assert native.remote_prepare_register.call_args.args[1] == "WORKER_SUBTREE"
    for command, slots in (
        (native.remote_prepare_register, prepared),
        (native.remote_commit_register, committed),
        (native.remote_abort_register, aborted),
        (native.remote_unregister, released),
    ):
        assert [call.args[0] for call in command.call_args_list] == slots
    assert not worker._uncertain_hashids


def test_bootstrap_stream_transfers_bytes_larger_than_gate():
    from simpler.mpi_direct_bootstrap import encode_startup, receive_startup, send_startup

    record = {"startup_artifacts": [{"payload": bytes(range(256)) * 2048}]}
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
    from simpler import startup_artifacts
    from simpler.mpi_direct_bootstrap import encode_startup
    from simpler.startup_artifacts import MAX_ARTIFACTS

    descriptions = [{}] * (MAX_ARTIFACTS + 1)
    install = Mock()
    monkeypatch.setattr(startup_artifacts, "install_startup_artifacts", install)
    with pytest.raises(ValueError, match="artifact count exceeds limit"):
        encode_startup({"startup_artifacts": descriptions})
    with pytest.raises(ValueError, match="artifact count exceeds limit"):
        startup_artifacts._install_node_artifacts(descriptions)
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


def test_authenticated_gate_serves_record_then_waits_for_ready():
    from concurrent.futures import ThreadPoolExecutor

    from simpler.mpi_direct_bootstrap import encode_startup, receive_startup
    from simpler.mpi_direct_protocol import _gate_recv, _gate_send

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    address = listener.getsockname()
    app, control = socket.socketpair()
    topo = topology()
    with ThreadPoolExecutor(max_workers=1) as pool, app, control, ExitStack() as sockets:
        gate = pool.submit(
            supervisor._startup_gate,
            topo,
            "secret",
            listener,
            Mock(poll=lambda: None),
            {1: encode_startup({"startup_artifacts": [{"payload": b"archive"}]})},
            control=control,
            identity={},
        )
        deadline = time.monotonic() + 5
        with socket.create_connection(address) as peer:
            _gate_send(peer, {"token": "secret", "rank": 1, "state": "bootstrap"})
            assert _gate_recv(peer, deadline)["state"] == "bootstrap"
            assert receive_startup(peer, deadline) == {"startup_artifacts": [{"payload": b"archive"}]}
        peers = [sockets.enter_context(socket.create_connection(address)) for _ in topo.executors]
        for rank, peer in enumerate(peers, start=1):
            _gate_send(peer, {"token": "secret", "rank": rank, "state": "ready"})
        assert _gate_recv(app, deadline)["state"] == "prepared"
        _gate_send(app, {"mpi_port": "test-port"})
        for peer in peers:
            assert _gate_recv(peer, deadline)["state"] == "go_mpi"
        _gate_send(app, {"state": "joined", "startup_deadline": deadline})
        for peer in peers:
            assert _gate_recv(peer, deadline)["state"] == "initialize_l2"
        gate.result(timeout=5)


@pytest.mark.parametrize("mode", ["ready", "late", "no_ack"])
def test_rank_failure_waits_for_peer_cleanup(mode):
    from simpler.mpi_direct_protocol import _gate_recv, _gate_send

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    port = listener.getsockname()[1]
    errors = []

    app, control = socket.socketpair()
    spec = replace(topology(), session_timeout_s=0.5 if mode == "no_ack" else 5)

    def serve():
        try:
            supervisor._startup_gate(spec, "secret", listener, Mock(poll=lambda: None), control=control, identity={})
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve)
    thread.start()
    with app, control, ExitStack() as sockets:
        deadline = time.monotonic() + 5

        def connect(rank, state, error=""):
            peer = sockets.enter_context(socket.create_connection(("127.0.0.1", port)))
            _gate_send(peer, {"token": "secret", "rank": rank, "state": state, "error": error})
            return peer

        ready = connect(2, "ready") if mode != "late" else None
        failed = connect(1, "failed", "artifact failure")
        response = _gate_recv(failed, deadline)
        assert response["state"] == "failed"
        assert "rank 1" in response["error"] and "artifact failure" in response["error"]
        _gate_send(failed, {"token": "secret", "state": "cleaned"})
        assert thread.is_alive()
        if ready is None:
            ready = connect(2, "ready")
        response = _gate_recv(ready, deadline)
        assert response["state"] == "failed"
        if mode != "no_ack":
            _gate_send(ready, {"token": "secret", "state": "cleaned"})
        thread.join(2)
    assert not thread.is_alive()
    assert len(errors) == 1 and "artifact failure" in str(errors[0])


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
            replace(topology(single=True), session_timeout_s=5),
            "secret",
            listener,
            Mock(poll=lambda: None),
            {},
            control=supervisor_socket,
            identity={},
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
