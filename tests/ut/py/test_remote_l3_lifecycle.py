# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import contextlib
import ctypes
import json
import os
import socket
import struct
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from simpler import global_comm_domain as domain_wire
from simpler import remote_l3_protocol as wire
from simpler import remote_l3_session, remote_l3_worker
from simpler._parent_cancel import SessionCancellation, bind_parent_run
from simpler.buffer import (
    BackendKind,
    CanonicalIdentity,
    LocalEndpointBufferIdentityAllocator,
    buffer_reference,
    create_host_shared_buffer,
    mint_owner_instance_id,
    remote_sidecar_tensor,
    wrap_vmm_window,
)
from simpler.callable_identity import build_python_serialized_descriptor, compute_callable_hashid, hashid_to_digest
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs
from simpler.worker import RunHandle, Worker, _Lifecycle, _pack_py_callable_payload, _RunResources, _SharedExclusiveLock


def _manifest(**extra):
    manifest = {
        "session_id": 1,
        "worker_id": 0,
        "parent_worker_level": 4,
        "remote_worker_level": 3,
        "platform": "a2a3sim",
        "transport": "host_tcp",
        "listen_host": "127.0.0.1",
        "connect_host": "127.0.0.1",
        "session_timeout_s": 0.01,
    }
    manifest.update(extra)
    return manifest


@pytest.mark.parametrize("duplicate_committed", [False, True])
def test_nested_python_register_rollback_preserves_previous_registration(monkeypatch, duplicate_committed):
    payload = _pack_py_callable_payload(lambda: None)
    digest = hashid_to_digest(compute_callable_hashid(build_python_serialized_descriptor(payload)))
    registry = wire.RemoteRegistryTarget.INNER_L3_WORKER
    kind = wire.CallableKind.PYTHON_SERIALIZED
    reference = wire.encode_digest_callable_command(registry, kind, digest)
    register = wire.encode_register_callable_command(registry, kind, digest, 1, payload)
    operations = [
        (wire.ControlName.PREPARE_REGISTER_CALLABLE, register),
        (wire.ControlName.COMMIT_REGISTER_CALLABLE, reference),
        (wire.ControlName.PREPARE_REGISTER_CALLABLE, register),
    ]
    if duplicate_committed:
        operations.append((wire.ControlName.COMMIT_REGISTER_CALLABLE, reference))
    operations.append((wire.ControlName.UNREGISTER_CALLABLE, reference))
    requests = iter(
        [
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, seq), payload=(name, payload))
            for seq, (name, payload) in enumerate(operations, 1)
        ]
        + [SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0))]
    )
    first, duplicate = object(), object()
    worker = Mock(level=3)
    worker._register_child_mpi_python.side_effect = [first, duplicate]
    replies = Mock()
    monkeypatch.setattr(remote_l3_session, "_publish_inner_handle", Mock())
    monkeypatch.setattr(remote_l3_session, "_unpublish_inner_handle", Mock())
    monkeypatch.setattr(remote_l3_session, "send_frame", Mock())
    monkeypatch.setattr(remote_l3_session, "read_frame", lambda _conn: next(requests))
    monkeypatch.setattr(remote_l3_session, "_control_reply", replies)
    monkeypatch.setattr(
        remote_l3_session,
        "decode_control",
        lambda command: SimpleNamespace(control_name=command[0], command_bytes=command[1], control_version=1),
    )
    remote_l3_session._run_command_loop(Mock(), _manifest(mpi_nested_python_subworkers=True), worker)

    assert replies.call_count == len(operations)
    assert all(reply.args[-2] == 0 for reply in replies.call_args_list)
    if duplicate_committed:
        worker.unregister.assert_called_once_with(duplicate)
    else:
        worker.unregister.assert_not_called()


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
def test_inner_chip_unregister_reports_l2_cleanup_failure(monkeypatch, transport):
    worker = Worker(level=3, platform="a2a3sim", device_ids=[0], l2_transport=transport)
    chip = ChipCallable.build(signature=[], func_name="x", binary=b"\x01", children=[])
    handle = worker.register(chip)
    native = Mock()
    native.remote_unregister.return_value = SimpleNamespace(ok=False, error_message="L2 unregister failed")
    native.broadcast_unregister_all.return_value = ["L2 unregister failed"]
    worker._worker = native
    worker._lifecycle = _Lifecycle.READY
    kind = wire.CallableKind.CHIP_CALLABLE
    command = wire.encode_digest_callable_command(wire.RemoteRegistryTarget.INNER_L3_WORKER, kind, handle.digest)
    payload = struct.pack("<III", wire.ControlName.UNREGISTER_CALLABLE, 1, len(command)) + command

    replies = Mock()

    def requests():
        assert remote_l3_session.get_inner_handle(handle.hashid) is handle
        yield wire.Frame(wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, 1), payload)
        if transport == "mpi":
            native.remote_unregister.assert_called_once_with(0, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE", handle.digest)
        else:
            native.broadcast_unregister_all.assert_called_once_with(handle.digest)
        replies.assert_called_once()
        assert "REGISTER_CLEANUP_UNCERTAIN" in replies.call_args.args[-1]
        assert replies.call_args.args[-2] != 0
        # SHUTDOWN clears the entire session registry.
        with pytest.raises(KeyError, match="is not installed"):
            remote_l3_session.get_inner_handle(handle.hashid)
        with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
            worker._register_child_chip(chip, digest=handle.digest, publish_handle=True)
        yield wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0), b"")

    monkeypatch.setattr(remote_l3_session, "send_frame", Mock())
    monkeypatch.setattr(remote_l3_session, "read_frame", Mock(side_effect=requests()))
    monkeypatch.setattr(remote_l3_session, "_control_reply", replies)
    remote_l3_session._publish_inner_handle(handle.digest, handle)
    remote_l3_session._run_command_loop(Mock(), _manifest(), worker, {(kind, handle.digest): handle})


@pytest.mark.parametrize("malformed_payload", [True, False])
def test_prepare_nested_serialized_callable_rejects_invalid_descriptor(malformed_payload):
    valid_payload = _pack_py_callable_payload(lambda: None)
    payload = b"callable" if malformed_payload else valid_payload
    command = wire.encode_register_callable_command(
        wire.RemoteRegistryTarget.INNER_L3_WORKER, wire.CallableKind.PYTHON_SERIALIZED, bytes(32), 1, payload
    )
    with pytest.raises(ValueError, match="payload too small" if malformed_payload else "canonical descriptor"):
        remote_l3_session._prepare_register_callable(command, _manifest(mpi_nested_python_subworkers=True))


@pytest.mark.parametrize("command_fails", [False, True])
@pytest.mark.parametrize("release_fails", [False, True])
def test_command_loop_preserves_runtime_error_and_collects_buffer_release_errors(
    monkeypatch, command_fails, release_fails
):
    from simpler.remote_l3_protocol import ControlName, FrameHeader, FrameType  # noqa: PLC0415

    command_error = RuntimeError("controller SLR3 frame identity mismatch")
    release_error = RuntimeError("buffer release failed")
    buffers = [ctypes.create_string_buffer(8), ctypes.create_string_buffer(8)]
    worker = Mock(create_buffer=Mock(side_effect=buffers))
    requests = iter(
        [SimpleNamespace(header=FrameHeader(FrameType.CONTROL, 1, 0, sequence), payload=b"") for sequence in (1, 2)]
        + [command_error if command_fails else SimpleNamespace(header=FrameHeader(FrameType.SHUTDOWN, 1, 0, 0))]
    )

    def receive(_conn):
        request = next(requests)
        if isinstance(request, BaseException):
            raise request
        return request

    released = []

    def close(entry, **_kwargs):
        released.append(entry.data)
        if release_fails and entry.data is buffers[0]:
            raise release_error

    monkeypatch.setattr(remote_l3_session, "read_frame", receive)
    monkeypatch.setattr(remote_l3_session, "send_frame", lambda *_args: None)
    monkeypatch.setattr(
        remote_l3_session,
        "decode_control",
        lambda _payload: SimpleNamespace(
            control_name=ControlName.ALLOC_REMOTE_BUFFER, command_bytes=struct.pack("<Q", 8), control_version=1
        ),
    )
    monkeypatch.setattr(remote_l3_session._RemoteBufferEntry, "close", close)
    cleanup_errors = []
    if command_fails:
        with pytest.raises(RuntimeError) as raised:
            remote_l3_session._run_command_loop(Mock(), _manifest(), worker, cleanup_errors=cleanup_errors)
        assert raised.value is command_error
    else:
        remote_l3_session._run_command_loop(Mock(), _manifest(), worker, cleanup_errors=cleanup_errors)
    assert released == buffers
    assert cleanup_errors == ([release_error] if release_fails else [])


@pytest.mark.parametrize("level", [2, 3])
@pytest.mark.parametrize(("version", "flags"), [(2, 0), (1, wire.FRAME_FLAG_GROUP_TARGET)])
def test_mpi_region_rejects_unsupported_envelope_before_dispatch(monkeypatch, level, version, flags):
    manifest = _manifest(remote_worker_level=level, mpi_worker_path="L3/L2[0]" if level == 2 else "L4/L3[0]")
    command = wire.Frame(
        wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, 1, flags=flags),
        struct.pack("<III", wire.ControlName.DELEGATED_REGION, version, 0),
    )
    end = wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0), b"")
    replies = Mock()
    parse = Mock(side_effect=AssertionError("unexpected Region dispatch"))
    monkeypatch.setattr(remote_l3_session, "read_frame", Mock(side_effect=[command, end]))
    monkeypatch.setattr(remote_l3_session, "send_frame", Mock())
    monkeypatch.setattr(remote_l3_session, "_control_reply", replies)
    monkeypatch.setattr(remote_l3_session, "parse_request", parse)
    remote_l3_session._run_command_loop(Mock(), manifest, Mock(level=level))
    parse.assert_not_called()
    replies.assert_called_once()
    assert replies.call_args.args[-2] != 0
    assert "delegated region" in replies.call_args.args[-1]


@pytest.mark.parametrize(("shutdown", "holds_resources"), [(False, True), (True, True), (True, False)])
def test_mpi_provider_loop_only_sweeps_authorized_cleanup(monkeypatch, shutdown, holds_resources):
    store = Mock(holds_resources=holds_resources, sweep=Mock(return_value=()))
    worker = Mock(level=2)
    manifest = _manifest(
        remote_worker_level=2,
        rank=1,
        device_ids=[4],
        mpi_worker_path="L3/L2[0]",
        runtime="tensormap_and_ringbuffer",
    )
    command = SimpleNamespace(
        header=wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, 1),
        payload=b"",
    )
    end = (
        SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 0))
        if shutdown
        else RuntimeError("MPI job is closing")
    )
    monkeypatch.setattr(remote_l3_session, "read_frame", Mock(side_effect=[command, end]))
    monkeypatch.setattr(remote_l3_session, "send_frame", Mock())
    monkeypatch.setattr(remote_l3_session, "_control_result_reply", Mock())
    monkeypatch.setattr(remote_l3_session, "ProviderRegionStore", Mock(return_value=store))
    monkeypatch.setattr(remote_l3_session, "handle_terminal_delegated_region", Mock())
    monkeypatch.setattr(
        remote_l3_session,
        "parse_request",
        Mock(return_value=SimpleNamespace(provider_path=b"L3/L2[0]")),
    )
    monkeypatch.setattr(
        remote_l3_session,
        "decode_control",
        Mock(
            return_value=SimpleNamespace(
                control_name=wire.ControlName.DELEGATED_REGION,
                command_bytes=b"",
                control_version=1,
            )
        ),
    )
    cleanup_errors = []

    def close_link():
        store.sweep.assert_called_once_with(release_active=False)
        if holds_resources:
            assert isinstance(cleanup_errors[0], remote_l3_session.ProviderRegionDrainUnconfirmed)

    link = Mock(close=Mock(side_effect=close_link))
    monkeypatch.setattr(remote_l3_session, "_HostImports", Mock(return_value=Mock(link=link)))
    if shutdown:
        remote_l3_session._run_command_loop(Mock(), manifest, worker, cleanup_errors=cleanup_errors)
    else:
        with pytest.raises(RuntimeError, match="MPI job is closing"):
            remote_l3_session._run_command_loop(Mock(), manifest, worker, cleanup_errors=cleanup_errors)
    link.close.assert_called_once_with()
    if holds_resources:
        assert len(cleanup_errors) == 1
        assert isinstance(cleanup_errors[0], remote_l3_session.ProviderRegionDrainUnconfirmed)
    else:
        assert not cleanup_errors


def test_read_runner_ready_times_out_without_payload():
    ready_r, ready_w = os.pipe()
    try:
        with pytest.raises(TimeoutError):
            remote_l3_worker._read_runner_ready(ready_r, time.monotonic() + 0.01)
    finally:
        os.close(ready_r)
        os.close(ready_w)


class _Clock:
    """Deterministic monotonic clock advanced by explicit ticks."""

    def __init__(self, t0: float = 1000.0):
        self.t = t0

    def monotonic(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_start_session_hands_runner_absolute_deadline_and_single_ready_wait(monkeypatch):
    # The daemon builds ONE absolute deadline up front; the runner-ready wait
    # derives from it (so the daemon's own Popen/setup time is charged, not a
    # fresh full slice), and the runner is handed that same ABSOLUTE deadline —
    # so the runner's deadline cannot be re-amplified past the daemon's.
    clock = _Clock(1000.0)
    monkeypatch.setattr(remote_l3_worker.time, "monotonic", clock.monotonic)
    captured: dict = {}

    def fake_pipe():
        clock.advance(1.0)  # daemon setup before the runner manifest is written
        return (11, 12)

    class _FakeTmp:
        name = "/tmp/fake-remote-l3.json"

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def write(self, *_a):
            pass

    class _FakePopen:
        pid = 999

        def __init__(self, *_a, **_k):
            clock.advance(2.0)  # Popen + interpreter spawn charged to runner-ready

        def wait(self, timeout=None):
            return 0

    class _SyncThread:
        def __init__(self, *, target, args, daemon):
            self._target, self._args = target, args

        def start(self):
            self._target(*self._args)

    def fake_read_ready(fd, deadline):
        captured["deadline"] = deadline
        return {"ok": True}

    monkeypatch.setattr(remote_l3_worker.os, "pipe", fake_pipe)
    monkeypatch.setattr(remote_l3_worker.os, "close", lambda fd: None)
    monkeypatch.setattr(remote_l3_worker.os, "unlink", lambda p: None)
    monkeypatch.setattr(remote_l3_worker.tempfile, "NamedTemporaryFile", lambda *a, **k: _FakeTmp())
    monkeypatch.setattr(remote_l3_worker.json, "dump", lambda obj, f, **k: captured.__setitem__("manifest", obj))
    monkeypatch.setattr(remote_l3_worker.subprocess, "Popen", lambda *a, **k: _FakePopen())
    monkeypatch.setattr(remote_l3_worker.threading, "Thread", _SyncThread)
    monkeypatch.setattr(remote_l3_worker, "_read_runner_ready", fake_read_ready)

    reply, _proc = remote_l3_worker._start_session(_manifest(startup_remaining_s=50.0, session_timeout_s=30.0))

    # One deadline = 1000 + 50; the runner-ready wait uses it (the 2s Popen is
    # charged), NOT a fresh now()+50 rebuilt after Popen.
    assert captured["deadline"] == 1050.0
    # The runner is handed that same ABSOLUTE monotonic deadline, so its own
    # deadline equals the daemon's (spawn/import time charged) rather than a
    # rebuilt now()+remaining that would run past it.
    assert captured["manifest"]["startup_deadline_monotonic"] == 1050.0
    assert reply["ok"] is True


def test_start_session_kills_runner_on_ready_timeout(monkeypatch):
    class FakePopen:
        pid = 12345

        def __init__(self, *args, **kwargs):
            self.terminated = False
            self.killed = False
            self.wait_calls = 0

        def poll(self):
            return -9 if self.killed else None

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            # Model a runner that does not exit on its own or on the cooperative
            # SIGTERM, so cleanup must escalate to the killpg/kill backstop.
            self.wait_calls += 1
            raise remote_l3_worker.subprocess.TimeoutExpired(
                cmd="runner", timeout=timeout if timeout is not None else 0.0
            )

    fake_proc = FakePopen()

    def fake_popen(*args, **kwargs):
        return fake_proc

    def fake_read_ready(fd, deadline):
        raise TimeoutError("ready timeout")

    monkeypatch.setattr(remote_l3_worker.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(remote_l3_worker, "_read_runner_ready", fake_read_ready)

    with pytest.raises(TimeoutError):
        remote_l3_worker._start_session(_manifest(startup_remaining_s=30.0))

    # Cooperative SIGTERM first, then the hard SIGKILL backstop.
    assert fake_proc.terminated
    assert fake_proc.killed
    assert fake_proc.wait_calls >= 1


def test_start_session_returns_live_runner_without_reaping(monkeypatch):
    class FakePopen:
        pid = 12345

        def __init__(self, *args, **kwargs):
            self.wait_calls = 0

        def wait(self, timeout=None):
            self.wait_calls += 1
            return 0

    fake_proc = FakePopen()

    monkeypatch.setattr(remote_l3_worker.subprocess, "Popen", lambda *args, **kwargs: fake_proc)
    monkeypatch.setattr(remote_l3_worker, "_read_runner_ready", lambda fd, timeout_s: {"ok": True})

    reply, proc = remote_l3_worker._start_session(_manifest(startup_remaining_s=30.0))

    # A ready runner is handed back live for the caller to hand off or reclaim;
    # _start_session itself neither reaps nor kills it.
    assert reply["ok"] is True
    assert reply["pid"] == fake_proc.pid
    assert proc is fake_proc
    assert fake_proc.wait_calls == 0


def test_start_session_returns_none_proc_when_runner_reports_not_ok(monkeypatch):
    class FakePopen:
        pid = 777

        def wait(self, timeout=None):
            return 0

    fake_proc = FakePopen()
    reclaimed: list = []

    monkeypatch.setattr(remote_l3_worker.subprocess, "Popen", lambda *args, **kwargs: fake_proc)
    monkeypatch.setattr(remote_l3_worker, "_read_runner_ready", lambda fd, timeout_s: {"ok": False})
    monkeypatch.setattr(remote_l3_worker, "_wait_or_kill_runner", lambda p, **kw: reclaimed.append(p))

    reply, proc = remote_l3_worker._start_session(_manifest(startup_remaining_s=30.0))

    # A failed handshake is killed+reaped exactly once inside _start_session, so
    # the caller gets no runner to reclaim.
    assert reply["ok"] is False
    assert proc is None
    assert reclaimed == [fake_proc]


def test_run_session_bounds_command_accept_by_startup_deadline_not_session_timeout(monkeypatch):
    # Waiting for the parent to attach is still the attach phase: command accept
    # must be bounded by the remaining startup budget, not session_timeout_s.
    clock = _Clock(1000.0)
    monkeypatch.setattr(remote_l3_session.time, "monotonic", clock.monotonic)

    class FakeWorker:
        def __init__(self, *args, **kwargs):
            pass

        def init(self, *args, **kwargs):
            pass

        def close(self):
            pass

    class FakeCommandSock:
        def __init__(self):
            self.timeout = None

        def getsockname(self):
            return ("127.0.0.1", 12345)

        def settimeout(self, timeout):
            self.timeout = timeout

        def accept(self):
            if self.timeout is None:
                raise AssertionError("command accept has no timeout")
            raise socket.timeout("command attach timed out")

        def close(self):
            pass

    class FakeHealthSock:
        def getsockname(self):
            return ("127.0.0.1", 12346)

        def close(self):
            pass

    command_sock = FakeCommandSock()
    sockets = [command_sock, FakeHealthSock()]
    ready_r, ready_w = os.pipe()

    monkeypatch.setattr(remote_l3_session, "Worker", FakeWorker)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda manifest: {})
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda manifest, worker: {})
    monkeypatch.setattr(remote_l3_session, "_bind_listener", lambda _host, _port=0: sockets.pop(0))
    monkeypatch.setattr(remote_l3_session, "_health_loop", lambda *args: None)

    try:
        # 5s startup budget (deadline 1005), 30s runtime timeout — deliberately different.
        rc = remote_l3_session.run_session(
            _manifest(startup_deadline_monotonic=1005.0, session_timeout_s=30.0), ready_w
        )
        assert rc == 1
    finally:
        os.close(ready_r)

    # accept timeout = startup_deadline - now() = 5.0, NOT the 30s session timeout.
    assert command_sock.timeout == 5.0


def test_run_session_forces_command_conn_blocking_for_idle(monkeypatch):
    # A finite timeout on the command connection would self-destruct a healthy but
    # idle session (read_frame idle-waiting for the next command would raise). The
    # accept()'d socket inherits socket.getdefaulttimeout() (a user module could
    # have set it), so the runner must explicitly force it blocking.
    clock = _Clock(1000.0)
    monkeypatch.setattr(remote_l3_session.time, "monotonic", clock.monotonic)

    class FakeConn:
        def __init__(self):
            self.timeout = 0.05  # hostile: a non-None default timeout was inherited

        def settimeout(self, t):
            self.timeout = t

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    fake_conn = FakeConn()

    class FakeWorker:
        def __init__(self, *args, **kwargs):
            pass

        def init(self, *args, **kwargs):
            pass

        def close(self):
            pass

    class FakeCommandSock:
        def getsockname(self):
            return ("127.0.0.1", 12345)

        def settimeout(self, timeout):
            pass

        def accept(self):
            return fake_conn, ("127.0.0.1", 1)

        def close(self):
            pass

    class FakeHealthSock:
        def getsockname(self):
            return ("127.0.0.1", 12346)

        def close(self):
            pass

    sockets = [FakeCommandSock(), FakeHealthSock()]
    ready_r, ready_w = os.pipe()

    monkeypatch.setattr(remote_l3_session, "Worker", FakeWorker)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda manifest: {})
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda manifest, worker: {})
    monkeypatch.setattr(remote_l3_session, "_bind_listener", lambda _host, _port=0: sockets.pop(0))
    monkeypatch.setattr(remote_l3_session, "_health_loop", lambda *args: None)
    monkeypatch.setattr(remote_l3_session, "_run_command_loop", lambda *args, **kwargs: None)

    try:
        rc = remote_l3_session.run_session(
            _manifest(startup_deadline_monotonic=1005.0, session_timeout_s=0.05), ready_w
        )
        assert rc == 0
    finally:
        os.close(ready_r)

    # Forced blocking before the command loop, regardless of the inherited default.
    assert fake_conn.timeout is None


def test_run_session_gives_remote_worker_its_parent_topology_id(monkeypatch):
    captured = {}

    class FakeWorker:
        def __init__(self, *args, **kwargs):
            captured["worker"] = self

        def init(self, *args, **kwargs):
            raise RuntimeError("stop after worker construction")

        def close(self):
            pass

    monkeypatch.setattr(remote_l3_session, "Worker", FakeWorker)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda manifest: {})
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda manifest, worker: {})

    ready = []
    rc = remote_l3_session.run_session(
        _manifest(worker_id=7, startup_remaining_s=1.0),
        None,
        ready_writer=ready.append,
    )

    assert rc == 1
    assert captured["worker"]._topology_worker_id == 7
    assert ready and ready[0]["ok"] is False


def test_run_session_bounds_subtree_by_startup_remaining_not_session_timeout(monkeypatch):
    """The inner subtree deadline comes from the parent's startup_remaining_s
    (its slice of the single root startup budget), not the runtime command
    session_timeout_s — the two are deliberately different here."""

    captured = {}

    class FakeWorker:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def init(self, *args, _startup_deadline=None, **kwargs):
            captured["deadline"] = _startup_deadline
            captured["runtime_env"] = kwargs["runtime_env"]
            captured["at"] = time.monotonic()

        def close(self):
            self.closed = True

    class FakeCommandSock:
        def getsockname(self):
            return ("127.0.0.1", 12345)

        def settimeout(self, timeout):
            pass

        def accept(self):
            raise socket.timeout("stop after init")

        def close(self):
            pass

    class FakeHealthSock:
        def getsockname(self):
            return ("127.0.0.1", 12346)

        def close(self):
            pass

    sockets = [FakeCommandSock(), FakeHealthSock()]
    ready_r, ready_w = os.pipe()

    monkeypatch.setattr(remote_l3_session, "Worker", FakeWorker)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", lambda manifest: {})
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda manifest, worker: {})
    monkeypatch.setattr(remote_l3_session, "_bind_listener", lambda _host, _port=0: sockets.pop(0))
    monkeypatch.setattr(remote_l3_session, "_health_loop", lambda *args: None)

    try:
        manifest = _manifest(session_timeout_s=0.01, startup_remaining_s=50.0, runtime_env={"ring_heap": 4096})
        remote_l3_session.run_session(manifest, ready_w)
    finally:
        os.close(ready_r)

    assert captured["runtime_env"].ring_heap == [4096] * 4
    budget = captured["deadline"] - captured["at"]
    # ~50s startup budget, not the 0.01s runtime command timeout.
    assert 40.0 < budget <= 50.0


def test_run_session_builds_deadline_before_registry_install(monkeypatch):
    # The runner establishes its single deadline before registry install, so that
    # time is charged against the budget rather than restarting a fresh slice at
    # inner init.
    clock = _Clock(1000.0)
    monkeypatch.setattr(remote_l3_session.time, "monotonic", clock.monotonic)
    captured: dict = {}

    class FakeWorker:
        def __init__(self, *args, **kwargs):
            pass

        def init(self, *args, _startup_deadline=None, **kwargs):
            captured["deadline"] = _startup_deadline

        def close(self):
            pass

    def slow_dispatch_registry(manifest):
        clock.advance(5.0)  # registry install consumes the budget
        return {}

    class FakeCommandSock:
        def getsockname(self):
            return ("127.0.0.1", 12345)

        def settimeout(self, timeout):
            pass

        def accept(self):
            raise socket.timeout("stop after init")

        def close(self):
            pass

    class FakeHealthSock:
        def getsockname(self):
            return ("127.0.0.1", 12346)

        def close(self):
            pass

    sockets = [FakeCommandSock(), FakeHealthSock()]
    ready_r, ready_w = os.pipe()

    monkeypatch.setattr(remote_l3_session, "Worker", FakeWorker)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", slow_dispatch_registry)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda manifest, worker: {})
    monkeypatch.setattr(remote_l3_session, "_bind_listener", lambda _host, _port=0: sockets.pop(0))
    monkeypatch.setattr(remote_l3_session, "_health_loop", lambda *args: None)

    try:
        remote_l3_session.run_session(_manifest(session_timeout_s=0.01, startup_remaining_s=50.0), ready_w)
    finally:
        os.close(ready_r)

    # deadline built at t=1000 (before the 5s registry install) => 1050, NOT the
    # 1005 + 50 = 1055 a post-registry rebuild would give.
    assert captured["deadline"] == 1050.0


def test_run_session_uses_daemon_absolute_deadline_verbatim(monkeypatch):
    # Given the daemon's shared-clock absolute deadline, the runner uses it as-is
    # — its deadline equals the daemon's regardless of spawn/import/registry time.
    clock = _Clock(1000.0)
    monkeypatch.setattr(remote_l3_session.time, "monotonic", clock.monotonic)
    captured: dict = {}

    class FakeWorker:
        def __init__(self, *args, **kwargs):
            pass

        def init(self, *args, _startup_deadline=None, **kwargs):
            captured["deadline"] = _startup_deadline

        def close(self):
            pass

    def slow_dispatch_registry(manifest):
        clock.advance(7.0)  # spawn/import/registry cost — must NOT extend the deadline
        return {}

    class FakeCommandSock:
        def getsockname(self):
            return ("127.0.0.1", 12345)

        def settimeout(self, timeout):
            pass

        def accept(self):
            raise socket.timeout("stop after init")

        def close(self):
            pass

    class FakeHealthSock:
        def getsockname(self):
            return ("127.0.0.1", 12346)

        def close(self):
            pass

    sockets = [FakeCommandSock(), FakeHealthSock()]
    ready_r, ready_w = os.pipe()

    monkeypatch.setattr(remote_l3_session, "Worker", FakeWorker)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_dispatcher_registry", slow_dispatch_registry)
    monkeypatch.setattr(remote_l3_session, "_install_manifest_inner_registry", lambda manifest, worker: {})
    monkeypatch.setattr(remote_l3_session, "_bind_listener", lambda _host, _port=0: sockets.pop(0))
    monkeypatch.setattr(remote_l3_session, "_health_loop", lambda *args: None)

    try:
        remote_l3_session.run_session(_manifest(startup_deadline_monotonic=1042.0, session_timeout_s=0.01), ready_w)
    finally:
        os.close(ready_r)

    # Uses the daemon's absolute deadline verbatim (1042), not now()+something.
    assert captured["deadline"] == 1042.0


def test_cancel_before_task_skips_callback_and_next_sequence_runs(monkeypatch):
    digest = bytes(32)
    entries = []
    replies = []
    session = SessionCancellation()
    session.accept_frame(
        wire.decode_frame(wire.encode_frame(wire.FrameHeader(wire.FrameType.CANCEL_TASK, 1, 0, 9), b"")), 1, 0
    )
    frames = iter(
        [
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.TASK, 1, 0, seq), payload=bytes([seq]))
            for seq in (9, 10)
        ]
        + [SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 11))]
    )
    monkeypatch.setattr(remote_l3_session, "read_frame", lambda _conn: next(frames))
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda data: wire.TaskPayloadWire(digest, CallConfig(), wire.RemoteTaskArgsWire((), (), (data[0],), b"")),
    )

    def send(_conn, header, payload):
        if header.frame_type is wire.FrameType.COMPLETION:
            sequence, code = struct.unpack_from("<Qi", payload)
            assert header.sequence == sequence
            replies.append((sequence, code))

    def record_entry(_orch, args, _config):
        entries.append(args.scalar(0))

    monkeypatch.setattr(remote_l3_session, "send_frame", send)
    with Worker(level=3, num_sub_workers=1) as worker:
        worker.init()
        remote_l3_session._run_command_loop(
            Mock(), _manifest(), worker, manifest_dispatch_registry={digest: record_entry}, cancellation=session
        )
    assert replies == [(9, 108), (10, 0)]
    assert entries == [10]


def test_active_cancel_retries_memory_error_and_ignores_retired_sequence():
    cancel = SessionCancellation()
    worker, orch = object(), Mock()
    orch._request_parent_cancel.side_effect = (MemoryError(), None)
    with cancel.task(9, worker):
        bind_parent_run(worker, orch, 27)
        cancel.request(9)
    with cancel.task(10, worker):
        bind_parent_run(worker, orch, 28)
        cancel.request(9)
    assert [call.args for call in orch._request_parent_cancel.call_args_list] == [(27,), (27,)]


@pytest.mark.parametrize("abandon", [False, True], ids=["retired", "quarantined"])
def test_inline_backings_close_independently_after_the_run_releases_its_args(monkeypatch, abandon):
    digest = bytes(32)
    first, second = Mock(), Mock()
    first.close.side_effect = RuntimeError("inline close failed")
    frames = iter(
        [
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.TASK, 1, 0, 9), payload=digest),
            SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 10)),
        ]
    )
    replies = []
    monkeypatch.setattr(remote_l3_session, "read_frame", lambda _: next(frames))
    monkeypatch.setattr(
        remote_l3_session,
        "decode_task_payload",
        lambda _: SimpleNamespace(callable_digest=digest, args=(), config=CallConfig()),
    )
    monkeypatch.setattr(remote_l3_session, "_materialize_task_args", lambda *a, **kw: (TaskArgs(), [first, second]))

    def send(_conn, header, payload):
        if header.frame_type == wire.FrameType.COMPLETION:
            replies.append(payload)

    def graph(*_args):
        if abandon:
            raise RuntimeError("original graph error 106")

    monkeypatch.setattr(remote_l3_session, "send_frame", send)
    close_result = pytest.raises(RuntimeError, match="inline close failed") if abandon else contextlib.nullcontext()
    with close_result, Worker(level=3, num_sub_workers=1) as worker:
        worker.init()
        if abandon:
            monkeypatch.setattr(worker._orch, "_fail_run_submission", Mock(side_effect=MemoryError()))
        remote_l3_session._run_command_loop(Mock(), _manifest(), worker, manifest_dispatch_registry={digest: graph})
        assert len(replies) == 1
        if abandon:
            assert b"original graph error 106" in replies[0]
            assert b"inline close failed" not in replies[0]
            assert len(worker._abandoned_run_handles) == 1
            first.close.assert_not_called()
            second.close.assert_not_called()
        else:
            assert b"inline close failed" in replies[0]
            second.close.assert_called_once_with()
    first.close.assert_called_once_with()
    second.close.assert_called_once_with()


@pytest.mark.parametrize("high_fd", [False, True], ids=["ordinary-fd", "fd-above-1023"])
def test_live_task_can_receive_a_fragmented_cancel_on_tcp_health_lane(high_fd, request):
    worker, orch = object(), Mock()
    cancelled = threading.Event()
    orch._request_parent_cancel.side_effect = lambda _run: cancelled.set()
    stop = threading.Event()
    session = SessionCancellation()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    address = listener.getsockname()
    server = listener
    if high_fd:
        fcntl = pytest.importorskip("fcntl")
        resource = pytest.importorskip("resource")
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != resource.RLIM_INFINITY and hard <= 1024:
            listener.close()
            pytest.skip("requires an available fd above 1023")
        if soft != resource.RLIM_INFINITY and soft <= 1024:
            resource.setrlimit(resource.RLIMIT_NOFILE, (1025, hard))
            request.addfinalizer(lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard)))

        def accept_high_fd():
            conn, address = listener.accept()
            with conn:
                return socket.socket(fileno=fcntl.fcntl(conn, fcntl.F_DUPFD_CLOEXEC, 1024)), address

        server = Mock(wraps=listener, accept=accept_high_fd)
    reader = threading.Thread(target=remote_l3_session._health_loop, args=(server, stop, 21, 3, session))
    reader.start()
    try:
        with socket.create_connection(address, timeout=3) as parent, session.task(17, worker):
            bind_parent_run(worker, orch, 44)
            assert wire.read_frame(parent).header.frame_type == wire.FrameType.HEALTH
            frame = wire.encode_frame(wire.FrameHeader(wire.FrameType.CANCEL_TASK, 21, 3, 17), b"")
            parent.sendall(frame[:8])
            assert wire.read_frame(parent).header.frame_type == wire.FrameType.HEALTH
            orch._request_parent_cancel.assert_not_called()
            parent.sendall(frame[8:])
            assert cancelled.wait(2)
            orch._request_parent_cancel.assert_called_once_with(44)
    finally:
        stop.set()
        reader.join(3)
    assert not reader.is_alive()


def test_health_loop_closes_active_connection_on_stop():
    stop = threading.Event()

    class FakeConn:
        def __init__(self):
            self.closed = False

        def settimeout(self, timeout):
            pass

        def sendall(self, data):
            stop.set()

        def close(self):
            self.closed = True

    class FakeSock:
        def __init__(self, conn):
            self.conn = conn
            self.closed = False

        def settimeout(self, timeout):
            pass

        def accept(self):
            return self.conn, ("127.0.0.1", 1)

        def close(self):
            self.closed = True

    conn = FakeConn()
    sock = FakeSock(conn)

    remote_l3_session._health_loop(cast(socket.socket, sock), stop, session_id=1, worker_id=0)

    assert sock.closed
    assert conn.closed


class _FakeProc:
    """A runner that never exits on its own — models a ready, live session."""

    pid = 4242

    def __init__(self):
        self.terminated = False
        self.killed = False

    def wait(self, timeout=None):
        raise remote_l3_worker.subprocess.TimeoutExpired(cmd="runner", timeout=timeout if timeout is not None else 0.0)

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class _SyncThread:
    """Runs the reaper target inline so hand-off is deterministically observable
    (no scheduler race): construction+start executes the target immediately."""

    def __init__(self, *, target, args, daemon):
        self._target = target
        self._args = args

    def start(self):
        self._target(*self._args)


def _start_must_not_run(manifest):
    raise AssertionError("_start_session must not run when the handshake read fails")


def _serve(monkeypatch, *, read=None, start=None, send=None, thread: type = _SyncThread):
    """Install the common _serve_connection collaborators and return the spy
    lists (sent, reaped, reclaimed)."""
    sent: list = []
    reaped: list = []
    reclaimed: list = []
    if read is not None:
        monkeypatch.setattr(remote_l3_worker, "_read_json", read)
    if start is not None:
        monkeypatch.setattr(remote_l3_worker, "_start_session", start)
    if send is None:
        send = lambda conn, payload: sent.append(payload)  # noqa: E731
    monkeypatch.setattr(remote_l3_worker, "_send_json", send)
    monkeypatch.setattr(remote_l3_worker, "_reap_session_runner", lambda p: reaped.append(p))
    monkeypatch.setattr(remote_l3_worker, "_wait_or_kill_runner", lambda p, **kw: reclaimed.append(p))
    monkeypatch.setattr(remote_l3_worker.threading, "Thread", thread)
    return sent, reaped, reclaimed


def test_serve_connection_hands_off_runner_after_send_returns(monkeypatch):
    proc = _FakeProc()
    sent, reaped, reclaimed = _serve(
        monkeypatch,
        read=lambda conn: {"manifest": True},
        start=lambda manifest: ({"ok": True, "pid": proc.pid}, proc),
    )

    remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert sent == [{"ok": True, "pid": proc.pid}]
    assert reaped == [proc]  # send returned → runner handed to the reaper exactly once
    assert reclaimed == []  # ownership transferred, so the finally does not reclaim


def test_serve_connection_reclaims_runner_when_send_raises(monkeypatch):
    proc = _FakeProc()

    def broken_send(conn, payload):
        raise BrokenPipeError("parent disconnected before reply")

    _sent, reaped, reclaimed = _serve(
        monkeypatch,
        read=lambda conn: {"manifest": True},
        start=lambda manifest: ({"ok": True, "pid": proc.pid}, proc),
        send=broken_send,
    )

    # A dead parent on the reply must not escape this connection.
    remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert reclaimed == [proc]  # undelivered runner reclaimed exactly once
    assert reaped == []  # never handed off


def test_serve_connection_reclaims_runner_when_reaper_launch_fails(monkeypatch):
    proc = _FakeProc()

    class _FailingThread:
        def __init__(self, *, target, args, daemon):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    sent, reaped, reclaimed = _serve(
        monkeypatch,
        read=lambda conn: {"manifest": True},
        start=lambda manifest: ({"ok": True, "pid": proc.pid}, proc),
        thread=_FailingThread,
    )

    # Thread exhaustion at reaper launch must neither escape the connection nor
    # orphan the runner.
    remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert sent == [{"ok": True, "pid": proc.pid}]  # reply was delivered
    assert reaped == []
    assert reclaimed == [proc]  # runner reclaimed exactly once


def test_serve_connection_swallows_error_reply_send_failure(monkeypatch):
    def bad_start(manifest):
        raise ValueError("bad manifest")

    def broken_send(conn, payload):
        raise ConnectionResetError("parent disconnected before error reply")

    _sent, _reaped, reclaimed = _serve(
        monkeypatch,
        read=lambda conn: {"manifest": True},
        start=bad_start,
        send=broken_send,
    )

    # No runner was ever created and the error reply cannot land — nothing to
    # reclaim, nothing escapes.
    remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert reclaimed == []


def test_serve_connection_survives_truncated_frame(monkeypatch):
    def eof(conn):
        raise EOFError("remote daemon socket closed")

    _sent, _reaped, reclaimed = _serve(
        monkeypatch,
        read=eof,
        start=_start_must_not_run,
    )

    # A truncated / closed frame is an ordinary handshake failure: no runner, no
    # escape.
    remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert reclaimed == []


def test_serve_connection_reports_real_error_to_live_parent(monkeypatch):
    def bad_start(manifest):
        raise ValueError("bad manifest")

    sent, _reaped, _reclaimed = _serve(
        monkeypatch,
        read=lambda conn: {"manifest": True},
        start=bad_start,
    )

    remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert len(sent) == 1
    assert sent[0]["ok"] is False
    assert "ValueError" in sent[0]["error"]


def test_serve_connection_propagates_control_exception_from_handshake(monkeypatch):
    def interrupt(conn):
        raise KeyboardInterrupt

    sent, _reaped, reclaimed = _serve(
        monkeypatch,
        read=interrupt,
        start=_start_must_not_run,
    )

    # KeyboardInterrupt is BaseException: it propagates for clean shutdown rather
    # than being caught into a spurious error reply.
    with pytest.raises(KeyboardInterrupt):
        remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert sent == []
    assert reclaimed == []


def test_serve_connection_reclaims_runner_and_propagates_control_exception_on_send(monkeypatch):
    proc = _FakeProc()

    def interrupt_send(conn, payload):
        raise KeyboardInterrupt

    _sent, reaped, reclaimed = _serve(
        monkeypatch,
        read=lambda conn: {"manifest": True},
        start=lambda manifest: ({"ok": True, "pid": proc.pid}, proc),
        send=interrupt_send,
    )

    # The control exception unwinds, but the live runner is reclaimed exactly
    # once before it propagates.
    with pytest.raises(KeyboardInterrupt):
        remote_l3_worker._serve_connection(cast(socket.socket, object()))

    assert reaped == []
    assert reclaimed == [proc]


class _FakeConn:
    def __init__(self):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False


class _FakeServer:
    def __init__(self, conns):
        self._conns = list(conns)

    def accept(self):
        if self._conns:
            return self._conns.pop(0), ("127.0.0.1", 0)
        raise OSError("listener closed")


def test_serve_loop_serves_every_connection_and_stops_on_listener_close(monkeypatch):
    served: list = []
    monkeypatch.setattr(remote_l3_worker, "_serve_connection", lambda conn: served.append(conn))

    conns = [_FakeConn(), _FakeConn(), _FakeConn()]
    remote_l3_worker._serve_loop(cast(socket.socket, _FakeServer(conns)))

    # Every connection was handled (loop survived each) and the loop exited
    # cleanly when accept() reported the listener closed; each conn was closed.
    assert served == conns
    assert all(c.closed for c in conns)


def _serve_bounded(listener, n):
    for _ in range(n):
        conn, _addr = listener.accept()
        with conn:
            remote_l3_worker._serve_connection(conn)


def _bounded_daemon(listener, n):
    thread = threading.Thread(target=_serve_bounded, args=(listener, n), daemon=True)
    thread.start()
    return thread


def _new_listener():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    return listener, listener.getsockname()[1]


def _send_manifest(sock):
    data = json.dumps({"any": "manifest"}).encode("utf-8")
    sock.sendall(struct.pack("<I", len(data)) + data)


def test_serve_real_socket_isolates_dead_parent_then_serves_next(monkeypatch):
    procs: list = []
    reclaimed: list = []
    first_conn: dict = {"conn": None}
    real_send = remote_l3_worker._send_json

    def fake_start(manifest):
        proc = _FakeProc()
        procs.append(proc)
        return {"ok": True, "pid": proc.pid}, proc

    def flaky_send(conn, payload):
        # Every send on the first accepted connection raises, so the pre-fix
        # success-reply-then-error-reply pair both failed and escaped the loop.
        if first_conn["conn"] is None:
            first_conn["conn"] = conn
        if conn is first_conn["conn"]:
            raise BrokenPipeError("parent disconnected before reply")
        real_send(conn, payload)

    monkeypatch.setattr(remote_l3_worker, "_start_session", fake_start)
    monkeypatch.setattr(remote_l3_worker, "_wait_or_kill_runner", lambda p, **kw: reclaimed.append(p))
    monkeypatch.setattr(remote_l3_worker, "_reap_session_runner", lambda p: None)
    monkeypatch.setattr(remote_l3_worker, "_send_json", flaky_send)

    listener, port = _new_listener()
    server_thread = _bounded_daemon(listener, 2)
    replies: dict = {}
    try:
        c1 = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        c1.settimeout(5.0)
        try:
            _send_manifest(c1)
            with contextlib.suppress(OSError, EOFError):
                replies["c1"] = remote_l3_worker._read_json(c1)
        finally:
            c1.close()

        c2 = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        c2.settimeout(5.0)
        try:
            _send_manifest(c2)
            replies["c2"] = remote_l3_worker._read_json(c2)
        finally:
            c2.close()
    finally:
        server_thread.join(timeout=5.0)
        listener.close()

    assert not server_thread.is_alive()
    assert replies.get("c2", {}).get("ok") is True  # second parent still served
    assert "c1" not in replies  # first parent got no reply (send failed)
    assert reclaimed == [procs[0]]  # only the undelivered first runner reclaimed


def test_serve_real_socket_survives_truncated_frame_then_serves_next(monkeypatch):
    procs: list = []

    def fake_start(manifest):
        proc = _FakeProc()
        procs.append(proc)
        return {"ok": True, "pid": proc.pid}, proc

    monkeypatch.setattr(remote_l3_worker, "_start_session", fake_start)
    monkeypatch.setattr(remote_l3_worker, "_reap_session_runner", lambda p: None)

    listener, port = _new_listener()
    server_thread = _bounded_daemon(listener, 2)
    reply = None
    try:
        # c1: a truncated frame (length prefix promises more than is sent), then
        # close — the daemon's real _read_json hits EOF.
        c1 = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        try:
            c1.sendall(struct.pack("<I", 64) + b"{partial")
        finally:
            c1.close()

        c2 = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        c2.settimeout(5.0)
        try:
            _send_manifest(c2)
            reply = remote_l3_worker._read_json(c2)
        finally:
            c2.close()
    finally:
        server_thread.join(timeout=5.0)
        listener.close()

    assert not server_thread.is_alive()
    assert reply is not None and reply["ok"] is True  # next connection served after EOF


def _bare_l3_worker():
    """An L3 Worker with the state ``_create_buffer_locked`` and ``release_buffer`` read — no
    fork, no device, no ``init()``."""
    w = Worker.__new__(Worker)
    w.level = 3
    w._chip_shms = [object()]
    w._sub_shms = []
    w._next_level_shms = []
    w._registry_lock = threading.Lock()
    w._owner_instance_id = mint_owner_instance_id()
    w._buffer_identity_allocator = LocalEndpointBufferIdentityAllocator(w._owner_instance_id)
    w._buffers = {}
    w._hierarchical_start_mu = threading.Lock()
    w._hierarchical_start_cv = threading.Condition(w._hierarchical_start_mu)
    w._accepted_run_handles = set()
    w._abandoned_run_handles = []
    # Run admission is shared/exclusive now, not a plain Lock: production code calls
    # `.exclusive()` / `.shared()` on it, so the stand-in has to be the real type.
    w._submit_mu = _SharedExclusiveLock()
    w._chip_run_touched_identities = {}
    w._chip_import_registry = None
    w._reexport_by_source = {}
    w._worker = None
    return w


def test_owner_buffer_entry_reads_the_buffer_backing():
    # An ALLOC_REMOTE_BUFFER entry holds a Worker-owned Buffer: the address the copy and TASK paths
    # dereference is the Buffer's own mapping, and the name EXPORT_BUFFER hands out is its shm's.
    w = _bare_l3_worker()
    buffer = w._create_buffer_locked(64)
    entry = remote_l3_session._RemoteBufferEntry(
        buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_DEVICE, owner=w
    )
    assert entry.addr == buffer.base
    assert buffer.shm is not None
    assert entry.shm_name == buffer.shm.name

    entry.close(unlink=True)
    assert buffer.shm is None  # closed and unlinked by its owner
    assert not w._buffers  # and the owner's registry entry went with it
    assert entry.owner is None


def test_owner_buffer_entry_retains_owner_across_a_rejected_release():
    # close() must not clear self.owner before release_buffer() actually succeeds: if it raises
    # (an in-flight run still references this identity), a retried close() has to go through the
    # guard again, not fall through to a direct self.data.close() that bypasses it.
    w = _bare_l3_worker()
    buffer = w._create_buffer_locked(64)
    entry = remote_l3_session._RemoteBufferEntry(
        buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_DEVICE, owner=w
    )
    resources = _RunResources()
    resources.touched_identities.add(buffer.identity)
    handle = RunHandle(w, run_id=1, keepalive=())
    handle._resources = resources
    handle._cleanup_published = False
    w._accepted_run_handles.add(handle)

    with pytest.raises(RuntimeError, match="in-flight run"):
        entry.close(unlink=True)
    assert entry.owner is w
    assert not buffer.closed
    assert w._buffers  # registry entry survives the rejection too

    handle._cleanup_published = True
    entry.close(unlink=True)
    assert buffer.closed
    assert not w._buffers
    assert entry.owner is None


def test_session_scoped_buffer_entry_closes_its_own_backing():
    # A runner with no forked child mints the backing itself, so the entry has no owning Worker and
    # the loop's exit is what releases it.
    buffer = create_host_shared_buffer(64, mint_owner_instance_id(), buffer_id=7)
    entry = remote_l3_session._RemoteBufferEntry(buffer, 64, 1, remote_l3_session.RemoteAddressSpace.REMOTE_DEVICE)
    assert entry.addr == buffer.base
    assert buffer.shm is not None
    assert entry.shm_name == buffer.shm.name

    entry.close(unlink=True)
    assert buffer.shm is None


@pytest.mark.parametrize("mutation", [None, "identity", "backend", "extent", "generation", "offset"])
def test_remote_materializer_revalidates_borrowed_backing(mutation):
    borrowed = wrap_vmm_window(0x12340000, 128, mint_owner_instance_id(), 7, owner_worker_id=0)
    ordinary = create_host_shared_buffer(128, mint_owner_instance_id(), buffer_id=9)
    reference = buffer_reference(borrowed)
    changes = {
        "identity": {"identity": CanonicalIdentity(mint_owner_instance_id(), 7, 1)},
        "backend": {"backend_kind": BackendKind.VMM_WINDOW, "body": (0x12340000).to_bytes(8, "little")},
        "extent": {"nbytes": 64},
    }
    entries = {
        (1, 1): remote_l3_session._RemoteBufferEntry(
            borrowed, 128, 1, wire.RemoteAddressSpace.REMOTE_DEVICE, borrowed_domain=(7, 1)
        ),
        (2, 1): remote_l3_session._RemoteBufferEntry(ordinary, 128, 1, wire.RemoteAddressSpace.REMOTE_DEVICE),
    }
    tensors = (
        replace(reference, **changes.get(mutation, {})).tensor([32], DataType.UINT8, byte_offset=16),
        remote_sidecar_tensor((32,), DataType.UINT8.value, 128, 0, 2, 1, ordinary.address_space, byte_offset=16),
    )
    desc = wire.RemoteTensorDesc(
        wire.RemoteAddressSpace.REMOTE_DEVICE,
        0,
        1,
        24 if mutation == "offset" else 16,
        32,
        0,
        0,
        2 if mutation == "generation" else 1,
        0,
        0,
        0,
    )
    try:
        with (
            pytest.raises((ValueError, KeyError), match="registered descriptor|stale|byte_offset")
            if mutation
            else contextlib.nullcontext()
        ):
            args, inline = remote_l3_session._materialize_task_args(
                wire.RemoteTaskArgsWire(
                    tensors,
                    (
                        wire.RemoteTensorSidecar(True, desc),
                        wire.RemoteTensorSidecar(True, replace(desc, buffer_id=2)),
                    ),
                    (42,),
                    b"",
                ),
                entries,
                0,
                mint_inline_buffer=lambda _: pytest.fail("borrowed materialization allocated storage"),
            )
        if mutation is None:
            assert inline == [] and args.tensor(0).buffer == borrowed.to_descriptor()
            assert args.tensor(1).buffer == ordinary.to_descriptor()
            assert (args.tensor(0).byte_offset, args.tensor(1).byte_offset, args.scalar(0)) == (16, 16, 42)
            entries[(1, 1)].close(unlink=True)
            assert not borrowed.closed
    finally:
        ordinary.close()


@pytest.mark.parametrize("scenario", ["reuse", "conflict", "abort", "release", "missing", "reply"])
def test_borrowed_session_commit_and_revocation(monkeypatch, scenario):
    borrowed = wrap_vmm_window(0x12340000, 128, mint_owner_instance_id(), 7, owner_worker_id=0)
    members = (domain_wire.GlobalDomainMember(0, 0, 0, 0),)
    init = domain_wire.GlobalCommInitCommand("unit", "a" * 64, "sim", 0, 1, members)
    command = domain_wire.GlobalDomainCommand(
        domain_wire.GlobalDomainPhase.COMMIT,
        7,
        1,
        "tp",
        "sim",
        128,
        members,
        (domain_wire.GlobalDomainBuffer("payload", 128),),
        (domain_wire.GlobalDomainDescriptor(domain_wire.GLOBAL_DOMAIN_VERSION, 1, 0, 1, 4096, b"unit"),),
        owner_instance_id=mint_owner_instance_id(),
    )
    releases, replies = [], {}

    def commit(candidate):
        if candidate != command:
            raise ValueError("COMMIT differs from prepared domain")
        if scenario == "missing":
            raise ValueError("no registered backing")
        return (borrowed,)

    inner = SimpleNamespace(
        level=3,
        _commit_global_domain_node=commit,
        _release_global_domain_node=lambda _command, **_kwargs: releases.append(_command),
    )
    commands = {
        "commit": (wire.ControlName.ALLOC_DOMAIN, domain_wire.encode_domain_command(command)),
        "conflict": (wire.ControlName.ALLOC_DOMAIN, domain_wire.encode_domain_command(replace(command, name="other"))),
        "abort": (
            wire.ControlName.ALLOC_DOMAIN,
            domain_wire.encode_domain_command(
                replace(command, phase=domain_wire.GlobalDomainPhase.ABORT, descriptors=())
            ),
        ),
        "release": (
            wire.ControlName.RELEASE_DOMAIN,
            domain_wire.encode_release_command(domain_wire.GlobalDomainReleaseCommand(7, 1)),
        ),
        "free": (wire.ControlName.FREE_REMOTE_BUFFER, struct.pack("<iQQ", 0, 1, 1)),
        "copy_to": (wire.ControlName.COPY_TO_REMOTE, struct.pack("<iQQQQ", 0, 1, 1, 0, 4) + b"data"),
        "copy_from": (wire.ControlName.COPY_FROM_REMOTE, struct.pack("<iQQQQ", 0, 1, 1, 0, 4)),
        "export": (wire.ControlName.EXPORT_BUFFER, struct.pack("<iQQQQI", 0, 1, 1, 0, 4, 3) + struct.pack("<II", 0, 0)),
    }
    actions = {
        "reuse": ["commit", "commit", "free", "copy_to", "copy_from", "export"],
        "conflict": ["commit", "conflict", "copy_from", "commit"],
        "abort": ["commit", "abort", "copy_from"],
        "release": ["commit", "release", "copy_from"],
        "missing": ["commit", "copy_from"],
        "reply": ["commit", "copy_from"],
    }[scenario]
    controls = [(wire.ControlName.COMM_INIT, domain_wire.encode_comm_init(init))] + [
        commands[action] for action in actions
    ]
    frames = [
        SimpleNamespace(
            header=wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, sequence),
            payload=struct.pack("<III", int(name), 1, len(payload)) + payload,
        )
        for sequence, (name, payload) in enumerate(controls, 1)
    ]
    frames.append(SimpleNamespace(header=wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, len(frames) + 1)))
    frames = iter(frames)
    interrupted = []

    def send(_conn, header, payload):
        if header.frame_type is wire.FrameType.CONTROL_REPLY:
            _sequence, name, _version, error, size = struct.unpack_from("<QIIiI", payload)
            if scenario == "reply" and not interrupted and name == wire.ControlName.ALLOC_DOMAIN and not error:
                interrupted.append(True)
                raise RuntimeError("reply interrupted")
            replies[header.sequence] = error, payload[24 : 24 + size].decode(), payload[28 + size :]

    monkeypatch.setattr(remote_l3_session, "read_frame", lambda _conn: next(frames))
    monkeypatch.setattr(remote_l3_session, "send_frame", send)
    for operation in ("memmove", "string_at"):
        monkeypatch.setattr(remote_l3_session.ctypes, operation, lambda *_: pytest.fail("device address dereferenced"))
    remote_l3_session._run_command_loop(
        cast(Any, None), _manifest(cluster_id="unit", global_device_ranks=[0]), cast(Worker, inner)
    )
    results = [replies[sequence] for sequence in range(2, len(controls) + 1)]
    assert not borrowed.closed
    if scenario in ("missing", "reply"):
        assert results[0][0] and results[1][0] and "unknown buffer" in results[1][1]
    else:
        refs = domain_wire.decode_domain_buffer_refs(results[0][2])
        assert refs == ((buffer_reference(borrowed).to_descriptor(), 1, 1),)
        if scenario in ("abort", "release"):
            assert not results[1][0] and len(releases) == 1
            assert results[2][0] and "unknown buffer" in results[2][1]
        else:
            repeated = 1 if scenario == "reuse" else 3
            assert not results[repeated][0] and results[repeated][2] == results[0][2] and releases == []
            assert all(
                error and ("borrowed" in message or "differs" in message)
                for error, message, _ in results[1:repeated] + results[repeated + 1 :]
            )


@pytest.mark.parametrize("failure", ["borrow", "before-free", "after-free"])
def test_session_cleanup_after_device_free_failure(monkeypatch, failure):
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    try:
        RuntimeBuilder(platform="a2a3sim").get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as exc:
        pytest.skip(f"a2a3sim runtime binaries unavailable: {exc}")
    with Worker(level=2, platform="a2a3sim", runtime="tensormap_and_ringbuffer", device_id=0) as worker:
        worker.init()
        baseline = worker.committed_device_memory()
        chip = worker._chip_worker
        assert chip is not None
        native_free = type(chip).free
        releases = []
        token = 1 << 63

        def fail_once(chip, ptr):
            releases.append(ptr)
            if len(releases) == 1:
                if failure == "borrow":
                    chip._vmm_borrow(ptr, 128, token, True)
                    try:
                        return native_free(chip, ptr)
                    finally:
                        chip._vmm_borrow(ptr, 128, token, False)
                if failure == "after-free":
                    native_free(chip, ptr)
                raise RuntimeError("unknown native release outcome")
            return native_free(chip, ptr)

        free = (wire.ControlName.FREE_REMOTE_BUFFER, struct.pack("<iQQ", 0, 1, 1))
        controls = [
            (wire.ControlName.ALLOC_L2_DEVICE_BUFFER, struct.pack("<Q", 128)),
            free,
            (wire.ControlName.COPY_FROM_REMOTE, struct.pack("<iQQQQ", 0, 1, 1, 0, 1)),
            free,
            free,
        ]
        frames = [
            wire.Frame(
                wire.FrameHeader(wire.FrameType.CONTROL, 1, 0, seq), struct.pack("<III", name, 1, len(raw)) + raw
            )
            for seq, (name, raw) in enumerate(controls, 1)
        ]
        frames.append(wire.Frame(wire.FrameHeader(wire.FrameType.SHUTDOWN, 1, 0, 6), b""))
        replies = []

        def send(_conn, header, payload):
            if header.frame_type is wire.FrameType.CONTROL_REPLY:
                _, _, _, error, size = struct.unpack_from("<QIIiI", payload)
                replies.append((error, payload[24 : 24 + size].decode(), worker.committed_device_memory()))

        requests = iter(frames)
        monkeypatch.setattr(type(chip), "free", fail_once)
        monkeypatch.setattr(remote_l3_session, "read_frame", lambda _conn: next(requests))
        monkeypatch.setattr(remote_l3_session, "send_frame", send)
        remote_l3_session._run_command_loop(cast(Any, None), _manifest(remote_worker_level=2), worker)
        assert replies[0][0] == 0 and replies[0][2] == baseline + 128
        assert replies[2][0] and "released buffer" in replies[2][1]
        if failure == "borrow":
            assert replies[1][0] and "still in use" in replies[1][1]
            assert releases == [releases[0], releases[0]]
            assert replies[3:] == [(0, "", baseline), (0, "", baseline)]
        else:
            assert replies[1][0] and "unknown native release outcome" in replies[1][1]
            assert all(error and "not a live device allocation" in msg for error, msg, _ in replies[3:])
            assert len(releases) == 1
            assert worker.committed_device_memory() == baseline + (128 if failure == "before-free" else 0)
    assert not chip.initialized
