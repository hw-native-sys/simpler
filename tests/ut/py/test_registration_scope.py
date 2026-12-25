# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration selects execution targets within the owning subtree."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import Worker, WorkerSpec
from simpler._registration_scope import select_targets
from simpler.task_interface import ChipCallable
from simpler.worker import _Lifecycle


@pytest.fixture
def root():
    def stage(name, key, device):
        return WorkerSpec(
            3,
            name=name,
            worker_id=key,
            children=[WorkerSpec(2, device_id=device), WorkerSpec(kind="sub", name="cpu")],
        )

    pod = WorkerSpec(
        4, name="pod", children=[stage("prefill", 25, 0), stage("decode", 7, 1), WorkerSpec(kind="sub", name="notify")]
    )
    with Worker(WorkerSpec(5, children=[pod]), transport="mailbox") as worker:
        yield worker


def _program(*args):
    pass


def _mpi_parent(spec, *, ready=True):
    worker = Worker(spec, platform="a2a3sim", transport="mpi")
    if ready:
        worker._lifecycle = _Lifecycle.READY
    native = Mock()
    worker._worker = native
    for command in (
        native.remote_prepare_register,
        native.remote_commit_register,
        native.remote_abort_register,
        native.remote_unregister,
    ):
        command.return_value = SimpleNamespace(ok=True)
    return worker, native


def _chip():
    return ChipCallable.build(signature=[], func_name="x", binary=b"x", children=[])


@pytest.mark.parametrize("expire_at", [0, 1, None], ids=["first", "second", "in-time"])
def test_chip_payload_must_be_ready_before_startup_deadline(monkeypatch, expire_at):
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
    worker, native = _mpi_parent(spec, ready=False)
    grant = worker._registration_for(worker.register(_chip()))
    assert grant is not None
    now = 0.0
    build = worker._mpi_chip_payload

    def build_payload(spec, digest):
        nonlocal now
        payload = build(spec, digest)
        now = 12.0 if spec.worker_id == expire_at else 1.0
        return payload

    monkeypatch.setattr("simpler.worker._monotonic", lambda: now)
    monkeypatch.setattr(worker, "_mpi_chip_payload", build_payload)
    if expire_at is None:
        grant.publish(worker, deadline=10.0)
        assert [call.args[0] for call in native.remote_commit_register.call_args_list] == [0, 1]
        native.remote_abort_register.assert_not_called()
    else:
        with pytest.raises(TimeoutError, match="register callable.*deadline"):
            grant.publish(worker, deadline=10.0)
        native.remote_commit_register.assert_not_called()
        assert [call.args[0] for call in native.remote_abort_register.call_args_list] == list(range(expire_at))
        assert not worker._direct_registrations
    attempted = 2 if expire_at is None else expire_at
    assert [call.args[0] for call in native.remote_prepare_register.call_args_list] == list(range(attempted))
    native.remote_unregister.assert_not_called()


@pytest.mark.parametrize("kind", ["chip", "orch", "subtree"])
def test_mpi_prepare_rejection_never_publishes_an_earlier_target(kind):
    devices = [WorkerSpec(2, device_id=i) for i in range(2)]
    stages = [WorkerSpec(3, children=[device]) for device in devices]
    spec = WorkerSpec(3, children=devices) if kind == "chip" else WorkerSpec(4, children=stages)
    worker, native = _mpi_parent(spec)
    native.remote_prepare_register.side_effect = [
        SimpleNamespace(ok=True),
        SimpleNamespace(ok=False, error_message="prepare failed"),
    ]
    with pytest.raises(RuntimeError, match="prepare failed"):
        if kind == "orch":
            worker.register(_program, kind="orch", level=3)
        else:
            worker.register(_chip())
    native.remote_commit_register.assert_not_called()
    native.remote_unregister.assert_not_called()
    assert sorted(call.args[0] for call in native.remote_abort_register.call_args_list) == [0, 1]


@pytest.mark.parametrize("nested", [False, True])
def test_mpi_lost_commit_reply_releases_only_owned_references(nested):
    devices = [WorkerSpec(2, device_id=i) for i in range(3)]
    stages = [WorkerSpec(3, children=[device]) for device in devices]
    spec = WorkerSpec(4, children=stages) if nested else WorkerSpec(3, children=devices)
    worker, native = _mpi_parent(spec)
    native.remote_commit_register.side_effect = [SimpleNamespace(ok=True), TimeoutError("lost commit reply")]
    chip = _chip()
    with pytest.raises(TimeoutError, match="lost commit reply"):
        worker.register(chip)
    assert [call.args[0] for call in native.remote_unregister.call_args_list] == ([0, 1] if nested else [0])
    assert sorted(call.args[0] for call in native.remote_abort_register.call_args_list) == ([2] if nested else [1, 2])
    if nested:
        native.remote_commit_register.side_effect = None
        worker.unregister(worker.register(chip))
    else:
        with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
            worker.register(chip)


@pytest.mark.parametrize("rollback", [False, True])
def test_interrupted_release_finishes_remaining_targets(rollback, capsys):
    worker, native = _mpi_parent(WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(3)]))
    ok = SimpleNamespace(ok=True)
    if rollback:
        native.remote_commit_register.side_effect = [ok, ok, RuntimeError("commit failed")]
    native.remote_unregister.side_effect = [KeyboardInterrupt("stop"), ok, ok]
    chip = _chip()
    with pytest.raises(KeyboardInterrupt, match="stop"):
        worker.unregister(worker.register(chip))
    assert [call.args[0] for call in native.remote_unregister.call_args_list] == ([0, 1] if rollback else [0, 1, 2])
    assert "KeyboardInterrupt" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="REGISTER_CLEANUP_UNCERTAIN"):
        worker.register(chip)


def test_interrupted_isolation_still_fences_scheduler_and_finishes_release(capsys):
    stages = [WorkerSpec(3, children=[WorkerSpec(2, device_id=i)]) for i in range(2)]
    worker, native = _mpi_parent(WorkerSpec(4, children=stages))
    handle = worker.register(_chip())
    native.remote_unregister.side_effect = [RuntimeError("cleanup failed"), SimpleNamespace(ok=True)]
    lock = worker._scheduler_admission_lock

    class InterruptOnce:
        interrupted = False

        def __enter__(self):
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt("isolation")
            lock.acquire()

        def __exit__(self, *_exc):
            lock.release()

    worker._scheduler_admission_lock = InterruptOnce()
    with pytest.raises(KeyboardInterrupt, match="isolation"):
        worker.unregister(handle)
    assert [call.args[0] for call in native.remote_unregister.call_args_list] == [0, 1]
    assert "cleanup failed" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="worker 0 is unavailable"):
        worker.child(worker.topology.workers[0]).register(_program, kind="orch")


@contextmanager
def _pending_unregister(monkeypatch, worker, handle, expected_command):
    started = threading.Event()
    resume = threading.Event()
    native = type(worker._worker)
    send = native.broadcast_control_all

    def pause_unregister(self, pool, command, *args, **kwargs):
        if command == expected_command and not started.is_set():
            started.set()
            assert resume.wait(timeout=5)
        return send(self, pool, command, *args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as executor:
        patch.setattr(native, "broadcast_control_all", pause_unregister)
        release = executor.submit(worker.unregister, handle)
        try:
            assert started.wait(timeout=5)
            yield
        finally:
            resume.set()
        release.result(timeout=5)


@pytest.mark.parametrize("overlap", [False, True])
def test_competing_python_mutations_reject_pending_unregister(monkeypatch, overlap):
    from simpler.worker import _CTRL_PY_UNREGISTER  # noqa: PLC0415

    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub", name=name) for name in ("a", "b")])
    with Worker(spec, transport="mailbox") as worker:
        first = worker.register(_program, kind="sub")
        scope = worker.child("b") if overlap else worker
        other = scope.register(_program, kind="sub") if overlap else first
        worker.init()
        with _pending_unregister(monkeypatch, worker, first, _CTRL_PY_UNREGISTER):
            with pytest.raises(RuntimeError, match="REGISTER_TOMBSTONE_ACTIVE"):
                worker.register(_program, kind="sub")
            with pytest.raises(KeyError, match="UNREGISTER_TOMBSTONE_ACTIVE"):
                scope.unregister(other)
        if overlap:
            scope.unregister(other)
        worker.unregister(worker.register(_program, kind="sub"))


def test_pending_unregister_isolates_forwarded_programs_by_digest(monkeypatch):
    from simpler._scoped_registration import UNREGISTER_SUBTREE  # noqa: PLC0415

    def other_program(args):
        pass

    stages = [WorkerSpec(3, name=name, children=[WorkerSpec(kind="sub", name="cpu")]) for name in ("a", "b")]
    with Worker(WorkerSpec(4, children=stages), transport="mailbox") as worker:
        first, second = (worker.child(name).child("cpu") for name in ("a", "b"))
        handle = worker.register(_program, children=[first])
        other = second.register(other_program, kind="sub")
        worker.init()
        with _pending_unregister(monkeypatch, worker, handle, UNREGISTER_SUBTREE):
            with pytest.raises(RuntimeError, match="REGISTER_TOMBSTONE_ACTIVE"):
                worker.register(_program, children=[first])
            second.unregister(second.register(other_program, kind="sub"))
            second.unregister(other)
            with pytest.raises(KeyError, match="UNREGISTER_TOMBSTONE_ACTIVE"):
                worker.unregister(handle)
        worker.unregister(worker.register(_program, children=[first]))


def test_scope_defaults_and_absolute_levels(root):
    pod = root.topology["pod"]
    # The local entry can capture the live Worker and retire before startup.
    entry = root.register(lambda orch, args, config: root.topology, kind="orch")
    root.unregister(entry)
    prefill, decode = pod.workers
    chip = ChipCallable.build(signature=[], func_name="kernel", binary=b"x", children=[])
    assert select_targets(root, decode, chip) == ("chip", decode.workers)
    assert select_targets(root, pod, _program, kind="orch") == ("orch", (pod,))
    assert select_targets(root, pod, _program, kind="sub") == ("sub", (pod["notify"],))
    assert select_targets(root, pod["notify"], _program, kind="sub") == ("sub", (pod["notify"],))
    assert select_targets(root, root.topology, _program, kind="sub", level=2) == (
        "sub",
        (prefill["cpu"], decode["cpu"]),
    )
    assert select_targets(root, pod, "tasks:stage", level=3, kind="orch") == ("orch", pod.workers)
    with pytest.raises(TypeError, match="ChipCallable"):
        select_targets(root, pod, chip, children=[decode])


def test_child_and_topology_select_the_same_node_across_levels(root):
    pod = root.child("pod")
    decode = pod.child("decode")
    chip = decode.topology.workers[0]
    assert decode.child(chip).topology is chip
    for first, second, kind in ((pod, decode, "orch"), (decode.child("cpu"), pod.child("notify"), "sub")):
        assert select_targets(root, root.topology, _program, children=[second.topology, first]) == (
            kind,
            (first.topology, second.topology),
        )
    with pytest.raises(ValueError, match="duplicate"):
        select_targets(root, pod.topology, _program, children=[decode, decode.topology])
    with pytest.raises(ValueError, match="direct"):
        root.child(chip)
    root.close()
    with pytest.raises(RuntimeError, match="closed"):
        decode.child("cpu")


def test_reject_invalid_targets_and_signatures_before_installation(root):
    pod = root.topology["pod"]
    decode = pod["decode"]
    chip, cpu = decode.children
    for pair in ((chip, cpu), (decode, chip), (decode, cpu)):
        with pytest.raises(ValueError, match="kind"):
            select_targets(root, pod, _program, children=pair)
    for invalid in (pod, pod["prefill"]["cpu"], root.spec.resolve()["pod"]["decode"]["cpu"]):
        with pytest.raises(ValueError, match="scope"):
            select_targets(root, decode, _program, children=[cpu, invalid])
    with pytest.raises(ValueError, match="kind"):
        select_targets(root, pod, _program, children=[cpu], kind="orch")
    with pytest.raises(ValueError, match="level"):
        select_targets(root, pod, _program, children=[decode], level=3)
    with pytest.raises(ValueError, match="empty"):
        select_targets(root, pod, _program, children=[])
    with pytest.raises(ValueError, match="level"):
        select_targets(root, pod, _program, kind="orch", level=5)
    with pytest.raises(ValueError, match="no matching"):
        select_targets(root, pod, _program, kind="orch", level=2)
    with pytest.raises(TypeError, match="kind"):
        select_targets(root, pod, _program)
    with pytest.raises(TypeError, match="orch"):
        select_targets(root, pod, lambda args: None, children=[decode])
    with pytest.raises(TypeError, match="sub"):
        select_targets(root, pod, lambda orch, args, config: None, children=[cpu])
