# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registry transactions hold the public lease through publication and MPI reply.

A concurrent close must drain the transaction. An executor that accepts shutdown
during a control call must still return the original reply and then settle shutdown.
"""

from __future__ import annotations

import contextlib
import queue
import signal
import struct
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import simpler.worker as worker_mod
from _task_interface import ChipCallable  # pyright: ignore[reportMissingImports]
from simpler.worker import RemoteCallable, Worker

from tests.ut.py.mpi_worker_topology import bind_region_ranks, configure_mpi_children

from ._harness import SIM_PLATFORM, SIM_RUNTIME, TEST_WALL_BUDGET_S, ObservedCondition

# Comfortably above every wait these tests actually take, well under any hang.
_TEST_WALL_BUDGET_S = TEST_WALL_BUDGET_S
_DEADLINE_AFTER_WATCHDOG_S = 2 * _TEST_WALL_BUDGET_S


@contextlib.contextmanager
def _hard_timeout(seconds: float):
    """Bound the whole test, including Worker init/close and fixture teardown."""

    def _handler(_signum, _frame):
        raise TimeoutError("admission-fence test exceeded its hard wall budget")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@pytest.fixture(autouse=True)
def _test_wall_timeout():
    with _hard_timeout(_TEST_WALL_BUDGET_S):
        yield


def _chip_callable(func_name: str = "admission_fence") -> ChipCallable:
    return ChipCallable.build(signature=[], func_name=func_name, binary=b"\x00", children=[])


@pytest.fixture
def ready_worker(monkeypatch):
    """Exercise the parent lifecycle against an acknowledged Direct MPI chip route."""
    w = Worker(level=3, platform=SIM_PLATFORM, runtime=SIM_RUNTIME, num_sub_workers=0)
    bind_region_ranks(w, [0])
    native = Mock()
    w._worker = native
    w._lifecycle = worker_mod._Lifecycle.READY
    try:
        yield w
    finally:
        w.close()


class _ParkedTransaction:
    """Park a worker method mid-transaction so close() can be raced against it.

    ``entered`` fires once the patched method has run the real implementation;
    the method then blocks until ``release`` is set (bounded), which is the
    window a close() must not be able to slip through.
    """

    def __init__(self, obj, name: str):
        self.entered = threading.Event()
        self.completed = threading.Event()
        self.release = threading.Event()
        self.lease_held: bool | None = None
        self._obj = obj
        self._name = name
        self._original = getattr(obj, name)

    def __enter__(self):
        def patched(*args, **kwargs):
            result = self._original(*args, **kwargs)
            self.lease_held = threading.get_ident() in self._obj._lease_depth
            self.entered.set()
            self.release.wait(timeout=_TEST_WALL_BUDGET_S)
            self.completed.set()
            return result

        setattr(self._obj, self._name, patched)
        return self

    def __exit__(self, *exc_info):
        self.release.set()
        try:
            delattr(self._obj, self._name)
        except AttributeError:
            pass
        return False


def _close_while_parked(worker: Worker, parked: _ParkedTransaction, monkeypatch) -> None:
    close_waiting = threading.Event()
    monkeypatch.setattr(
        worker,
        "_hierarchical_start_cv",
        ObservedCondition(worker._hierarchical_start_cv, wait_entered=close_waiting),
    )

    close_wait_observed: list[tuple[bool, bool]] = []

    def release_after_close_waits():
        try:
            observed = close_waiting.wait(5.0)
            close_wait_observed.append((observed, worker._active_ops > 0))
        finally:
            parked.release.set()

    releaser = threading.Thread(target=release_after_close_waits)
    releaser.start()
    try:
        worker.close()
    finally:
        parked.release.set()
        releaser.join(_TEST_WALL_BUDGET_S)
    assert not releaser.is_alive()
    assert close_wait_observed == [(True, True)], "close never waited for an admitted operation lease"
    assert parked.completed.is_set(), "close returned before the parked transaction completed"


def _run_in_thread(fn):
    box: dict[str, BaseException] = {}

    def target():
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 -- reported to the test thread
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, box


class TestRegisterAdmissionFence:
    """register() must publish inside the lease, not before it."""

    def test_publication_holds_the_lease(self, ready_worker):
        with _ParkedTransaction(ready_worker, "_install_registration_locked") as parked:
            parked.release.set()
            handle = ready_worker.register(_chip_callable())
        assert parked.lease_held is True
        ready_worker.unregister(handle)

    def test_close_drains_a_register_in_flight(self, ready_worker, monkeypatch):
        # Parks at the broadcast, not at publication: publication runs under
        # ``_registry_lock``, which close()'s registry detach also takes, so a
        # park there would delay close() even with no lease at all.
        with _ParkedTransaction(ready_worker, "_post_init_register") as parked:
            register_thread, register_box = _run_in_thread(lambda: ready_worker.register(_chip_callable()))
            assert parked.entered.wait(timeout=_TEST_WALL_BUDGET_S), "register never reached its broadcast"
            _close_while_parked(ready_worker, parked, monkeypatch)
            register_thread.join(timeout=_TEST_WALL_BUDGET_S)

        assert not register_thread.is_alive()
        assert "error" not in register_box, f"register() failed: {register_box.get('error')}"
        # Nothing survives a terminal close: the registration either completed
        # inside the drained lease and was detached with the rest of the
        # registry, or never landed.
        assert ready_worker._identity_registry == {}
        assert ready_worker._live_handles == {}

    def test_l2_ready_registration_cannot_fall_back_to_new_after_close(self, monkeypatch):
        worker = Worker(level=2)
        worker._lifecycle = worker_mod._Lifecycle.READY
        original_wait = worker._wait_out_init_locked

        def close_after_ready_check(api: str) -> None:
            original_wait(api)
            worker._lifecycle = worker_mod._Lifecycle.CLOSED

        monkeypatch.setattr(worker, "_wait_out_init_locked", close_after_ready_check)
        try:
            with pytest.raises(RuntimeError):
                worker.register(_chip_callable("l2_close_crossover"))
            assert worker._identity_registry == {}
            assert worker._live_handles == {}
        finally:
            worker.close()

    def test_l2_pre_start_register_unregister_stays_registry_only(self):
        worker = Worker(level=2)
        try:
            handle = worker.register(_chip_callable("l2_pre_start"))
            worker.unregister(handle)
            assert worker._identity_registry == {}
            assert worker._live_handles == {}
        finally:
            worker.close()


class TestUnregisterAdmissionFence:
    """Every READY unregister path holds one lease across mutation and cleanup."""

    def test_broadcast_holds_the_lease(self, ready_worker):
        handle = ready_worker.register(_chip_callable())
        with _ParkedTransaction(ready_worker, "_broadcast_unregister") as parked:
            parked.release.set()
            ready_worker.unregister(handle)
        assert parked.lease_held is True

    def test_close_cannot_slip_into_the_unregister_broadcast(self, ready_worker, monkeypatch):
        handle = ready_worker.register(_chip_callable())
        with _ParkedTransaction(ready_worker, "_broadcast_unregister") as parked:
            unregister_thread, unregister_box = _run_in_thread(lambda: ready_worker.unregister(handle))
            assert parked.entered.wait(timeout=_TEST_WALL_BUDGET_S), "unregister never reached its broadcast"
            _close_while_parked(ready_worker, parked, monkeypatch)
            unregister_thread.join(timeout=_TEST_WALL_BUDGET_S)

        assert not unregister_thread.is_alive()
        assert "error" not in unregister_box, f"unregister() failed: {unregister_box.get('error')}"
        assert ready_worker._identity_registry == {}
        assert ready_worker._live_handles == {}

    def test_ready_unregister_cannot_fall_back_to_registry_only_after_close(self, monkeypatch):
        worker = Worker(level=3, num_sub_workers=0)
        handle = worker.register(_chip_callable("unregister_close_crossover"))
        worker._lifecycle = worker_mod._Lifecycle.READY
        original_wait = worker._wait_out_init_locked

        def close_after_ready_check(api: str) -> None:
            original_wait(api)
            worker._lifecycle = worker_mod._Lifecycle.CLOSED

        monkeypatch.setattr(worker, "_wait_out_init_locked", close_after_ready_check)
        try:
            with pytest.raises(RuntimeError):
                worker.unregister(handle)
            assert handle._handle_id in worker._live_handles
            assert handle.digest in worker._identity_registry
        finally:
            worker.close()

    def test_remote_unregister_holds_the_lease(self):
        class RemoteWorker:
            def remote_unregister(self, worker_id, *_args):
                return type("RemoteResult", (), {"ok": True, "worker_id": worker_id})()

        worker = Worker(level=4, num_sub_workers=0)
        worker_id = configure_mpi_children(worker)[0]
        handle = worker.register(RemoteCallable("builtins:len"), workers=[worker_id])
        worker._lifecycle = worker_mod._Lifecycle.READY
        worker._worker = RemoteWorker()  # type: ignore[assignment]
        try:
            with _ParkedTransaction(worker, "_unregister_remote_handle") as parked:
                parked.release.set()
                worker.unregister(handle)
            assert parked.lease_held is True
        finally:
            worker._worker = None
            worker.close()

    def test_remote_pre_start_unregister_stays_registry_only(self):
        worker = Worker(level=4, num_sub_workers=0)
        worker_id = configure_mpi_children(worker)[0]
        try:
            handle = worker.register(RemoteCallable("builtins:len"), workers=[worker_id])
            worker.unregister(handle)
            assert worker._identity_registry == {}
            assert worker._live_handles == {}
        finally:
            worker.close()


# ---------------------------------------------------------------------------
# Shutdown ordered behind an in-flight MPI control.
# ---------------------------------------------------------------------------


def test_shutdown_survives_an_in_flight_control_command(monkeypatch):
    from simpler import mpi_direct_runtime as runtime  # noqa: PLC0415
    from simpler import remote_l3_protocol as wire  # noqa: PLC0415
    from simpler.mpi_sub_executor import MpiSubExecutor  # noqa: PLC0415

    requests = queue.Queue()
    replies = []
    progress = SimpleNamespace(
        parent_requests=requests, reply_to_parent=lambda tag, data, _: replies.append((tag, data))
    )
    spec = replace(runtime.MpiDirectTopology.local("a2a3sim", device_ids=(0,)).executors[0], worker_id=7)
    channel = runtime._ExecutorFrameChannel(
        None, None, spec, 11, 1, progress=cast(runtime._ControllerProgress, progress)
    )
    rank = MpiSubExecutor()
    entered, resume = threading.Event(), threading.Event()

    def control(name, payload):
        assert name == wire.ControlName.UNREGISTER_SUB_CALLABLE and payload == bytes(32)
        entered.set()
        assert resume.wait(_TEST_WALL_BUDGET_S)

    monkeypatch.setattr(rank, "_control", control)

    def enqueue(kind, seq, body, tag):
        data = wire.encode_frame(wire.FrameHeader(kind, 11, 7, seq), body)
        requests.put((SimpleNamespace(Get_tag=lambda: tag), data))

    thread, box = _run_in_thread(lambda: rank.serve(channel, {"session_id": 11, "worker_id": 7, "comm_profile": "sim"}))
    try:
        enqueue(
            wire.FrameType.CONTROL,
            1,
            struct.pack("<III", wire.ControlName.UNREGISTER_SUB_CALLABLE, 1, 32) + bytes(32),
            runtime.COMMAND_REQUEST_TAG,
        )
        assert entered.wait(_TEST_WALL_BUDGET_S)
        enqueue(wire.FrameType.SHUTDOWN, 2, b"", runtime.LIFECYCLE_TAG)
    finally:
        resume.set()
        thread.join(_TEST_WALL_BUDGET_S)
        channel.close()
    assert not thread.is_alive() and "error" not in box
    ordered = [wire.decode_frame(data) for tag, data in replies if tag != runtime.HEALTH_TAG]
    assert [(item.header.frame_type, item.header.sequence) for item in ordered] == [
        (wire.FrameType.HELLO, 0),
        (wire.FrameType.CONTROL_REPLY, 1),
        (wire.FrameType.SHUTDOWN, 2),
    ]
    assert ordered[1].payload == wire.encode_control_reply(1, wire.ControlName.UNREGISTER_SUB_CALLABLE, 1, 0, "", b"")
