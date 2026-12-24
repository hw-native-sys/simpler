# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Recursive worker-startup readiness protocol.

A hierarchical Worker's startup is a strong READY boundary: every child
process (sub, chip, and next-level) must either publish INIT_READY after its
own init succeeds, or publish INIT_FAILED with a bounded error. The parent
waits for each child with a deadline and a ``waitpid(WNOHANG)`` liveness
check, so a child that crashes, exits, or hangs during init surfaces as a
prompt ``RuntimeError`` instead of an unbounded parent spin (the #1003 / #980
hang). On failure the parent rolls the whole startup epoch back: children that
reached their serve loop are closed gracefully so they unlink their own nested
shms, the rest are SIGKILLed, and every child is reaped.

Most tests inject failures at the L4 -> L3 (next-level) edge, which needs no
NPU device: the child runs ``inner_worker.init()`` before entering its serve
loop. The chip (L2) edge shares the same parent-side barrier; its device-free
failure path is covered by ``TestChipStartupFailure`` with a faked
``ChipWorker`` on the ``a2a3sim`` platform (no silicon).

Every failure test is wrapped in a hard SIGALRM timeout so a protocol
regression that reintroduces an unbounded spin fails the suite promptly
instead of hanging CI.
"""

import contextlib
import math
import os
import struct
import threading
import time
from functools import partial
from multiprocessing import Event
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from typing import Protocol

import pytest
import simpler.worker as worker_mod
from simpler import WorkerSpec
from simpler.task_interface import CallConfig, TaskArgs
from simpler.worker import RemoteCallable, RunHandle, Worker

from ._harness import (
    CHIP_INIT_FAILURE,
    TEST_WALL_BUDGET_S,
    FakeWorkspaceAccounting,
    TickingClock,
    chip_callable,
    fake_chip_l3,
    hard_timeout,
    install_fake_chip,
    requires_sim_binaries,
)

_TEST_WALL_BUDGET_S = TEST_WALL_BUDGET_S
_DEADLINE_AFTER_WATCHDOG_S = 2 * _TEST_WALL_BUDGET_S
_hard_timeout = hard_timeout


class _EventLike(Protocol):
    def set(self) -> None: ...

    def wait(self, timeout: float = ...) -> bool: ...


class _ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        # Logical time controls deadlines; this zero-duration real sleep only
        # yields execution to other processes.
        time.sleep(0)


def _install_manual_worker_clock(monkeypatch) -> _ManualClock:
    clock = _ManualClock()
    monkeypatch.setattr(worker_mod, "_monotonic", clock.monotonic)
    monkeypatch.setattr(worker_mod, "_sleep", clock.sleep)
    return clock


class _ReleaseOnFirstReady(set):
    def __init__(self, release: _EventLike) -> None:
        super().__init__()
        self._release = release

    def add(self, pid: int) -> None:
        super().add(pid)
        self._release.set()


def _release_failure_after_first_ready(monkeypatch, release: _EventLike) -> _ReleaseOnFirstReady:
    ready_pids = _ReleaseOnFirstReady(release)
    await_children_ready = Worker._await_children_ready

    def observed(self, shms, pids, kind, deadline):
        if kind == "next_level":
            ready_pids.update(self._startup_ready_pids)
            self._startup_ready_pids = ready_pids
        return await_children_ready(self, shms, pids, kind, deadline)

    monkeypatch.setattr(Worker, "_await_children_ready", observed)
    return ready_pids


def _observe_init_waiters(monkeypatch, expected: int = 1) -> threading.Event:
    all_entered = threading.Event()
    lock = threading.Lock()
    entered = 0
    wait_out_init = Worker._wait_out_init_locked

    def observed(self, api):
        nonlocal entered
        with lock:
            entered += 1
            if entered == expected:
                all_entered.set()
        return wait_out_init(self, api)

    monkeypatch.setattr(Worker, "_wait_out_init_locked", observed)
    return all_entered


def _raiser(exc: BaseException):
    """A stand-in whose call always raises ``exc``."""

    def _fn(*_a, **_k):
        raise exc

    return _fn


def _run_catch(fn):
    """Run ``fn`` in a thread body, returning None on success or the exception."""
    try:
        fn()
        return None
    except BaseException as e:  # noqa: BLE001
        return e


def _make_shared_counter():
    shm = SharedMemory(create=True, size=4)
    buf = shm.buf
    assert buf is not None
    struct.pack_into("i", buf, 0, 0)
    return shm, buf


def _read_counter(buf) -> int:
    return struct.unpack_from("i", buf, 0)[0]


def _increment_counter(buf) -> None:
    v = struct.unpack_from("i", buf, 0)[0]
    struct.pack_into("i", buf, 0, v + 1)


# Injected inner-worker init failures. Defined at module scope so the forked
# next-level child inherits them (copy-on-write) and calls the replacement in
# place of the real Worker.init.


def _init_raises(*_a, **_k):
    raise RuntimeError("injected inner init failure")


def _init_after_release_raises(release: _EventLike, message: str, *_a, **_k):
    if not release.wait(_TEST_WALL_BUDGET_S):
        raise TimeoutError("test release was not signalled after a sibling became ready")
    raise RuntimeError(message)


def _init_hard_exits(*_a, **_k):
    os._exit(42)


def _init_hangs(*_a, **_k):
    time.sleep(3600)


def _l3_child(sub_fn=None, num_sub_workers=1):
    l3 = Worker(level=3, num_sub_workers=num_sub_workers)
    l3.register(sub_fn if sub_fn is not None else (lambda args: None))
    return l3


def _trivial_orch(orch, args, config):
    return None


class TestNextLevelStartupFailure:
    @pytest.mark.parametrize("already_reaped", [False, True])
    @pytest.mark.parametrize("publish_failure", [False, True])
    def test_init_failure_published_between_state_read_and_reap(self, monkeypatch, already_reaped, publish_failure):
        """A failed child's final mailbox state is authoritative after exit."""
        pid = 12345
        parent = Worker(level=4, num_sub_workers=0)
        buf = memoryview(bytearray(worker_mod.MAILBOX_FRAME_SIZE))
        state_addr = worker_mod._buffer_field_addr(buf, worker_mod._OFF_STATE)

        def exit_after_state_read(child_pid, options):
            assert child_pid == pid
            assert options == os.WNOHANG
            assert worker_mod._mailbox_load_i32(state_addr) == worker_mod._IDLE
            if publish_failure:
                worker_mod._write_error(buf, 1, "injected sibling init failure")
                worker_mod._mailbox_store_i32(state_addr, worker_mod._INIT_FAILED)
            if already_reaped:
                raise ChildProcessError
            return pid, 256

        monkeypatch.setattr(worker_mod.os, "waitpid", exit_after_state_read)
        expected = "injected sibling init failure" if publish_failure else "exited during init before signalling ready"
        try:
            with pytest.raises(RuntimeError, match=expected):
                Worker._await_children_ready(parent, [SimpleNamespace(buf=buf)], [pid], "next_level", float("inf"))
            assert parent._startup_reaped_pids == {pid}
        finally:
            buf.release()

    def test_sigterm_during_setup_unwinds_before_child_exit(self, monkeypatch):
        """Cooperative cancellation lets setup release its resources before exit."""
        import simpler.worker as worker_mod  # noqa: PLC0415

        class ExitCalled(BaseException):
            def __init__(self, code):
                self.code = code

        handlers = {worker_mod.signal.SIGTERM: worker_mod.signal.SIG_DFL}

        def install_handler(signum, handler):
            previous = handlers.get(signum, worker_mod.signal.SIG_DFL)
            handlers[signum] = handler
            return previous

        setup_events = []

        def cancel_during_setup():
            try:
                handlers[worker_mod.signal.SIGTERM](worker_mod.signal.SIGTERM, None)
            finally:
                setup_events.append("unwound")

        def record_exit(code):
            raise ExitCalled(code)

        monkeypatch.setattr(worker_mod.signal, "signal", install_handler)
        monkeypatch.setattr(worker_mod.os, "_exit", record_exit)

        buf = memoryview(bytearray(worker_mod.MAILBOX_FRAME_SIZE))
        try:
            with pytest.raises(ExitCalled) as exit_info:
                worker_mod._forked_child_main(
                    buf,
                    "next_level worker 1",
                    cancel_during_setup,
                    lambda _ctx: setup_events.append("served"),
                )
            assert exit_info.value.code == 1
            assert setup_events == ["unwound"]
            assert handlers[worker_mod.signal.SIGTERM] == worker_mod.signal.SIG_IGN
        finally:
            buf.release()

    def test_sigterm_during_init_failed_publication_cannot_escape_child_main(self, monkeypatch):
        """The fork boundary remains terminal when cancellation interrupts failure publication."""
        import simpler.worker as worker_mod  # noqa: PLC0415

        class ExitCalled(BaseException):
            def __init__(self, code):
                self.code = code

        handlers = {worker_mod.signal.SIGTERM: worker_mod.signal.SIG_DFL}

        def install_handler(signum, handler):
            previous = handlers.get(signum, worker_mod.signal.SIG_DFL)
            handlers[signum] = handler
            return previous

        def interrupt_failed_publication(_addr, value):
            if value == worker_mod._INIT_FAILED:
                handlers[worker_mod.signal.SIGTERM](worker_mod.signal.SIGTERM, None)

        def record_exit(code):
            raise ExitCalled(code)

        monkeypatch.setattr(worker_mod.signal, "signal", install_handler)
        monkeypatch.setattr(worker_mod, "_mailbox_store_i32", interrupt_failed_publication)
        monkeypatch.setattr(worker_mod.os, "_exit", record_exit)

        buf = memoryview(bytearray(worker_mod.MAILBOX_FRAME_SIZE))
        try:
            with pytest.raises(ExitCalled) as exit_info:
                worker_mod._forked_child_main(
                    buf,
                    "next_level worker 1",
                    _init_raises,
                    lambda _ctx: None,
                )
            assert exit_info.value.code == 1
            assert "injected inner init failure" in worker_mod._read_error_msg(buf)
            assert handlers[worker_mod.signal.SIGTERM] == worker_mod.signal.SIG_IGN
        finally:
            buf.release()

    def test_inner_init_failure_raises_bounded_error(self):
        """A next-level child whose init raises surfaces its error at startup."""
        l3 = _l3_child()
        l3.init = _init_raises  # noqa: SLF001 -- test injection inherited across fork

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w4.register(_trivial_orch)
        w4.add_worker(l3)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="injected inner init failure"):
                    w4.init()
            assert w4._next_level_pids == []
            assert w4._next_level_shms == []
        finally:
            w4.close()

    def test_inner_exit_before_ready_raises(self):
        """A child that exits during init (before READY) is detected via waitpid."""
        l3 = _l3_child()
        l3.init = _init_hard_exits  # noqa: SLF001

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w4.register(_trivial_orch)
        w4.add_worker(l3)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="exited during init"):
                    w4.init()
        finally:
            w4.close()

    @_hard_timeout(_TEST_WALL_BUDGET_S)
    def test_startup_deadline_fires_on_hung_child(self):
        """A child that hangs in init trips the startup deadline, not an infinite spin."""
        l3 = _l3_child()
        l3.init = _init_hangs  # noqa: SLF001

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=1.5)
        w4.register(_trivial_orch)
        w4.add_worker(l3)
        try:
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="deadline"):
                w4.init()
            assert time.monotonic() - started >= 1.5
            assert w4._next_level_pids == []
        finally:
            w4.close()

    def test_failed_startup_reaps_children_no_leak(self, monkeypatch):
        """After a startup failure the forked children are killed and reaped."""
        # Real forked children need real elapsed time to exit and become reapable.
        # Startup failure tests use the real clock for both the startup deadline
        # and the bounded process cleanup.
        l3 = _l3_child()
        l3.init = _init_hangs  # noqa: SLF001

        captured: dict[str, list[int]] = {}
        orig_abort = Worker._abort_hierarchical

        def spy_abort(self, deadline=None):
            captured["pids"] = list(self._chip_pids) + list(self._sub_pids) + list(self._next_level_pids)
            return orig_abort(self, deadline=deadline)

        monkeypatch.setattr(Worker, "_abort_hierarchical", spy_abort)

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=1.0)
        w4.register(_trivial_orch)
        w4.add_worker(l3)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError):
                    w4.init()

            assert "pids" in captured and captured["pids"], "rollback did not run"
            for pid in captured["pids"]:
                with pytest.raises(ChildProcessError):
                    os.waitpid(pid, os.WNOHANG)

            # Rollback clears the process/mailbox bookkeeping so a later close()
            # is a clean no-op.
            assert w4._next_level_pids == []
            assert w4._next_level_shms == []
            assert w4._worker is None
        finally:
            w4.close()

    def test_ready_sibling_closed_gracefully_on_sibling_failure(self, monkeypatch):
        """A child that reached READY is closed gracefully (not SIGKILLed) when a sibling fails.

        The healthy L3 owns a nested sub-worker mailbox shm only it can unlink;
        graceful SHUTDOWN lets it clean up. The failing L3 is delayed so the
        healthy one is reliably READY first.
        """
        allow_failure = Event()
        good = _l3_child(num_sub_workers=1)
        bad = _l3_child(num_sub_workers=1)
        bad.init = partial(  # noqa: SLF001
            _init_after_release_raises,
            allow_failure,
            "injected sibling init failure",
        )

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        ready_pids = _release_failure_after_first_ready(monkeypatch, allow_failure)
        w4.register(_trivial_orch)
        w4.add_worker(good)
        w4.add_worker(bad)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="sibling init failure"):
                    w4.init()

            report = w4._last_rollback
            assert report is not None
            # The healthy sibling reached its serve loop and was closed
            # gracefully (SHUTDOWN + reaped), not SIGKILLed.
            assert len(report["graceful"]) >= 1
            assert set(report["graceful"]).isdisjoint(report["killed"])
            assert set(report["graceful"]) == ready_pids
            assert w4._next_level_pids == []
        finally:
            allow_failure.set()
            w4.close()

    def test_second_child_failure_reaps_first(self, monkeypatch):
        """When one of several next-level children fails, all are torn down."""
        allow_failure = Event()
        good = _l3_child()
        bad = _l3_child()
        bad.init = partial(  # noqa: SLF001
            _init_after_release_raises,
            allow_failure,
            "injected inner init failure",
        )

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        ready_pids = _release_failure_after_first_ready(monkeypatch, allow_failure)
        w4.register(_trivial_orch)
        w4.add_worker(good)
        w4.add_worker(bad)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="injected inner init failure"):
                    w4.init()
            report = w4._last_rollback
            assert report is not None
            assert set(report["graceful"]) == ready_pids
            assert set(report["graceful"]).isdisjoint(report["killed"])
            assert w4._next_level_pids == []
            assert w4._next_level_shms == []
        finally:
            allow_failure.set()
            w4.close()


class TestSubStartupFailure:
    def test_sub_child_exit_before_ready_raises(self, monkeypatch):
        """A sub child that dies before entering its loop aborts startup.

        Injects a failure into the child's identity-table build (the sub's only
        fallible pre-loop step) so the sub exits before publishing READY; the
        parent's sub readiness barrier must catch it rather than silently
        succeeding and hanging a later submit_sub.
        """
        import simpler.worker as worker_mod  # noqa: PLC0415

        def _boom(*_a, **_k):
            os._exit(7)

        monkeypatch.setattr(worker_mod, "_make_local_identity_tables", _boom)

        w3 = Worker(level=3, num_sub_workers=1, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w3.register(lambda args: None)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="sub worker .* exited during init"):
                    w3.init()
        finally:
            w3.close()


class TestStartupConfigValidation:
    def test_nonpositive_timeout_rejected(self):
        with pytest.raises(ValueError, match="startup_timeout_s"):
            Worker(level=4, num_sub_workers=0, startup_timeout_s=0)

    def test_nonfinite_timeout_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            Worker(level=4, num_sub_workers=0, startup_timeout_s=float("inf"))
        with pytest.raises(ValueError, match="finite"):
            Worker(level=4, num_sub_workers=0, startup_timeout_s=float("nan"))


class TestReadyBarrierHappyPath:
    """The barrier passes a healthy tree through and dispatch still works.

    These verify the next-level readiness barrier does not break a healthy
    startup and that tasks dispatch afterwards. init() is eager and recursive, so
    a next-level child's INIT_READY means its whole subtree (its own sub / chip
    children) came up during the parent's init(), not on first run.
    """

    @_hard_timeout(_TEST_WALL_BUDGET_S)
    def test_l4_l3_tree_comes_up_and_runs(self):
        counter_shm, counter_buf = _make_shared_counter()
        w4 = None
        try:
            l3 = Worker(level=3, num_sub_workers=1)
            l3_sub = l3.register(lambda args: _increment_counter(counter_buf))

            def l3_orch(orch, args, config):
                orch.submit_sub(l3_sub)

            w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
            l3_handle = w4.register(l3_orch)
            l3_worker_id = w4.add_worker(l3)
            w4.init()

            def l4_orch(orch, args, config):
                orch.submit_next_level(l3_handle, TaskArgs(), CallConfig(), worker=l3_worker_id)

            w4.run(w4.register(l4_orch, kind="orch"))
            assert _read_counter(counter_buf) == 1
        finally:
            if w4 is not None:
                w4.close()
            counter_shm.close()
            counter_shm.unlink()

    @_hard_timeout(_TEST_WALL_BUDGET_S)
    def test_multiple_l3_children_all_ready(self):
        """Two next-level children both pass the barrier and dispatch.

        Each child increments its OWN counter (the counter is a non-atomic RMW
        that would race if the two children shared one).
        """
        a_shm, a_buf = _make_shared_counter()
        b_shm, b_buf = _make_shared_counter()
        w4 = None
        try:
            l3a = Worker(level=3, num_sub_workers=1)
            a_sub = l3a.register(lambda args: _increment_counter(a_buf))

            def l3a_orch(orch, args, config):
                orch.submit_sub(a_sub)

            l3b = Worker(level=3, num_sub_workers=1)
            b_sub = l3b.register(lambda args: _increment_counter(b_buf))

            def l3b_orch(orch, args, config):
                orch.submit_sub(b_sub)

            w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
            ha = w4.register(l3a_orch)
            hb = w4.register(l3b_orch)
            l3a_worker_id = w4.add_worker(l3a)
            l3b_worker_id = w4.add_worker(l3b)
            w4.init()

            def l4_orch(orch, args, config):
                orch.submit_next_level(ha, TaskArgs(), CallConfig(), worker=l3a_worker_id)
                orch.submit_next_level(hb, TaskArgs(), CallConfig(), worker=l3b_worker_id)

            w4.run(w4.register(l4_orch, kind="orch"))
            assert _read_counter(a_buf) == 1
            assert _read_counter(b_buf) == 1
        finally:
            if w4 is not None:
                w4.close()
            a_shm.close()
            a_shm.unlink()
            b_shm.close()
            b_shm.unlink()


class TestEagerInitContract:
    """init() is the single, eager startup point for level >= 3.

    Children come up during init(); run() / the other former lazy triggers no
    longer start the hierarchy, and init() without any run() closes cleanly.
    """

    def test_l3_sub_children_ready_after_init_no_run(self):
        hw = Worker(level=3, num_sub_workers=2)
        hw.register(lambda args: None)
        hw.init()
        try:
            assert hw._hierarchical_started is True
            assert len(hw._sub_pids) == 2
            # Every sub child is forked and alive (READY) before any run().
            for pid in hw._sub_pids:
                assert os.waitpid(pid, os.WNOHANG) == (0, 0)
        finally:
            hw.close()

    def test_init_then_close_without_run(self):
        hw = Worker(level=3, num_sub_workers=1)
        hw.register(lambda args: None)
        hw.init()
        hw.close()
        assert hw._sub_pids == []
        assert hw._worker is None

    @_hard_timeout(_TEST_WALL_BUDGET_S)
    def test_repeated_start_preserves_ready_children_and_dispatch(self):
        counter_shm, counter_buf = _make_shared_counter()
        hw = Worker(level=3, num_sub_workers=1)
        sub = hw.register(lambda args: _increment_counter(counter_buf))
        try:
            hw.init()
            child_pids = tuple(hw._sub_pids)

            def orch(o, a, c):
                o.submit_sub(sub)

            root_entry = hw.register(orch, kind="orch")
            for expected_count in (1, 2):
                hw._start_hierarchical()
                assert tuple(hw._sub_pids) == child_pids
                assert hw._hierarchical_started is True
                hw.run(root_entry)
                assert _read_counter(counter_buf) == expected_count
        finally:
            hw.close()
            counter_shm.close()
            counter_shm.unlink()

    @_hard_timeout(_TEST_WALL_BUDGET_S)
    def test_l4_l3_sub_subtree_ready_after_init_no_run(self):
        l3 = _l3_child(num_sub_workers=1)
        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w4.register(_trivial_orch)
        w4.add_worker(l3)
        w4.init()
        try:
            # The L4's direct L3 child is READY, which — because init() is
            # recursive — means the L3 already forked and readied its own sub
            # grandchild before publishing INIT_READY.
            assert w4._hierarchical_started is True
            assert len(w4._next_level_pids) == 1
            assert os.waitpid(w4._next_level_pids[0], os.WNOHANG) == (0, 0)
        finally:
            w4.close()

    def test_run_does_not_start_hierarchy(self, monkeypatch):
        counter_shm, counter_buf = _make_shared_counter()
        hw = Worker(level=3, num_sub_workers=1)
        sub = hw.register(lambda args: _increment_counter(counter_buf))
        hw.init()

        orig = Worker._start_hierarchical
        calls = {"n": 0}

        def spy(self):
            calls["n"] += 1
            return orig(self)

        monkeypatch.setattr(Worker, "_start_hierarchical", spy)
        try:

            def orch(o, a, c):
                o.submit_sub(sub)

            hw.run(hw.register(orch, kind="orch"))
            assert calls["n"] == 0
            assert _read_counter(counter_buf) == 1
        finally:
            hw.close()
            counter_shm.close()
            counter_shm.unlink()


class TestSubtreeCancellation:
    """§4.6 cancellation domain: a mid-init subtree is deterministically reaped.

    A next-level child is a process-group leader whose forked descendants
    inherit the group, so the startup root's rollback reaps the whole subtree
    (the child plus its grandchildren) with killpg rather than leaking orphans
    to the multiprocessing resource_tracker.
    """

    def test_stuck_midinit_subtree_killpg_reaps_grandchild(self, monkeypatch):
        # Shrink the cooperative-cleanup grace so the stuck survivor hits the
        # killpg backstop quickly.
        monkeypatch.setattr(worker_mod, "_ROLLBACK_GRACEFUL_TIMEOUT_S", 1.0)

        grandchild_forked = Event()
        startup_timeout_s = 1.0

        def startup_clock():
            # The startup deadline expires only after the intended subtree
            # exists. Cleanup then uses the real monotonic clock.
            return startup_timeout_s + time.monotonic() if grandchild_forked.is_set() else 0.0

        monkeypatch.setattr(worker_mod, "_monotonic", startup_clock)

        gshm = SharedMemory(create=True, size=8)
        gbuf = gshm.buf
        assert gbuf is not None
        struct.pack_into("q", gbuf, 0, 0)

        def _fork_grandchild_then_ignore_cancel(*_a, _gbuf=gbuf, **_k):
            pid = os.fork()
            if pid == 0:
                # Grandchild: inherits the L3 child's process group (no setpgid).
                while True:
                    try:
                        time.sleep(3600)
                    except BaseException:  # noqa: BLE001, PERF203
                        pass
            # Swallow the cooperative cancel so this subtree becomes a stuck
            # survivor only killpg can reap.
            while True:
                try:
                    struct.pack_into("q", _gbuf, 0, pid)
                    grandchild_forked.set()
                    time.sleep(3600)
                except BaseException:  # noqa: BLE001, PERF203
                    pass

        l3 = _l3_child()
        l3.init = _fork_grandchild_then_ignore_cancel  # noqa: SLF001

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=startup_timeout_s)
        w4.register(_trivial_orch)
        w4.add_worker(l3)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="deadline"):
                    w4.init()

            assert grandchild_forked.is_set(), "startup deadline fired before the subtree existed"
            gpid = struct.unpack_from("q", gbuf, 0)[0]
            assert gpid > 0, "grandchild was never forked"
            # killpg reaped the whole process group: the grandchild is gone.
            deadline = time.monotonic() + 5.0
            alive = True
            while time.monotonic() < deadline:
                try:
                    os.kill(gpid, 0)
                except ProcessLookupError:
                    alive = False
                    break
                time.sleep(0.05)
            assert not alive, "grandchild survived — killpg backstop did not reap the subtree"
        finally:
            w4.close()
            gshm.close()
            gshm.unlink()


class TestApiLinearizationDuringInit:
    """§4.4/§5.2: init() is one atomic epoch; concurrent API calls linearize.

    Each test pauses init() inside _start_hierarchical (state == "starting") and
    drives a second API call to observe the INITIALIZING behavior.
    """

    @staticmethod
    def _pause_start(entered, release):
        orig = Worker._start_hierarchical

        def slow(self):
            entered.set()
            if not release.wait(timeout=10.0):
                raise TimeoutError("start not released")
            return orig(self)

        return slow

    def test_register_blocks_during_initializing_then_completes(self, monkeypatch):
        entered = threading.Event()
        release = threading.Event()
        register_waiting = _observe_init_waiters(monkeypatch)
        monkeypatch.setattr(Worker, "_start_hierarchical", self._pause_start(entered, release))

        w = Worker(level=3, num_sub_workers=1, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w.register(lambda args: None)
        init_err: list = []
        proceed = threading.Event()

        def owner_body():
            init_err.append(_run_catch(w.init))
            # A READY worker must be closed on its init-owner thread.
            proceed.wait(10.0)
            _run_catch(w.close)

        it = threading.Thread(target=owner_body)
        it.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)
                reg_out: list[object] = []

                def do_reg():
                    reg_out.append(w.register(lambda args: None))

                rt = threading.Thread(target=do_reg)
                rt.start()
                assert register_waiting.wait(3.0)
                assert reg_out == [], "register must block while INITIALIZING"
                release.set()
                rt.join(10.0)  # register completes post-READY (implies init done)
                assert init_err == [None]
                assert len(reg_out) == 1
        finally:
            release.set()
            proceed.set()  # owner thread closes the READY worker
            it.join(5.0)

    def test_init_failure_wakes_register_waiter_with_startup_error(self, monkeypatch):
        entered = threading.Event()
        release = threading.Event()
        register_waiting = _observe_init_waiters(monkeypatch)

        def boom(_self):
            entered.set()
            release.wait(timeout=10.0)
            raise RuntimeError("injected start failure")

        monkeypatch.setattr(Worker, "_start_hierarchical", boom)

        w = Worker(level=3, num_sub_workers=1, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w.register(lambda args: None)
        init_err: list = []
        it = threading.Thread(target=lambda: init_err.append(_run_catch(w.init)))
        it.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)
                reg_err: list = []

                def do_reg():
                    reg_err.append(_run_catch(lambda: w.register(lambda args: None)))

                rt = threading.Thread(target=do_reg)
                rt.start()
                assert register_waiting.wait(3.0)
                release.set()
                it.join(10.0)
                rt.join(10.0)
                assert any("injected start failure" in str(e) for e in init_err)
                assert any(e is not None and "startup failed" in str(e) for e in reg_err)
        finally:
            release.set()
            it.join(5.0)
            w.close()

    def test_add_worker_rejected_during_initializing(self, monkeypatch):
        entered = threading.Event()
        release = threading.Event()
        monkeypatch.setattr(Worker, "_start_hierarchical", self._pause_start(entered, release))

        w4 = Worker(level=4, num_sub_workers=0, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w4.register(_trivial_orch)
        w4.add_worker(_l3_child())
        proceed = threading.Event()

        def owner_body():
            _run_catch(w4.init)
            proceed.wait(10.0)
            _run_catch(w4.close)  # owner thread closes the READY tree

        it = threading.Thread(target=owner_body)
        it.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)
                with pytest.raises(RuntimeError, match="before init"):
                    w4.add_worker(_l3_child())
                release.set()
        finally:
            release.set()
            proceed.set()
            it.join(10.0)

    def test_close_during_initializing_cancels_init(self, monkeypatch):
        # close() on a non-owner thread during INITIALIZING cooperatively
        # cancels the in-progress init and reaches CLOSED. Run close() in
        # a thread so release.set() can fire while close() awaits init unwind.
        import simpler.worker as worker_mod  # noqa: PLC0415

        entered = threading.Event()
        release = threading.Event()
        cancel_latched = threading.Event()
        monkeypatch.setattr(Worker, "_start_hierarchical", self._pause_start(entered, release))

        w = Worker(level=3, num_sub_workers=1, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        w.register(lambda args: None)
        real_monotonic = worker_mod._monotonic

        def observe_cancel():
            if w._cancel_token:
                cancel_latched.set()
            return real_monotonic()

        monkeypatch.setattr(worker_mod, "_monotonic", observe_cancel)

        def owner_body():
            _run_catch(w.init)

        it = threading.Thread(target=owner_body)
        it.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)

                close_result: list = []
                ct = threading.Thread(target=lambda: close_result.append(_run_catch(w.close)))
                ct.start()
                assert cancel_latched.wait(3.0)
                release.set()
                ct.join(10.0)
                it.join(10.0)
                assert close_result == [None]
                assert w._lifecycle is worker_mod._Lifecycle.CLOSED
        finally:
            release.set()
            it.join(10.0)


# Module-level (picklable-by-reference) probe for the callable-__del__-reenters-
# close regression: the callable must not hold a Worker ref (register pickles it),
# so it reaches the worker via this module global at __del__ time only.
_REENTRY_STATE: dict = {"worker": None, "count": 0}


class _ReentryProbe:
    """A registered callable whose __del__ reenters Worker.close()."""

    def __call__(self, args):  # pragma: no cover - never dispatched in this test
        return None

    def __del__(self):
        worker = _REENTRY_STATE["worker"]
        if worker is not None:
            try:
                worker.close()
                _REENTRY_STATE["count"] += 1
            except BaseException:  # noqa: BLE001
                pass


class TestLevel2Lifecycle:
    """An L2 worker's init()/close() must not deadlock on the level>=3-only
    epoch state machine.

    Regression: init() left the L2 worker's lifecycle state at "starting" (only
    level>=3 committed "started"), so close()'s wait-out-"starting" hung forever
    — which timed out the first L2 test of every sim / onboard suite.
    """

    def _make_l2(self, monkeypatch):
        import simpler_setup.runtime_builder as rb_mod  # noqa: PLC0415

        class _FakeBuilder:
            def __init__(self, *_a, **_k):
                pass

            def get_binaries(self, *_a, **_k):
                return SimpleNamespace(host_path="unused", aicpu_path="unused", aicore_path="unused")

        # Mock the device/runtime layer so this stays device-free (no sim
        # binaries required) — the regression is purely the lifecycle state.
        install_fake_chip(monkeypatch)
        monkeypatch.setattr(rb_mod, "RuntimeBuilder", _FakeBuilder)
        return Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")

    def test_l2_stops_preloading_when_first_upload_exhausts_deadline(self, monkeypatch):
        clock = _install_manual_worker_clock(monkeypatch)
        with self._make_l2(monkeypatch) as worker:
            chip = worker_mod._ChipWorker()
            uploads = []

            def upload(cid, _target):
                uploads.append(cid)
                clock.now = worker._startup_deadline

            monkeypatch.setattr(chip, "register_callable", upload)
            monkeypatch.setattr(worker_mod, "_ChipWorker", lambda: chip)
            worker.register(chip_callable("first"))
            worker.register(chip_callable("second"))
            with pytest.raises(TimeoutError, match="register callable.*deadline"):
                worker.init()
            assert len(uploads) == 1
            assert chip.finalized

    def test_l2_init_then_close_does_not_hang(self, monkeypatch):
        w = self._make_l2(monkeypatch)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            assert w._initialized is True
            w.close()
            assert w._initialized is False
            # A second close is a clean no-op (does not re-block on the epoch cv).
            w.close()

    def test_l2_submit_returns_live_handle(self, monkeypatch):
        from simpler.task_interface import ChipCallable  # noqa: PLC0415

        w = self._make_l2(monkeypatch)
        callable = ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[])
        callable_handle = w.register(callable)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            run_handle = w.submit(callable_handle)
            assert isinstance(run_handle, RunHandle)
            # The handle is backed by a live lane run rather than born terminal:
            # a fake chip reaches its fence immediately, so `done` says nothing
            # here, but the run must be registered and waiting must reach it.
            run_id = run_handle._run_id
            assert run_id is not None
            assert w._chip_run_for(run_id) is not None
            assert run_handle.wait() is None
            # Waiting retires the lane entry; the handle stays terminal and
            # waiting again is idempotent rather than a second submit.
            assert w._chip_run_for(run_id) is None
            assert run_handle.done
            assert run_handle.wait() is None
            w.close()

    @pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
    def test_l2_wait_rejects_unrepresentable_timeout_before_the_binding(self, monkeypatch, timeout):
        """A timeout the steady clock cannot express never reaches ``duration_cast``.

        ``_ChipRun.wait`` converts a ``double`` to the clock's integral
        representation, and converting NaN or an infinity that way is
        undefined. The public surface never gets there: ``RunHandle._deadline``
        rejects both as non-finite first, so this pins the outer gate that makes
        the binding's own check defence in depth rather than the only guard.
        """
        from simpler.task_interface import ChipCallable  # noqa: PLC0415

        w = self._make_l2(monkeypatch)
        callable_handle = w.register(ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[]))
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            handle = w.submit(callable_handle)
            with pytest.raises(ValueError, match="non-negative finite"):
                handle.wait(timeout)
            handle.wait()
            w.close()

    def test_l2_run_equals_submit_then_wait(self, monkeypatch):
        """``run`` is the blocking composition of ``submit`` and ``wait``."""
        from simpler.task_interface import ChipCallable  # noqa: PLC0415

        w = self._make_l2(monkeypatch)
        callable = ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[])
        callable_handle = w.register(callable)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            assert w._chip_worker is not None
            impl = w._chip_worker
            w.run(callable_handle)
            w.submit(callable_handle).wait()
            # Both forms admit through the same lane entry point, so the direct
            # path has one authority rather than a blocking bypass beside it.
            assert len(impl.submitted) == 2
            assert all(run.wait_count >= 1 for _cid, run in impl.submitted)
            w.close()

    def test_l2_unwaited_handle_is_drained_by_close(self, monkeypatch):
        """A handle the caller drops still owns device work until close drains it."""
        from simpler.task_interface import ChipCallable  # noqa: PLC0415

        w = self._make_l2(monkeypatch)
        callable = ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[])
        callable_handle = w.register(callable)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            assert w._chip_worker is not None
            impl = w._chip_worker
            w.submit(callable_handle)  # deliberately never waited
            assert not impl.lane_closed
            w.close()
            # close() drives the lane's own drain, where a failure is reported
            # through the cleanup journal instead of being swallowed by the
            # lane destructor — and it does so while the device is still up,
            # since draining after finalize would wait on a device that is gone.
            assert impl.lane_closed
            assert impl.lane_closed_before_finalize is True

    def test_l2_close_reports_lane_failure_only_when_undelivered(self, monkeypatch):
        """Close re-raises the lane's poison only if no wait already delivered it.

        The lane rethrows its poison on every close. A run whose handle was
        waited on has already raised that error at the wait, so repeating it at
        close would turn a failure the caller handled into an unhandled one —
        which is what the onboard fault-injection scene tests do: they assert
        ``run()`` raises and then close in a ``finally``.
        """
        from simpler.task_interface import ChipCallable  # noqa: PLC0415

        callable = ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[])
        boom = RuntimeError("chip run lane is poisoned")

        # Waited: the error reached the caller at wait(), so close is silent.
        w = self._make_l2(monkeypatch)
        handle = w.register(callable)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            assert w._chip_worker is not None
            impl = w._chip_worker
            # The run itself fails, so waiting on the handle raises boom — the
            # lane's poison and the caller's error are the same failure, which
            # is what makes the close below a repeat rather than news.
            impl.run_error = boom
            monkeypatch.setattr(impl, "_close_chip_run_lane", _raiser(boom))
            with pytest.raises(RuntimeError, match="poisoned"):
                w.submit(handle).wait()
            assert not w._chip_runs
            w.close()

        # Never waited: nobody has been told, so close is the first report.
        w2 = self._make_l2(monkeypatch)
        handle2 = w2.register(callable)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w2.init()
            assert w2._chip_worker is not None
            impl2 = w2._chip_worker
            monkeypatch.setattr(impl2, "_close_chip_run_lane", _raiser(boom))
            w2.submit(handle2)
            assert w2._chip_runs
            with pytest.raises(RuntimeError, match="poisoned"):
                w2.close()

    def test_l2_close_without_init_is_noop(self, monkeypatch):
        w = self._make_l2(monkeypatch)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.close()

    def test_close_terminal_residual_raises_and_replays(self, monkeypatch):
        # If teardown runs but leaves a resource un-reclaimed, close() must NOT
        # return success: it synthesizes a terminal error naming the leak, and a
        # later close() replays the same result (teardown is never re-driven).
        import simpler.worker as worker_mod  # noqa: PLC0415

        w = self._make_l2(monkeypatch)  # owner = main
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            # A teardown that reclaims nothing (the chip stays live).
            monkeypatch.setattr(Worker, "_teardown_ready_tree", lambda self: None)
            err = _run_catch(w.close)
            assert isinstance(err, RuntimeError)
            assert "un-reclaimed" in str(err)
            assert w._lifecycle is worker_mod._Lifecycle.CLOSED
            assert w._chip_worker is not None  # leaked — terminal, not retried
            # Terminal: a later close() replays the same error, never re-drives.
            err2 = _run_catch(w.close)
            assert isinstance(err2, RuntimeError)
            assert "un-reclaimed" in str(err2)
            assert w._chip_worker is not None

    def test_close_of_registered_new_worker_releases_registry(self):
        # A NEW worker (never init'd) with pre-registered callables has no native
        # tree, but close() must still release its callable/identity/handle
        # registries — not keep the callable refs forever.
        import simpler.worker as worker_mod  # noqa: PLC0415

        w = Worker(level=3, num_sub_workers=1)
        w.register(lambda args: None)
        assert w._identity_registry and w._callable_registry and w._live_handles
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.close()
        assert w._lifecycle is worker_mod._Lifecycle.CLOSED
        assert w._callable_registry == {}
        assert w._identity_registry == {}
        assert w._live_handles == {}

    @pytest.mark.parametrize("declared", [False, True])
    def test_close_tolerates_callable_del_reentry(self, declared):
        # A registered callable whose __del__ reenters close() must not deadlock:
        # the registry refs are released AFTER the attempt is completed and
        # OUTSIDE _registry_lock, so the reentrant close() resolves against the
        # done attempt instead of waiting on itself.
        import simpler.worker as worker_mod  # noqa: PLC0415

        if declared:
            w = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox")
        else:
            w = Worker(level=3, num_sub_workers=1)
        _REENTRY_STATE["worker"] = w
        _REENTRY_STATE["count"] = 0
        try:
            if declared:
                # Only the scoped registration retains the second, equivalent object.
                first = w.register(_ReentryProbe(), kind="sub")
                second = w.register(_ReentryProbe(), kind="sub")
                assert first.digest == second.digest
            else:
                w.register(_ReentryProbe())
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                w.close()  # dropping the registry ref runs __del__ -> reentrant close()
            assert w._lifecycle is worker_mod._Lifecycle.CLOSED
            assert _REENTRY_STATE["count"] == (2 if declared else 1)
        finally:
            _REENTRY_STATE["worker"] = None

    def test_close_detach_interrupt_folds_into_single_result(self, monkeypatch):
        # A BaseException during the registry detach must fold into the ONE
        # attempt result, never leaving one close() seeing success and another
        # the error. Teardown succeeds here (result would be None); the injected
        # detach interrupt makes the whole close terminally fail CONSISTENTLY,
        # the attempt is still completed (no strand), and a later close() replays
        # that same error — never a spurious success.
        import simpler.worker as worker_mod  # noqa: PLC0415
        from simpler.task_interface import ChipCallable  # noqa: PLC0415

        def _catch(fn):
            try:
                fn()
                return None
            except BaseException as e:  # noqa: BLE001
                return e

        w = self._make_l2(monkeypatch)  # owner = main
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            w.register(ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[]))
            assert w._identity_registry  # registry populated
            # Teardown "succeeds" (chip gone, no residual) WITHOUT touching the
            # registry lock, so the injected interrupt fires only at the detach.
            monkeypatch.setattr(Worker, "_teardown_ready_tree", lambda self: setattr(self, "_chip_worker", None))

            class _KIOnEnter:
                def __enter__(self):
                    raise KeyboardInterrupt

                def __exit__(self, *_a):
                    return False

            w._registry_lock = _KIOnEnter()  # the detach acquire raises

            r1 = _catch(w.close)
            assert isinstance(r1, KeyboardInterrupt)  # the detach interrupt surfaced
            assert w._close_completion is not None and w._close_completion.done  # not stranded
            assert isinstance(w._close_completion.error, KeyboardInterrupt)  # folded → one result
            assert w._lifecycle is worker_mod._Lifecycle.CLOSED
            # No fork: a later close() replays the SAME terminal error, not success.
            w._registry_lock = threading.Lock()
            assert isinstance(_catch(w.close), KeyboardInterrupt)

    def test_close_done_set_before_notify_lock_no_strand(self, monkeypatch):
        # attempt.done must be set BEFORE acquiring the notify CV, so a
        # BaseException during that (interruptible, possibly-blocking) acquire
        # cannot leave the attempt at done=False. The KI is injected on the
        # completion's CV acquire BY ORDER (the 2nd acquire of a clean close),
        # NOT by observing done — so if the code regressed to set done *inside*
        # that block, done would stay False and this test fails (strand assert +
        # a hanging second close caught by the hard timeout).
        import simpler.worker as worker_mod  # noqa: PLC0415

        w = self._make_l2(monkeypatch)  # owner = main
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            real_cv = w._hierarchical_start_cv
            state = {"count": 0, "injected": False}

            class _KIOnCompletionAcquire:
                # A clean close acquires the CV twice: (1) claim/drain block,
                # (2) the completion's notify. Raise on #2 regardless of `done`.
                def __enter__(self):
                    state["count"] += 1
                    if state["count"] == 2:
                        state["injected"] = True
                        raise KeyboardInterrupt
                    return real_cv.__enter__()

                def __exit__(self, *a):
                    return real_cv.__exit__(*a)

                def __getattr__(self, name):
                    return getattr(real_cv, name)

            w._hierarchical_start_cv = _KIOnCompletionAcquire()
            r1 = _run_catch(w.close)
            assert state["injected"] is True  # the KI was actually injected
            assert isinstance(r1, KeyboardInterrupt)  # the first close() surfaced it
            # Regression catch: done was published BEFORE the interrupted acquire.
            assert w._close_completion is not None and w._close_completion.done
            assert w._lifecycle is worker_mod._Lifecycle.CLOSED
            # The second close() resolves against the saved completion, no hang
            # (teardown succeeded, so it returns cleanly rather than replaying).
            w._hierarchical_start_cv = real_cv
            assert _run_catch(w.close) is None

    def test_close_outcome_retries_an_interrupt_before_publication(self, monkeypatch):
        import simpler.worker as worker_mod  # noqa: PLC0415

        interrupt = SystemExit("before close outcome publication")
        entered = threading.Event()
        release = threading.Event()
        joiner_waiting = threading.Event()
        attempt_type = worker_mod._CloseAttempt

        class _InterruptBeforeOutcome(attempt_type):
            __slots__ = ("_armed",)

            def __init__(self):
                super().__init__()
                object.__setattr__(self, "_armed", True)

            def publish(self, error, incomplete, *, cleanup_complete=False, fallback_error=None):
                if self._armed:
                    object.__setattr__(self, "_armed", False)
                    entered.set()
                    assert release.wait(10.0)
                    raise interrupt
                return super().publish(
                    error,
                    incomplete,
                    cleanup_complete=cleanup_complete,
                    fallback_error=fallback_error,
                )

            @property
            def done(self):
                done = super().done
                if not done:
                    joiner_waiting.set()
                return done

        monkeypatch.setattr(worker_mod, "_CloseAttempt", _InterruptBeforeOutcome)
        w = self._make_l2(monkeypatch)
        owner_result: list = []
        joiner_result: list = []

        def owner():
            w.init()
            owner_result.append(_run_catch(w.close))

        owner_thread = threading.Thread(target=owner)
        joiner_thread = threading.Thread(target=lambda: joiner_result.append(_run_catch(w.close)))
        owner_thread.start()
        try:
            assert entered.wait(5.0)
            joiner_thread.start()
            assert joiner_waiting.wait(5.0)
            assert joiner_thread.is_alive()
            release.set()
            owner_thread.join(5.0)
            joiner_thread.join(5.0)

            assert not owner_thread.is_alive()
            assert not joiner_thread.is_alive()
            assert owner_result == [interrupt]
            assert joiner_result == [interrupt]
            assert w._close_completion is not None and w._close_completion.done
            assert w._close_completion.error is interrupt
            assert _run_catch(w.close) is interrupt
        finally:
            release.set()
            owner_thread.join(5.0)
            if joiner_thread.ident is not None:
                joiner_thread.join(5.0)

    def test_close_outcome_survives_an_interrupt_after_publication(self, monkeypatch):
        import simpler.worker as worker_mod  # noqa: PLC0415

        interrupt = SystemExit("after close outcome publication")
        entered = threading.Event()
        release = threading.Event()
        attempt_type = worker_mod._CloseAttempt

        class _InterruptAfterOutcome(attempt_type):
            __slots__ = ("_armed",)

            def __init__(self):
                super().__init__()
                object.__setattr__(self, "_armed", True)

            def __setattr__(self, name, value):
                if name == "_outcome" and value is not None and self._armed:
                    super().__setattr__(name, value)
                    object.__setattr__(self, "_armed", False)
                    entered.set()
                    assert release.wait(10.0)
                    raise interrupt
                return super().__setattr__(name, value)

        monkeypatch.setattr(worker_mod, "_CloseAttempt", _InterruptAfterOutcome)
        w = self._make_l2(monkeypatch)
        owner_result: list = []
        joiner_result: list = []

        def owner():
            w.init()
            owner_result.append(_run_catch(w.close))

        owner_thread = threading.Thread(target=owner)
        joiner_thread = threading.Thread(target=lambda: joiner_result.append(_run_catch(w.close)))
        owner_thread.start()
        try:
            assert entered.wait(5.0)
            assert w._close_completion is not None and w._close_completion.done
            joiner_thread.start()
            joiner_thread.join(5.0)
            assert not joiner_thread.is_alive()
            assert joiner_result == [None]

            release.set()
            owner_thread.join(5.0)
            assert not owner_thread.is_alive()
            assert owner_result == [interrupt]
            assert w._close_completion.error is None
            assert _run_catch(w.close) is None
        finally:
            release.set()
            owner_thread.join(5.0)
            if joiner_thread.ident is not None:
                joiner_thread.join(5.0)

    def test_reap_deadline_starts_after_shutdown_broadcast(self, monkeypatch):
        # The child-reap grace must be measured from when SHUTDOWN is broadcast,
        # not from teardown entry: a slow pre-child cleanup step must not consume
        # it and reduce the reap to a single poll.
        import types  # noqa: PLC0415

        import simpler.worker as worker_mod  # noqa: PLC0415

        monkeypatch.setattr(worker_mod, "_CLOSE_CHILD_REAP_TIMEOUT_S", 1.0)
        clock = _ManualClock()
        monkeypatch.setattr(worker_mod, "_monotonic", clock.monotonic)
        w = Worker(level=3, num_sub_workers=0)
        w._worker = types.SimpleNamespace(
            close=lambda: None, check_control_payloads_retired=lambda: None
        )  # look "started" for the L3 branch

        def consume_pre_child_budget(_self):
            clock.now += 0.6

        monkeypatch.setattr(Worker, "_release_all_buffers", consume_pre_child_budget)
        captured: dict = {}

        def capture_reap(
            groups, deadline, report_pids=None, reports=None, core_swimlane_deadline=None, child_deadlines=None
        ):
            captured["remaining"] = deadline - clock.monotonic()
            assert core_swimlane_deadline is not None
            captured["core_swimlane_remaining"] = core_swimlane_deadline - clock.monotonic()

        monkeypatch.setattr(Worker, "_reap_child_groups", staticmethod(capture_reap))
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w._teardown_ready_tree()
        assert captured["remaining"] == pytest.approx(1.0)
        assert captured["core_swimlane_remaining"] == pytest.approx(worker_mod._CLOSE_A5_CORE_SWIMLANE_REAP_TIMEOUT_S)

    def test_a2a3_chip_can_report_after_configured_drain(self, monkeypatch):
        clock = _install_manual_worker_clock(monkeypatch)
        monkeypatch.setattr(worker_mod, "_STARTUP_POLL_INTERVAL_S", 1.0)
        monkeypatch.delenv("SIMPLER_SCHEDULER_TIMEOUT_MS", raising=False)
        monkeypatch.setenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", "75000000")
        monkeypatch.setenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", "80000")
        worker = Worker(level=3, platform="a2a3", device_ids=[0], l2_transport="mailbox")
        shm = SharedMemory(create=True, size=worker_mod.MAILBOX_FRAME_SIZE)
        worker._chip_shms.append(shm)
        worker._record_chip_pid(8001)
        # The child inherited the original timeouts at launch.
        monkeypatch.delenv("SIMPLER_OP_EXECUTE_TIMEOUT_US")
        monkeypatch.delenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS")
        monkeypatch.setattr(worker_mod.os, "waitpid", lambda pid, flags: (pid if clock.now >= 90 else 0, 0))
        try:
            worker._reclaim_child_groups(None)
            assert clock.now == 90
            assert 8001 in worker._teardown_reports
        finally:
            shm.close()
            with contextlib.suppress(FileNotFoundError):
                shm.unlink()

    def test_only_a5_core_swimlane_child_can_finish_after_ordinary_reap_deadline(self, monkeypatch):
        clock = _install_manual_worker_clock(monkeypatch)
        monkeypatch.setattr(worker_mod, "_STARTUP_POLL_INTERVAL_S", 1.0)
        calls = {}

        def exit_after_65_seconds(pid, _flags):
            calls[pid] = clock.now
            return (pid, 0) if clock.now >= 65 else (0, 0)

        monkeypatch.setattr(worker_mod.os, "waitpid", exit_after_65_seconds)
        shms = [SharedMemory(create=True, size=worker_mod.MAILBOX_FRAME_SIZE) for _ in range(2)]
        ordinary, core_swimlane = 8001, 8002
        try:
            worker_mod._mailbox_store_i32(
                worker_mod._buffer_field_addr(shms[1].buf, worker_mod._OFF_A5_CORE_SWIMLANE_USED), 1
            )
            groups = [(list(shms), [ordinary, core_swimlane])]
            with pytest.raises(TimeoutError, match=str(ordinary)):
                Worker._reap_child_groups(
                    groups,
                    worker_mod._CLOSE_CHILD_REAP_TIMEOUT_S,
                    core_swimlane_deadline=worker_mod._CLOSE_A5_CORE_SWIMLANE_REAP_TIMEOUT_S,
                )
            assert groups == [([shms[0]], [ordinary])]
            assert calls[core_swimlane] == 65
            assert calls[ordinary] <= worker_mod._CLOSE_CHILD_REAP_TIMEOUT_S + 1
        finally:
            for shm in shms:
                shm.close()
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

    @pytest.mark.parametrize("nested_level", [3, 4])
    def test_nested_child_relays_actual_leaf_core_swimlane_use_even_on_orchestration_error(
        self, monkeypatch, nested_level
    ):
        inner = Worker(level=nested_level, platform="a5", runtime="tensormap_and_ringbuffer")
        leaf = SimpleNamespace(buf=bytearray(worker_mod.MAILBOX_FRAME_SIZE))
        monkeypatch.setattr(inner, "_chip_shms" if nested_level == 3 else "_next_level_shms", [leaf])
        parent_buf = memoryview(bytearray(worker_mod.MAILBOX_FRAME_SIZE))
        digest = bytes(worker_mod.CALLABLE_HASH_DIGEST_BYTES)
        outer_config = CallConfig()
        outer_config.enable_core_swimlane = True
        monkeypatch.setattr(worker_mod, "_reexport_args_from_mailbox", lambda *args: (TaskArgs(), []))
        monkeypatch.setattr(worker_mod, "_read_config_from_mailbox", lambda *args, **kwargs: outer_config)

        def handle_two_tasks(_buf, _addr, *, handle_task, **_kwargs):
            # Core Swimlane is enabled only on the outer worker. Then reverse them and fail after the leaf dispatch.
            monkeypatch.setattr(inner, "_run_dispatched", lambda *args: None)
            assert handle_task(parent_buf, parent_buf) == (0, "")
            parent_addr = worker_mod._buffer_field_addr(parent_buf, worker_mod._OFF_A5_CORE_SWIMLANE_USED)
            assert worker_mod._mailbox_load_i32(parent_addr) == 0
            outer_config.enable_core_swimlane = False

            def run_then_fail(*args):
                worker_mod._mailbox_store_i32(
                    worker_mod._buffer_field_addr(leaf.buf, worker_mod._OFF_A5_CORE_SWIMLANE_USED), 1
                )
                raise ValueError("after Core Swimlane")

            monkeypatch.setattr(inner, "_run_dispatched", run_then_fail)
            code, message = handle_task(parent_buf, parent_buf)
            assert code and "after Core Swimlane" in message
            assert worker_mod._mailbox_load_i32(parent_addr) == 1

        monkeypatch.setattr(worker_mod, "_run_mailbox_loop", handle_two_tasks)
        worker_mod._child_worker_loop(parent_buf, {1: object()}, {digest: 1}, {}, {}, inner)

    def test_reap_child_groups_stuck_child_no_starvation(self, monkeypatch):
        # A stuck child in one group must not starve the reap of healthy children
        # in another. With every group SHUTDOWN up front, the interleaved reap
        # polls all groups each round, so healthy children that take a few polls
        # to exit are still reaped while one group's child is wedged; only the
        # wedged child remains a (reported) survivor.
        import simpler.worker as worker_mod  # noqa: PLC0415

        class _FakeShm:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

            def unlink(self):
                pass

        stuck_pid = 90001
        polls: dict[int, int] = {}

        def fake_waitpid(pid, _flags):
            polls[pid] = polls.get(pid, 0) + 1
            if pid == stuck_pid:
                return (0, 0)  # never exits
            if polls[pid] < 3:
                return (0, 0)  # healthy: needs a few polls to exit after SHUTDOWN
            return (pid, 0)  # reaped, clean exit

        monkeypatch.setattr(worker_mod.os, "waitpid", fake_waitpid)
        clock = _install_manual_worker_clock(monkeypatch)
        # Rollback reaping starts from an already-advanced startup clock.
        clock.now = 2.0
        reap_budget_s = 1.0
        max_polls = math.ceil(reap_budget_s / worker_mod._STARTUP_POLL_INTERVAL_S) * 2 + 10
        advance_clock = clock.sleep

        def bounded_sleep(seconds):
            if polls.get(stuck_pid, 0) > max_polls:
                raise AssertionError("reap polling did not stop at its logical deadline")
            advance_clock(seconds)

        monkeypatch.setattr(worker_mod, "_sleep", bounded_sleep)
        sub_shms, sub_pids = [_FakeShm()], [stuck_pid]
        chip_shms, chip_pids = [_FakeShm()], [90002]
        next_shms, next_pids = [_FakeShm()], [90003]
        groups = [(sub_shms, sub_pids), (chip_shms, chip_pids), (next_shms, next_pids)]
        deadline = clock.monotonic() + reap_budget_s
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            err = _run_catch(lambda: Worker._reap_child_groups(groups, deadline))  # type: ignore[arg-type]
        # The wedged child is a reported survivor, kept in its group...
        assert isinstance(err, TimeoutError) and str(stuck_pid) in str(err)
        assert sub_pids == [stuck_pid] and len(sub_shms) == 1
        # ...but the healthy children were reaped, freed, and removed.
        assert chip_pids == [] and chip_shms == [] and next_pids == [] and next_shms == []

    def test_non_owner_close_of_ready_raises(self, monkeypatch):
        # A READY worker holds same-thread-only native objects, so a close() from
        # a thread other than the init owner is rejected before touching the
        # lifecycle; the owner can still close cleanly.
        w = self._make_l2(monkeypatch)  # init owner = this (main) thread
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            err: list = []
            t = threading.Thread(target=lambda: err.append(_run_catch(w.close)))
            t.start()
            t.join(10.0)
            assert isinstance(err[0], RuntimeError)
            assert "thread that init" in str(err[0])
            w.close()  # owner closes cleanly

    def test_concurrent_close_owner_plus_joiner(self, monkeypatch):
        # Once the owner has published CLOSED and is mid-teardown, any thread may
        # join the in-flight attempt and observe the same completion — no second
        # (double-finalize) teardown.
        import simpler.worker as worker_mod  # noqa: PLC0415

        entered = threading.Event()
        release = threading.Event()
        joiner_waiting = threading.Event()
        orig_teardown = Worker._teardown_ready_tree
        attempt_type = worker_mod._CloseAttempt

        class _ObservedCloseAttempt(attempt_type):
            @property
            def done(self):
                done = super().done
                if not done:
                    joiner_waiting.set()
                return done

        def paused_teardown(self):
            entered.set()
            assert release.wait(10.0)
            return orig_teardown(self)

        monkeypatch.setattr(Worker, "_teardown_ready_tree", paused_teardown)
        monkeypatch.setattr(worker_mod, "_CloseAttempt", _ObservedCloseAttempt)
        w = self._make_l2(monkeypatch)
        results: dict = {}

        def owner():
            w.init()  # owner thread claims the epoch
            results["owner"] = _run_catch(w.close)

        ot = threading.Thread(target=owner)
        ot.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)  # owner published CLOSED, teardown paused
                assert w._lifecycle is worker_mod._Lifecycle.CLOSED
                joiner: list = []
                jt = threading.Thread(target=lambda: joiner.append(_run_catch(w.close)))
                jt.start()
                assert joiner_waiting.wait(3.0)
                assert w._close_completion is not None and not w._close_completion.done
                release.set()
                ot.join(10.0)
                jt.join(10.0)
                assert results["owner"] is None
                assert joiner == [None]
                assert w._lifecycle is worker_mod._Lifecycle.CLOSED
        finally:
            release.set()
            ot.join(5.0)

    def test_close_drains_in_flight_operation(self, monkeypatch):
        # An operation admitted before close() holds a lease; close() (the owner)
        # blocks in its drain until the in-flight op finishes, then tears down.
        import simpler.worker as worker_mod  # noqa: PLC0415

        entered = threading.Event()
        release = threading.Event()
        drain_started = threading.Event()

        def paused_run(self, *_a, **_k):
            entered.set()
            assert release.wait(10.0)
            return RunHandle._completed(self)

        monkeypatch.setattr(Worker, "_submit_locked", paused_run)
        w = self._make_l2(monkeypatch)  # owner = this (main) thread
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            handle = w.register(chip_callable())
            w.init()
            rt = threading.Thread(target=lambda: w.run(handle))
            rt.start()
            try:
                assert entered.wait(3.0)  # run() admitted, holding a lease
                assert w._active_ops == 1
                real_monotonic = worker_mod._monotonic

                def observe_drain_start():
                    drain_started.set()
                    return real_monotonic()

                monkeypatch.setattr(worker_mod, "_monotonic", observe_drain_start)

                def release_after_drain_starts():
                    assert drain_started.wait(10.0)
                    assert w._active_ops == 1
                    release.set()

                releaser = threading.Thread(target=release_after_drain_starts)
                releaser.start()
                w.close()  # owner close: drains the lease before teardown
                assert w._lifecycle is worker_mod._Lifecycle.CLOSED
                assert w._active_ops == 0
                releaser.join(5.0)
            finally:
                release.set()
                rt.join(5.0)

    def test_reentrant_close_from_operation_rejected(self, monkeypatch):
        # close() called from inside a leased operation (e.g. an orch fn) would
        # drain its own never-releasing lease; it must be rejected outright.
        result: dict = {}

        def reentrant_run(self, *_a, **_k):
            result["close_err"] = _run_catch(self.close)
            return RunHandle._completed(self)

        monkeypatch.setattr(Worker, "_submit_locked", reentrant_run)
        w = self._make_l2(monkeypatch)  # owner = main
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            handle = w.register(chip_callable())
            w.init()
            w.run(handle)  # inside, calls w.close() -> rejected
            assert isinstance(result["close_err"], RuntimeError)
            assert "within a run" in str(result["close_err"])
            w.close()  # after the op returns, close succeeds

    def test_close_timeout_defers_teardown_and_retry_completes(self, monkeypatch):
        # If an admitted operation outlives the drain budget, close() must NOT
        # tear down the live tree: it publishes CLOSED (admission fenced) but
        # leaves teardown UN-attempted (attempt INCOMPLETE) and the native object
        # intact, reporting TimeoutError. Because teardown never ran, this is the
        # one retryable close() path: a later close() drives it once the op ends.
        import simpler.worker as worker_mod  # noqa: PLC0415

        monkeypatch.setattr(worker_mod, "_ROLLBACK_GRACEFUL_TIMEOUT_S", 0.5)
        entered = threading.Event()
        release = threading.Event()

        def paused_run(self, *_a, **_k):
            entered.set()
            assert release.wait(10.0)
            return RunHandle._completed(self)

        monkeypatch.setattr(Worker, "_submit_locked", paused_run)
        w = self._make_l2(monkeypatch)  # owner = main
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            handle = w.register(chip_callable())
            w.init()
            rt = threading.Thread(target=lambda: _run_catch(lambda: w.run(handle)))
            rt.start()
            try:
                assert entered.wait(3.0)
                assert w._active_ops == 1
                clock = TickingClock()
                monkeypatch.setattr(worker_mod, "_monotonic", clock.monotonic)
                err = _run_catch(w.close)  # owner drains, times out at 0.5s
                assert isinstance(err, TimeoutError)
                assert w._lifecycle is worker_mod._Lifecycle.CLOSED  # admission fenced
                assert w._close_completion is not None and w._close_completion.incomplete
                assert w._chip_worker is not None  # native object NOT torn down
            finally:
                release.set()
                rt.join(5.0)
            w.close()  # op drained -> teardown runs once, to completion
            assert w._lifecycle is worker_mod._Lifecycle.CLOSED
            assert w._chip_worker is None
            assert w._close_completion is not None and not w._close_completion.incomplete

    def test_close_retry_still_drains_before_teardown(self, monkeypatch):
        # Regression: a retry close() while the op is STILL in flight must drain
        # again (teardown is still un-attempted), never tear down under a live op.
        import simpler.worker as worker_mod  # noqa: PLC0415

        monkeypatch.setattr(worker_mod, "_ROLLBACK_GRACEFUL_TIMEOUT_S", 0.4)
        entered = threading.Event()
        release = threading.Event()

        def paused_run(self, *_a, **_k):
            entered.set()
            assert release.wait(10.0)
            return RunHandle._completed(self)

        monkeypatch.setattr(Worker, "_submit_locked", paused_run)
        w = self._make_l2(monkeypatch)  # owner = main
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            handle = w.register(chip_callable())
            w.init()
            rt = threading.Thread(target=lambda: _run_catch(lambda: w.run(handle)))
            rt.start()
            try:
                assert entered.wait(3.0)
                clock = TickingClock()
                monkeypatch.setattr(worker_mod, "_monotonic", clock.monotonic)
                # First close: times out, CLOSED + incomplete, native intact.
                assert isinstance(_run_catch(w.close), TimeoutError)
                assert w._chip_worker is not None
                # Retry WHILE the op is still running: must drain again and time
                # out — must NOT tear down the still-in-use device.
                assert isinstance(_run_catch(w.close), TimeoutError)
                assert w._chip_worker is not None
                assert w._active_ops == 1
            finally:
                release.set()
                rt.join(5.0)
            w.close()  # op drained -> teardown completes
            assert w._chip_worker is None

    def test_l2_register_after_close_rejected(self, monkeypatch):
        from simpler.task_interface import ChipCallable  # noqa: PLC0415

        w = self._make_l2(monkeypatch)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            w.close()
            cc = ChipCallable.build(signature=[], func_name="x", binary=b"\x00", children=[])
            with pytest.raises(RuntimeError, match="closed"):
                w.register(cc)

    def _make_l2_with_chip(self, monkeypatch, chip_cls):
        import simpler.worker as worker_mod  # noqa: PLC0415

        import simpler_setup.runtime_builder as rb_mod  # noqa: PLC0415

        class _FakeBuilder:
            def __init__(self, *_a, **_k):
                pass

            def get_binaries(self, *_a, **_k):
                return SimpleNamespace(host_path="unused", aicpu_path="unused", aicore_path="unused")

        monkeypatch.setattr(worker_mod, "_ChipWorker", chip_cls)
        monkeypatch.setattr(
            worker_mod,
            "_initialize_chip_runtime",
            lambda chip, device, bins, **options: chip.init(device, bins, **options),
        )
        monkeypatch.setattr(rb_mod, "RuntimeBuilder", _FakeBuilder)
        return Worker(level=2, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer")

    def test_two_concurrent_l2_init_serialize_on_epoch(self, monkeypatch):
        # Two concurrent init() calls must serialize on the lifecycle epoch: the
        # first claims INITIALIZING and builds the one ChipWorker; the second is
        # rejected while the first holds the epoch — never a second _chip_worker.
        entered = threading.Event()
        release = threading.Event()
        build_count = {"n": 0}

        class _PausingChip(FakeWorkspaceAccounting):
            def __init__(self):
                build_count["n"] += 1
                # The owner's close() reads this chip's workspace accounting
                # before it releases anything, so the double carries the same
                # native handle the real one does. No budget is latched, which
                # is the answer that lets a teardown proceed.
                super().__init__()

            def init(self, *_a, **_k):
                entered.set()
                assert release.wait(10.0)

            def register_callable(self, *_a, **_k):  # pragma: no cover
                pass

            def finalize(self):
                pass

        w = self._make_l2_with_chip(monkeypatch, _PausingChip)
        errs: list = []
        close_result: list = []
        proceed = threading.Event()
        owner_finished = threading.Event()
        state: dict = {}

        def owner_body():
            errs.append(_run_catch(w.init))
            state["initialized"] = w._initialized
            state["build"] = build_count["n"]
            owner_finished.set()
            proceed.wait(10.0)
            # The winning (owner) thread closes, and its outcome is kept: a
            # teardown that raised here would otherwise leave the cleanup
            # journal and the native tree unresolved while this test passed.
            close_result.append(_run_catch(w.close))

        t1 = threading.Thread(target=owner_body)
        t1.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)
                # The second init sees INITIALIZING and rejects immediately.
                err2 = _run_catch(w.init)
                assert isinstance(err2, RuntimeError)
                assert "in progress" in str(err2)
                release.set()
                assert owner_finished.wait(10.0)
                assert errs == [None]
                assert state["initialized"] is True
                assert state["build"] == 1
                # Serialization settled; now let the owner tear the one
                # ChipWorker down and check that it did. The finally below still
                # releases and joins the thread if anything above failed first.
                proceed.set()
                t1.join(10.0)
                assert not t1.is_alive()
                assert close_result == [None]
        finally:
            release.set()
            proceed.set()
            t1.join(5.0)

    def test_l2_close_during_initializing_cancels_init(self, monkeypatch):
        # close() on a non-owner thread during an L2 INITIALIZING cooperatively
        # cancels the in-progress ChipWorker.init. The device is finalized by
        # init's cleanup, and close reaches CLOSED. Run close() in a thread so
        # release.set() fires while close() awaits init unwind.
        import simpler.worker as worker_mod  # noqa: PLC0415

        entered = threading.Event()
        release = threading.Event()
        cancel_latched = threading.Event()
        finalized = {"n": 0}

        class _PausingChip(FakeWorkspaceAccounting):
            def __init__(self):
                # close() reads this chip's workspace accounting before it
                # releases anything, so the double carries the same native
                # handle the real one does. No budget is latched here, which is
                # the answer that lets a teardown proceed.
                super().__init__()

            def init(self, *_a, **_k):
                entered.set()
                assert release.wait(10.0)

            def register_callable(self, *_a, **_k):  # pragma: no cover
                pass

            def finalize(self):
                finalized["n"] += 1

        w = self._make_l2_with_chip(monkeypatch, _PausingChip)
        real_monotonic = worker_mod._monotonic

        def observe_cancel():
            if w._cancel_token:
                cancel_latched.set()
            return real_monotonic()

        monkeypatch.setattr(worker_mod, "_monotonic", observe_cancel)
        init_err: list = []

        def owner_body():
            init_err.append(_run_catch(w.init))

        t1 = threading.Thread(target=owner_body)
        t1.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)

                close_result: list = []
                ct = threading.Thread(target=lambda: close_result.append(_run_catch(w.close)))
                ct.start()
                assert cancel_latched.wait(3.0)
                release.set()
                ct.join(10.0)
                t1.join(10.0)
                assert close_result == [None]
                assert w._lifecycle is worker_mod._Lifecycle.CLOSED
                assert finalized["n"] == 1  # device finalized by init cleanup
        finally:
            release.set()
            t1.join(5.0)


@requires_sim_binaries
class TestChipStartupFailure:
    """Chip (L2) startup failure — device-free via a faked ChipWorker on a2a3sim.

    Constructing an L3 with ``device_ids`` only reads the prebuilt runtime
    binaries; the forked chip child instantiates ``worker.ChipWorker``, which
    the test replaces so no silicon is required. The failure trips before
    ``dw.init()``, so the sim runtime is never actually driven. Exercises the
    same parent-side readiness barrier as the next-level edge (the #1003 spin at
    the former ``while ... != INIT_DONE`` was on this chip path).
    """

    def test_chip_init_failure_raises_bounded(self, monkeypatch):
        # chip-only L3; the chip forks from device_ids
        with fake_chip_l3(
            monkeypatch,
            script="raises",
            init=False,
            startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S,
        ) as l3:
            with pytest.raises(RuntimeError, match=CHIP_INIT_FAILURE):
                l3.init()

    def test_chip_init_hang_trips_deadline(self, monkeypatch):
        with fake_chip_l3(monkeypatch, script="hangs", init=False, startup_timeout_s=1.5) as l3:
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="deadline"):
                l3.init()
            assert time.monotonic() - started >= 1.5


class TestEligibleTargetPrecheck:
    """A childless L3 that accepted a callable must fail at init() — before any
    startup resource — rather than come up READY yet inert (a callable with no
    process to run on)."""

    def test_childless_l3_with_callable_rejected_at_init(self):
        w = Worker(level=3, num_sub_workers=0)
        w.register(lambda args: None)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="no eligible dispatch target"):
                    w.init()
                # The rejection is pre-resource: nothing was forked, and the
                # epoch never left NEW, so the worker is still constructible-away.
                assert w._sub_pids == []
        finally:
            w.close()

    def test_childless_l3_without_callable_inits(self):
        # No pre-registered callable: a childless L3 is a valid (if inert) host,
        # e.g. targets are registered later once children exist. It must init.
        w = Worker(level=3, num_sub_workers=0)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            assert w._initialized is True
            w.close()

    def test_sub_backed_l3_with_callable_inits(self):
        w = Worker(level=3, num_sub_workers=1)
        w.register(lambda args: None)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            assert w._initialized is True
            w.close()

    def test_registered_python_on_chip_only_l3_rejected(self):
        # A registered LOCAL_PYTHON callable is resolved only by a SUB/next-level
        # child, never a chip — so a chip-only L3 (device_ids, no sub/next) has no
        # eligible target for it. Rejected at init before any chip is forked
        # (device-free: the check runs before _start_hierarchical).
        w = Worker(level=3, device_ids=[0])
        w.register(lambda args: None)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(RuntimeError, match="LOCAL_PYTHON callable .* has no eligible"):
                    w.init()
        finally:
            w.close()

    def test_sub_backed_l3_python_callable_inits(self):
        # A LOCAL_PYTHON callable with a SUB resolver is eligible.
        w = Worker(level=3, num_sub_workers=1)
        w.register(lambda args: None)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            assert w._initialized is True
            w.close()

    @requires_sim_binaries
    def test_chip_backed_l3_with_chip_callable_inits(self, monkeypatch):
        # LOCAL_CHIP positive: the chip child resolves the ChipCallable and
        # prepares it before publishing INIT_READY, so the tree comes up READY.
        with fake_chip_l3(monkeypatch, init=False) as w:
            w.register(chip_callable())
            w.init()
            assert w._initialized is True

    def test_chipless_l3_with_chip_callable_rejected_at_init(self):
        # LOCAL_CHIP negative: a ChipCallable is installed only into chip child
        # loops, so a sub-backed but chipless L3 has no resolver for it.
        w = Worker(level=3, num_sub_workers=1)
        w.register(chip_callable())
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                with pytest.raises(
                    RuntimeError, match=r"LOCAL_CHIP callable .* \(needs a chip device \(device_ids\)\)"
                ):
                    w.init()
                assert w._chip_pids == []
        finally:
            w.close()

    def test_post_init_chip_callable_on_chipless_l3_rejected(self):
        # The same LOCAL_CHIP rule, one epoch later: an L3 that came up without
        # a chip child cannot resolve a ChipCallable handed to it post-init
        # either, so register() must reject it instead of returning an inert
        # handle.
        w = Worker(level=3, num_sub_workers=1)
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                w.init()
                with pytest.raises(ValueError, match=r"\(needs a chip device \(device_ids\)\)"):
                    w.register(chip_callable())
        finally:
            w.close()

    def test_remote_callable_requires_declared_mpi_target(self):
        with Worker(level=4, platform="a2a3sim", deployment={"children": [{"num_sub_workers": 1}]}) as worker:
            (worker_id,) = worker._mpi_direct_worker_ids
            with pytest.raises(ValueError, match="workers must name Direct MPI worker ids"):
                worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id + 1])
            handle = worker.register(RemoteCallable("pkg.remote:orch"), workers=[worker_id])
            assert worker._resolve_handle(handle).target_namespace == "REMOTE_TASK_DISPATCHER"
            worker._validate_eligible_targets()

            assert "Direct MPI" in worker._eligible_target_need("REMOTE_TASK_DISPATCHER", (worker_id + 1,))


class TestTerminalStateContract:
    """CLOSED is terminal: no later API reopens the epoch."""

    def test_init_after_close_is_rejected(self):
        w = Worker(level=3, num_sub_workers=1)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            w.close()
            import simpler.worker as worker_mod  # noqa: PLC0415

            assert w._lifecycle is worker_mod._Lifecycle.CLOSED
            with pytest.raises(RuntimeError, match="closed"):
                w.init()

    def test_register_after_close_is_rejected(self):
        w = Worker(level=3, num_sub_workers=1)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            w.close()
            with pytest.raises(RuntimeError, match="closed"):
                w.register(lambda args: None)

    def test_double_close_is_idempotent(self):
        w = Worker(level=3, num_sub_workers=1)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            w.close()
            w.close()

    def test_init_after_close_claim_is_rejected(self):
        # close() publishes CLOSED atomically at claim (before teardown finishes);
        # a concurrent init() observing CLOSED must be rejected, never reviving
        # the epoch mid-teardown.
        w = Worker(level=3, num_sub_workers=1)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            w.init()
            w.close()  # -> CLOSED
            with pytest.raises(RuntimeError, match="closed"):
                w.init()

    def test_add_worker_rejects_non_new_child(self):
        # add_worker requires a pristine NEW child (init happens in the forked
        # child process); an already-started/closed child is rejected.
        child = Worker(level=3, num_sub_workers=0)
        with _hard_timeout(_TEST_WALL_BUDGET_S):
            child.init()  # childless L3 comes up READY device-free
            try:
                parent = Worker(level=4, num_sub_workers=0)
                with pytest.raises(RuntimeError, match="must be NEW"):
                    parent.add_worker(child)
            finally:
                child.close()

    def test_add_worker_freezes_child_before_topology_publication(self):
        parent = Worker(level=4, num_sub_workers=0)
        child = Worker(level=3, num_sub_workers=0)
        worker_id = parent.add_worker(child)

        with child._hierarchical_start_cv:
            assert child._topology_parent is parent
            assert child._topology_worker_id == worker_id == 0
        with pytest.raises(RuntimeError, match="attached as a child"):
            child.init()

    def test_add_worker_rejects_self_attachment(self):
        worker = Worker(level=4, num_sub_workers=0)
        with pytest.raises(ValueError, match="cannot add a Worker to itself"):
            worker.add_worker(worker)

    def test_add_worker_rejects_already_attached_child(self):
        first_parent = Worker(level=4, num_sub_workers=0)
        second_parent = Worker(level=4, num_sub_workers=0)
        child = Worker(level=3, num_sub_workers=0)
        first_parent.add_worker(child)
        with pytest.raises(RuntimeError, match="already attached to another parent"):
            second_parent.add_worker(child)

    def test_add_worker_rejects_attached_parent(self):
        root = Worker(level=5, num_sub_workers=0)
        middle = Worker(level=4, num_sub_workers=0)
        leaf = Worker(level=3, num_sub_workers=0)
        root.add_worker(middle)
        with pytest.raises(RuntimeError, match="already attached as a child"):
            middle.add_worker(leaf)


class TestFailureSurfacing:
    """Every waiter on a failed init observes the same original cause, and a
    BaseException in start unwinds through the same rollback."""

    @staticmethod
    def _fail_start(entered, release, exc):
        def boom(self):
            entered.set()
            assert release.wait(10.0)
            raise exc

        return boom

    def test_all_waiters_get_same_original_failure(self, monkeypatch):
        entered = threading.Event()
        release = threading.Event()
        original = RuntimeError("distinctive start failure")
        waiters_parked = _observe_init_waiters(monkeypatch, expected=3)
        monkeypatch.setattr(Worker, "_start_hierarchical", self._fail_start(entered, release, original))

        w = Worker(level=3, num_sub_workers=1, startup_timeout_s=_DEADLINE_AFTER_WATCHDOG_S)
        init_err: list = []
        it = threading.Thread(target=lambda: init_err.append(_run_catch(w.init)))
        it.start()
        try:
            with _hard_timeout(_TEST_WALL_BUDGET_S):
                assert entered.wait(3.0)
                reg_errs: list = []
                n = 3

                def do_reg():
                    reg_errs.append(_run_catch(lambda: w.register(lambda args: None)))

                threads = [threading.Thread(target=do_reg) for _ in range(n)]
                for t in threads:
                    t.start()
                assert waiters_parked.wait(3.0)
                release.set()
                for t in threads:
                    t.join(10.0)
                it.join(10.0)
                # init surfaced the original; every parked register raised a
                # RuntimeError chained from the SAME original exception object.
                assert init_err[0] is original
                assert len(reg_errs) == n
                for err in reg_errs:
                    assert isinstance(err, RuntimeError)
                    assert err.__cause__ is original
        finally:
            release.set()
            it.join(5.0)
            w.close()

    def test_keyboardinterrupt_before_ready_rolls_back(self, monkeypatch):
        def boom(self):
            raise KeyboardInterrupt()

        monkeypatch.setattr(Worker, "_start_hierarchical", boom)
        w = Worker(level=3, num_sub_workers=1)
        import simpler.worker as worker_mod  # noqa: PLC0415

        with _hard_timeout(_TEST_WALL_BUDGET_S):
            with pytest.raises(KeyboardInterrupt):
                w.init()
            # BaseException funnels into the same rollback: FAILED, no residual.
            assert w._lifecycle is worker_mod._Lifecycle.FAILED
            assert w._sub_pids == []
            w.close()

    def test_failed_hierarchical_start_restores_process_log_writer(self, monkeypatch):
        import simpler.worker as worker_mod  # noqa: PLC0415

        events: list[str] = []
        original = RuntimeError("injected failure after logger quiesce")

        monkeypatch.setattr(Worker, "_init_hierarchical", lambda self: None)
        monkeypatch.setattr(Worker, "_start_hierarchical", _raiser(original))
        monkeypatch.setattr(Worker, "_cleanup_partial_init", lambda self: events.append("cleanup"))
        monkeypatch.setattr(worker_mod, "_start_host_log_writer", lambda: events.append("writer"))

        w = Worker(level=3, num_sub_workers=1)
        with pytest.raises(RuntimeError) as raised:
            w.init()

        assert raised.value is original
        assert events == ["cleanup", "writer"]
        assert w._lifecycle is worker_mod._Lifecycle.FAILED
        w.close()
