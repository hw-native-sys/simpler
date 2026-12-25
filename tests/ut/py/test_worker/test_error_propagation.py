# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for L4 error propagation from child workers up to Worker.run().

Covers the three failure paths that the mailbox OFF_ERROR / OFF_ERROR_MSG
channel has to carry:

1. SubWorker callable raises   →  Worker.run(orch_handle) re-raises with original
                                  Python exception type + message in the text.
2. Scope mid-failure           →  Nth submit sees its run error; the next
                                  Worker.run uses an independent error state.
3. L4 → L3 → SubWorker chain   →  Exception raised in bottom sub surfaces at
                                  L4 Worker.run() with an identifiable chain
                                  (sub_worker / child_worker prefixes).

All cases run on sub-workers only — no NPU required.
"""

import struct
import time
from contextlib import closing
from multiprocessing.shared_memory import SharedMemory

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs

_TEST_WALL_BUDGET_S = 30.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_shared_counter():
    shm = SharedMemory(create=True, size=4)
    buf = shm.buf
    assert buf is not None
    struct.pack_into("i", buf, 0, 0)
    return shm, buf


def _read_counter(buf) -> int:
    return struct.unpack_from("i", buf, 0)[0]


def _increment_counter(name: str) -> None:
    with closing(SharedMemory(name=name)) as counter:
        assert counter.buf is not None
        struct.pack_into("i", counter.buf, 0, _read_counter(counter.buf) + 1)


class SentinelError(ValueError):
    pass


# ---------------------------------------------------------------------------
# 1. SubWorker callable raises — original type+message preserved
# ---------------------------------------------------------------------------


def _dispatch_error(orch, args, _config):
    orch.submit_sub(args.handle(0))


class TestSubWorkerException:
    def test_sub_callable_raises_surfaces_at_run(self):
        def boom(args):
            raise SentinelError("boom-from-sub")

        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        handle = hw.register(boom, kind="sub")
        hw.init()
        try:

            def orch(o, args, cfg):
                o.submit_sub(handle)

            with pytest.raises(RuntimeError) as info:
                hw.run(hw.register(orch, kind="orch"))

            text = str(info.value)
            assert "sub_worker" in text
            assert "SentinelError" in text
            assert "boom-from-sub" in text
        finally:
            hw.close()

    def test_sub_callable_missing_id_surfaces(self):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        hw.init()
        try:

            def orch(o, args, cfg):
                o.submit_sub(42)

            with pytest.raises(TypeError) as info:
                hw.run(hw.register(orch, kind="orch"))
            assert "CallableHandle returned by Worker.register" in str(info.value)
        finally:
            hw.close()


# ---------------------------------------------------------------------------
# 2. Scope mid-failure — per-run wait rethrows once, next run clean
# ---------------------------------------------------------------------------


class TestScopeMidFailure:
    def test_orchestration_exception_is_synchronous(self):
        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        hw.init()
        try:

            def graph_boom(orch, args, cfg):
                raise SentinelError("graph-build-failure")

            with pytest.raises(SentinelError, match="graph-build-failure"):
                hw.run(hw.register(graph_boom, kind="orch"))

            assert hw.run(hw.register(lambda orch, args, cfg: None, kind="orch")) is None
        finally:
            hw.close()

    def test_failure_does_not_wedge_worker(self):
        """After a run() fails, the next run() using a clean orch succeeds.

        Register two callables — one that always raises, one that increments
        a shared counter. Fire the failing one first (should raise) then the
        succeeding one (should run to completion). Proves the next run owns a
        separate error state and is not permanently poisoned.

        Two callables rather than a shared-state toggle: the sub-worker is
        a forked child that inherits closure state copy-on-write; updates
        the parent makes to a Python dict are invisible on the child side.
        """
        counter_shm, counter_buf = _make_shared_counter()

        try:

            def boom(args):
                raise RuntimeError("unexpected text: [L2 draining]")

            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            fail_handle = hw.register(boom, kind="sub")
            ok_handle = hw.register(lambda args, name=counter_shm.name: _increment_counter(name), kind="sub")
            hw.init()
            try:

                def failing_orch(o, args, cfg):
                    o.submit_sub(fail_handle)

                def ok_orch(o, args, cfg):
                    o.submit_sub(ok_handle)

                with pytest.raises(RuntimeError, match=r"unexpected text: \[L2 draining\]"):
                    hw.run(hw.register(failing_orch, kind="orch"))

                ok_orch_entry = hw.register(ok_orch, kind="orch")
                hw.run(ok_orch_entry)
                assert _read_counter(counter_buf) == 1

                hw.run(ok_orch_entry)
                assert _read_counter(counter_buf) == 2
            finally:
                hw.close()
        finally:
            counter_shm.close()
            counter_shm.unlink()

    def test_subsequent_submit_raises_after_failure(self):
        """A second submit_sub after a failed first one must not swallow the error.

        With one sub worker we submit two tasks sequentially in the orch fn;
        the first one fails, so the second submit sees the current run's error
        and re-raises immediately (fail-fast). The exception reaching Worker.run is the
        original child failure — not some generic "orchestrator poisoned"
        wrapper.
        """

        def boom(args):
            raise SentinelError("fail-fast")

        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
        handle = hw.register(boom, kind="sub")
        hw.init()
        try:

            def orch(o, args, cfg):
                o.submit_sub(handle)
                # The second submit specifically exercises the native
                # fail-fast check. Wait for that state, rather than guessing
                # how long this server needs to propagate the child failure.
                deadline = time.monotonic() + _TEST_WALL_BUDGET_S
                while not o._o._current_run_failed_for_test():
                    if time.monotonic() >= deadline:
                        pytest.fail("child failure never reached the current orchestration run")
                    time.sleep(0.001)
                o.submit_sub(handle)

            with pytest.raises(RuntimeError) as info:
                hw.run(hw.register(orch, kind="orch"))
            assert "SentinelError" in str(info.value)
            assert "fail-fast" in str(info.value)
        finally:
            hw.close()


# ---------------------------------------------------------------------------
# 3. L4 → L3 → SubWorker chain — identifiable propagation
# ---------------------------------------------------------------------------


class TestL4ChainedFailure:
    def test_bottom_sub_failure_surfaces_at_l4(self):
        """A SentinelError in the innermost sub callable must reach the L4
        caller's run() with enough context to identify both layers.

        The error first bubbles from the SubWorker through the parent's failed
        completion as `std::runtime_error("sub_worker: ... SentinelError: ...")`.
        Inside the L3 orch fn this reaches the per-run wait, which rethrows. The L3
        child process catches that in _child_worker_loop and rewrites it
        as `child_worker level=3: RuntimeError: <original>`. The L4 parent's
        completion path rethrows again. The final string visible at the L4
        caller contains both prefixes.
        """

        def boom_sub(args):
            raise SentinelError("l3-sub-boom")

        stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
        w4 = Worker(WorkerSpec(4, children=[stage]))
        sub = w4.register(boom_sub, kind="sub", level=2)
        entry = w4.register(_dispatch_error, kind="orch", level=3)
        w4.init()
        try:

            def l4_orch(orch, args, config):
                task = TaskArgs()
                task.add_handle(sub)
                orch.submit_next_level(entry, task, config, worker=0)

            with pytest.raises(RuntimeError) as info:
                w4.run(w4.register(l4_orch, kind="orch"))
            text = str(info.value)
            # Two layers of prefix should both be visible in the message chain.
            assert "child_worker" in text
            assert "sub_worker" in text
            assert "SentinelError" in text
            assert "l3-sub-boom" in text
        finally:
            w4.close()
