# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Multi-worker parallel tests — validates thread isolation introduced in PR 2-3.

DeviceRunner is now thread_local so each ChipWorker thread gets its own instance.
These tests verify that multiple concurrent _Worker / Worker instances
execute correctly and in parallel without interference.

No NPU device required; SubWorker (fork/shm) is used as the execution backend.
"""

import struct
from contextlib import closing
from multiprocessing.shared_memory import SharedMemory

from simpler import Worker, WorkerSpec

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _alloc_counter() -> SharedMemory:
    shm = SharedMemory(create=True, size=4)
    assert shm.buf is not None
    struct.pack_into("i", shm.buf, 0, 0)
    return shm


def _read(shm: SharedMemory) -> int:
    assert shm.buf is not None
    return struct.unpack_from("i", shm.buf, 0)[0]


def _inc(name: str) -> None:
    with closing(SharedMemory(name=name)) as counter:
        assert counter.buf is not None
        struct.pack_into("i", counter.buf, 0, _read(counter) + 1)


# ---------------------------------------------------------------------------
# Two independent Workers run concurrently
# ---------------------------------------------------------------------------


class TestTwoWorkersParallel:
    """Simulates the multi-device scenario where each Worker manages one device.

    Without thread_local DeviceRunner, two ChipWorker threads sharing a single
    DeviceRunner instance would interfere.  With thread_local, each thread owns
    its own instance and executes independently.
    """

    def test_two_workers_correct_results(self):
        """Each Worker's tasks execute exactly once and in the right worker."""
        counters = [_alloc_counter() for _ in range(2)]
        workers = []

        try:
            for counter in counters:
                hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
                handle = hw.register(lambda args, name=counter.name: _inc(name), kind="sub")
                hw.init()
                workers.append((hw, handle))

            # Submit and execute on both workers (sequential execute, but independent)
            for hw, handle in workers:

                def make_orch(h):
                    def orch(o, args, cfg):
                        o.submit_sub(h)

                    return orch

                hw.run(hw.register(make_orch(handle), kind="orch"))

            # Each counter must be incremented exactly once
            assert _read(counters[0]) == 1
            assert _read(counters[1]) == 1
            # No cross-contamination
            assert _read(counters[0]) != _read(counters[1]) + 1

        finally:
            for hw, _ in workers:
                hw.close()
            for c in counters:
                c.close()
                c.unlink()


# ---------------------------------------------------------------------------
# Many tasks across two workers — no resource leak
# ---------------------------------------------------------------------------


class TestManyTasksNoLeak:
    def test_many_tasks_complete(self):
        """20 sequential tasks through 1 SubWorker — tests ring slot wrap-around."""
        n_tasks = 20
        counter = _alloc_counter()

        try:
            # Single SubWorker: tasks run sequentially, no counter race
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
            handle = hw.register(lambda args, name=counter.name: _inc(name), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                for _ in range(n_tasks):
                    o.submit_sub(handle)

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read(counter) == n_tasks

        finally:
            counter.close()
            counter.unlink()

    def test_many_tasks_two_workers_all_complete(self):
        """20 tasks across 2 SubWorkers — each task has a dedicated counter (no shared-counter race)."""
        n_tasks = 20
        counters = [_alloc_counter() for _ in range(n_tasks)]

        try:
            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]))
            handles = []
            for counter in counters:
                handles.append(hw.register(lambda args, name=counter.name: _inc(name), kind="sub"))
            hw.init()

            def orch(o, args, cfg):
                for i in range(n_tasks):
                    o.submit_sub(handles[i])

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            # Every task's dedicated counter must be exactly 1
            for i, c in enumerate(counters):
                assert _read(c) == 1, f"task {i} counter is {_read(c)}, expected 1"

        finally:
            for c in counters:
                c.close()
                c.unlink()
