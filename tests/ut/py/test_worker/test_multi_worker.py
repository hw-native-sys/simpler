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

import os
import struct
import sys
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import pytest
from simpler.worker import Worker

from ._harness import fake_chip_l3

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


def _inc(buf) -> None:
    v = struct.unpack_from("i", buf, 0)[0]
    struct.pack_into("i", buf, 0, v + 1)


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
            for i in range(2):
                buf = counters[i].buf
                assert buf is not None
                hw = Worker(level=3, num_sub_workers=1)
                handle = hw.register(lambda args, b=buf, _i=i: _inc(b))
                hw.init()
                workers.append((hw, handle))

            # Submit and execute on both workers (sequential execute, but independent)
            for hw, handle in workers:

                def make_orch(h):
                    def orch(o, args, cfg):
                        o.submit_sub(h)

                    return orch

                hw.run(make_orch(handle))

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


@pytest.mark.skipif(sys.platform != "linux", reason="inspects mappings and file descriptors of live workers")
@pytest.mark.parametrize("nested", [False, True], ids=["chip-and-sub", "next-level-and-sub"])
def test_other_worker_children_discard_registered_uploads(monkeypatch, nested):
    torch = pytest.importorskip("torch")
    with fake_chip_l3(monkeypatch, init=False) as owner:
        weights = torch.arange(16, dtype=torch.uint8).share_memory_()
        backing = os.readlink(f"/proc/self/fd/{weights.untyped_storage()._get_shared_fd()}")
        upload = owner.register_upload_tensor(weights)
        del weights

        def holds_backing(pid):
            proc = Path(f"/proc/{pid}")
            if any(line.endswith(backing) for line in (proc / "maps").read_text().splitlines()):
                return True
            for fd in (proc / "fd").iterdir():
                try:
                    if os.readlink(fd) == backing:
                        return True
                except FileNotFoundError:
                    continue
            return False

        chip_worker = Worker(
            level=3, num_sub_workers=1, device_ids=[0], platform="a2a3sim", runtime="tensormap_and_ringbuffer"
        )
        if nested:
            other = Worker(level=4, num_sub_workers=1)
            other.add_worker(chip_worker)
        else:
            other = chip_worker
        with other:
            other.init()
            child_pids = [*other._chip_pids, *other._sub_pids, *other._next_level_pids]
            assert len(child_pids) == 2
            assert all(not holds_backing(pid) for pid in child_pids)
            assert holds_backing(os.getpid())
            owner.release_buffer(upload)
            assert not holds_backing(os.getpid())


def test_attaching_worker_with_registered_upload_requires_release(monkeypatch, shared_upload_tensor):
    with fake_chip_l3(monkeypatch, init=False) as child, Worker(level=4) as parent:
        upload = child.register_upload_tensor(shared_upload_tensor(8))
        with pytest.raises(ValueError, match="release them before add_worker"):
            parent.add_worker(child)
        child.release_buffer(upload)
        parent.add_worker(child)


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
            hw = Worker(level=3, num_sub_workers=1)
            buf = counter.buf
            assert buf is not None
            handle = hw.register(lambda args: _inc(buf))
            hw.init()

            def orch(o, args, cfg):
                for _ in range(n_tasks):
                    o.submit_sub(handle)

            hw.run(orch)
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
            hw = Worker(level=3, num_sub_workers=2)
            handles = []
            for i in range(n_tasks):
                buf = counters[i].buf
                handles.append(hw.register(lambda args, b=buf, _i=i: _inc(b)))
            hw.init()

            def orch(o, args, cfg):
                for i in range(n_tasks):
                    o.submit_sub(handles[i])

            hw.run(orch)
            hw.close()

            # Every task's dedicated counter must be exactly 1
            for i, c in enumerate(counters):
                assert _read(c) == 1, f"task {i} counter is {_read(c)}, expected 1"

        finally:
            for c in counters:
                c.close()
                c.unlink()
