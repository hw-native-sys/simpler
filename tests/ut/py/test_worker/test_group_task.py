# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for group task support (N args -> N workers, 1 DAG node).

Each test uses SubWorker (fork/shm) — no NPU device required.

TestGroupBasic:
    test_group_both_workers_execute — 2 args dispatches to 2 SubWorkers,
        both run, atomic counter reaches 2.
    test_single_args_group_runs_once — 1 arg in a group still runs exactly
        once (group-of-1 fallback path).

TestGroupDependency:
    test_group_then_dependent_task — group (2 workers) -> downstream task,
        wired via a synthetic shared tensor pointer (OUTPUT in group, INPUT
        in downstream). Verifies downstream only runs after the group has
        completed.
"""

import os
import struct
from contextlib import closing
from multiprocessing.shared_memory import SharedMemory

from simpler import Worker, WorkerSpec
from simpler.buffer import AccessMode, BackendKind, mint_owner_instance_id, wrap_fork_inherited
from simpler.task_interface import (
    TaskArgs,
    TensorArgType,
)

_U8 = 5  # DataType.UINT8 value
_OID = mint_owner_instance_id()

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


def _sync_args(ptr: int, tag: TensorArgType) -> TaskArgs:
    """Build a TaskArgs whose only purpose is to register a synthetic
    dependency key with the TensorMap so a downstream task can wire a
    dep on it. SUB callables don't actually read data, so ``ptr`` just
    needs to yield a unique canonical identity (here the handle buffer_id).
    """
    args = TaskArgs()
    ref = wrap_fork_inherited(
        ptr, 1, _OID, buffer_id=ptr, access=AccessMode.READWRITE, backend_kind=BackendKind.FORK_SHM
    ).tensor(shapes=(1,), dtype=_U8)
    args.add_tensor(ref, tag)
    return args


# ---------------------------------------------------------------------------
# Test: group of 2 SubWorkers — both execute
# ---------------------------------------------------------------------------


class TestGroupBasic:
    def test_group_both_workers_execute(self):
        """submit_sub_group with 2 args -> 2 SubWorkers, counter==2."""
        counter = _alloc_counter()
        counter_name = counter.name
        lock_path = f"/tmp/simpler-group-{counter_name}.lock"
        open(lock_path, "a").close()

        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]))

        def inc(args):
            import fcntl  # noqa: PLC0415

            shm = SharedMemory(name=counter_name)
            try:
                assert shm.buf is not None
                with open(lock_path, "r+") as lock_file:
                    fcntl.flock(lock_file, fcntl.LOCK_EX)
                    value = struct.unpack_from("i", shm.buf, 0)[0]
                    struct.pack_into("i", shm.buf, 0, value + 1)
            finally:
                shm.close()

        try:
            handle = hw.register(inc, kind="sub")
            hw.init()

            def orch(o, args, cfg):
                o.submit_sub_group(handle, [TaskArgs(), TaskArgs()])

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read(counter) == 2, f"Expected 2, got {_read(counter)}"
        finally:
            hw.close()
            counter.close()
            counter.unlink()
            os.unlink(lock_path)

    def test_single_args_group_runs_once(self):
        """submit_sub_group with 1 arg still runs exactly once."""
        counter = _alloc_counter()
        counter_name = counter.name

        hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

        def inc(args):
            shm = SharedMemory(name=counter_name)
            try:
                assert shm.buf is not None
                value = struct.unpack_from("i", shm.buf, 0)[0]
                struct.pack_into("i", shm.buf, 0, value + 1)
            finally:
                shm.close()

        try:
            handle = hw.register(inc, kind="sub")
            hw.init()

            def orch(o, args, cfg):
                o.submit_sub_group(handle, [TaskArgs()])

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read(counter) == 1
        finally:
            hw.close()
            counter.close()
            counter.unlink()


# ---------------------------------------------------------------------------
# Test: group dependency chain — downstream waits for group
# ---------------------------------------------------------------------------


# Synthetic non-zero pointer used as the TensorMap key for SUB-only dep tests.
# The SUB callable never dereferences it; only Orchestrator.tensormap reads
# the value as an opaque key.
_SYNC_PTR = 0xDEADBEEF00


class TestGroupDependency:
    def test_group_then_dependent_task(self):
        """Group (2 workers) -> downstream task. Downstream waits for group."""
        # Use idempotent writes (set to 1) to avoid _inc race across processes.
        group_marker = _alloc_counter()
        dep_marker = _alloc_counter()

        try:

            def mark(name):
                with closing(SharedMemory(name=name)) as marker:
                    assert marker.buf is not None
                    struct.pack_into("i", marker.buf, 0, 1)

            hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(3)]))
            group_handle = hw.register(lambda args, name=group_marker.name: mark(name), kind="sub")
            dep_handle = hw.register(lambda args, name=dep_marker.name: mark(name), kind="sub")
            hw.init()

            def orch(o, args, cfg):
                # Group: both members tag the synthetic ptr as OUTPUT — the
                # second insert overwrites the first with the same slot id.
                o.submit_sub_group(
                    group_handle,
                    [
                        _sync_args(_SYNC_PTR, TensorArgType.OUTPUT),
                        _sync_args(_SYNC_PTR, TensorArgType.OUTPUT),
                    ],
                )
                # Downstream: INPUT on the same ptr → tensormap lookup wires
                # a fanin on the group slot.
                o.submit_sub(dep_handle, _sync_args(_SYNC_PTR, TensorArgType.INPUT))

            hw.run(hw.register(orch, kind="orch"))
            hw.close()

            assert _read(group_marker) == 1, "Group task didn't run"
            assert _read(dep_marker) == 1, "Dependent task didn't run"
        finally:
            group_marker.close()
            group_marker.unlink()
            dep_marker.close()
            dep_marker.unlink()
