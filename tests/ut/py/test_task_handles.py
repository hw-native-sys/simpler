# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Program arguments across scheduler and compute boundaries."""

from contextlib import contextmanager

import pytest
from _task_interface import MAX_REGISTERED_CALLABLE_IDS
from simpler import Worker, WorkerSpec
from simpler.startup_preparation import NodeStartupHook
from simpler.task_interface import TaskArgs

from tests.ut.py.test_worker._harness import chip_callable


def _args(*handles):
    args = TaskArgs()
    args.add_scalar(42)
    for handle in handles:
        args.add_handle(handle)
    return args


def _cpu(args):
    assert args.scalar(0) == 42


def _dispatch(orch, args, _config):
    assert args.scalar_count() == 1
    previous = getattr(orch, "_last_program", None)
    if previous is not None:
        with pytest.raises(KeyError, match="not live"):
            orch.submit_sub(previous, _args())
    orch._last_program = args.handle(0)
    with pytest.raises(ValueError, match="cannot unregister a borrowed"):
        orch._worker.unregister(args.handle(0))
    with pytest.raises(ValueError, match="cannot receive handle"):
        orch.submit_sub(args.handle(0), args)
    orch.submit_sub(args.handle(0), _args())


def _relay(orch, args, cfg):
    child = _args(*(args.handle(i) for i in range(1, orch._worker.level - 2)))
    orch.submit_next_level(args.handle(0), child, cfg, worker=0)


@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_relay_through_l6_and_expire_borrowed_programs(transport, require_mpi):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    node = WorkerSpec(3, name="node", children=[WorkerSpec(kind="sub", name="cpu")])
    pod = WorkerSpec(4, name="pod", children=[node])
    spec = WorkerSpec(6, children=[WorkerSpec(5, name="cluster", children=[pod])])
    with Worker(spec, platform="a2a3sim", transport=transport) as root:
        cluster = root.child("cluster")
        pod_ref = cluster.child("pod")
        cpu = pod_ref.child("node").child("cpu")
        relay = root.register(_relay, children=[cluster, pod_ref])
        dispatch = root.register(_dispatch, kind="orch", level=3)
        sub = cpu.register(_cpu, kind="sub")
        root.init()
        args = _args(relay, relay, dispatch, sub)
        relay_entry = root.register(_relay, kind="orch")
        run = root.submit(relay_entry, args)
        try:
            with pytest.raises(RuntimeError, match="unretired run"):
                cpu.unregister(sub)
        finally:
            run.wait()
        with pytest.raises(ValueError, match="scope"):
            root.unregister(sub)
        other = root.register(_cpu, kind="sub", level=2)
        cpu.unregister(sub)
        with pytest.raises(KeyError, match="not live"):
            root.run(relay_entry, args)
        root.run(relay_entry, _args(relay, relay, dispatch, other))
        root.unregister(other)
        assert args.handle(0) is relay
        assert args.snapshot_for_replay() is None
        args.clear()
        with pytest.raises(IndexError):
            args.handle(0)
        with pytest.raises(TypeError):
            args.add_handle(sub.digest)
        with pytest.raises(IndexError):
            args.handle(-1)


def test_group_validates_every_member_and_rejects_foreign_or_stale_handles():
    with Worker(level=4, num_sub_workers=0) as root:
        children = [Worker(level=3, num_sub_workers=1) for _ in range(2)]
        handles = [child.register(_cpu) for child in children]
        ids = [root.add_worker(child) for child in children]
        dispatch = root.register(_dispatch)
        stale = root.register(_dispatch)
        root.unregister(stale)
        root.init()

        late = children[0].register(_cpu)

        def group(orch, _args_unused, cfg):
            members = [_args(h) for h in handles]
            with pytest.raises(KeyError, match="not live"):
                orch.submit_next_level(dispatch, _args(late), cfg, worker=ids[0])
            with pytest.raises(ValueError, match="no authorized target"):
                orch.submit_next_level_group(dispatch, [members[0]] * 2, cfg, workers=ids)
            orch.submit_next_level_group(dispatch, members, cfg, workers=ids)

        group_entry = root.register(group, kind="orch")
        with pytest.raises(KeyError, match="not live"):
            root.run(group_entry, _args(stale))
        with Worker(level=3, num_sub_workers=1) as foreign:
            with pytest.raises(KeyError, match="does not belong"):
                root.run(group_entry, _args(foreign.register(_cpu)))
        root.run(group_entry, TaskArgs())


@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_registration_restricts_each_branch_before_group_admission(transport, require_mpi):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    first_id, second_id = 25, 7
    stages = [
        WorkerSpec(3, name=name, worker_id=worker_id, children=[WorkerSpec(kind="sub", name="cpu")])
        for name, worker_id in (("first", first_id), ("second", second_id))
    ]
    with Worker(WorkerSpec(4, children=stages), platform="a2a3sim", transport=transport) as root:
        first = root.child("first")
        dispatch = root.register(_dispatch, kind="orch", level=3)
        task = root.register(_cpu, kind="sub", level=2)
        root.init()
        local = first.register(_dispatch, kind="orch")
        cpu = first.child("cpu").register(_cpu, kind="sub")

        def check(orch, _args_unused, cfg):
            with pytest.raises(ValueError, match="authorized"):
                orch.submit_next_level_group(local, [_args(task), _args(task)], cfg, workers=[first_id, second_id])
            with pytest.raises(ValueError, match=r"no authorized target in child subtree 7$"):
                orch.submit_next_level(dispatch, _args(cpu), cfg, worker=second_id)
            with pytest.raises(ValueError, match=r"no authorized target in child subtree 7$"):
                orch.submit_next_level_group(dispatch, [_args(cpu), _args(cpu)], cfg, workers=[first_id, second_id])
            orch.submit_next_level_group(dispatch, [_args(cpu), _args(task)], cfg, workers=[first_id, second_id])

        root.run(root.register(check, kind="orch"), TaskArgs())
        root.unregister(dispatch)
        root.unregister(task)
        second = root.child("second")
        unused = second.register(lambda args: None, kind="sub")
        run = root.submit(
            root.register(
                lambda orch, args, cfg: orch.submit_next_level(local, args, cfg, worker=first_id), kind="orch"
            ),
            _args(cpu),
        )
        try:
            second.unregister(unused)
            with pytest.raises(RuntimeError, match="unretired run"):
                first.child("cpu").unregister(cpu)
        finally:
            run.wait()
        first.unregister(local)
        first.child("cpu").unregister(cpu)


def test_chip_and_subworker_share_the_same_l3_capacity():
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(kind="sub")])
    with Worker(stage, platform="a2a3sim", transport="mailbox") as root:
        for i in range(MAX_REGISTERED_CALLABLE_IDS - 1):
            root.register(lambda args, index=i: index, kind="sub")
        chip = chip_callable()
        first = root.register(chip)
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            root.register(_cpu, kind="sub")
        duplicate = root.register(chip)
        root.unregister(first)
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            root.register(chip_callable("other"))
        root.unregister(duplicate)
        root.register(_cpu, kind="sub")


@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_registration_capacity_is_local_to_the_dispatching_scheduler(transport, require_mpi):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    stages = [WorkerSpec(3, name=name, children=[WorkerSpec(kind="sub")]) for name in ("first", "second")]
    limit = MAX_REGISTERED_CALLABLE_IDS

    def program(index):
        return lambda args: index

    with Worker(WorkerSpec(4, children=stages), platform="a2a3sim", transport=transport) as root:
        first, second = root.child("first"), root.child("second")
        # The initial programs exceed one scheduler's capacity in aggregate.
        for i in range(limit - 1):
            first.register(program(i), kind="sub")
        second.register(program(limit), kind="sub")
        last = second.register(program(limit + 1), kind="sub")
        root.init()
        for i in range(2, limit):
            second.register(program(limit + i), kind="sub")

        # Only the first scheduler has room. The failed broadcast must give
        # back its last slot before a different program can use it.
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            root.register(_cpu, kind="sub", level=2)
        replacement = first.register(program(-1), kind="sub")
        first.unregister(replacement)
        # A failed broadcast of an existing program must preserve the original handle.
        original = first.register(_cpu, kind="sub")
        dispatch = first.register(_dispatch, kind="orch")
        relay = root.register(_relay, kind="orch")
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            root.register(_cpu, kind="sub", level=2)
        root.run(relay, _args(dispatch, original))
        first.unregister(original)
        replacement = first.register(program(-1), kind="sub")
        first.unregister(replacement)
        second.unregister(last)
        shared = root.register(_cpu, kind="sub", level=2)
        duplicate = first.register(_cpu, kind="sub")
        root.unregister(shared)
        root.run(relay, _args(dispatch, duplicate))
        second.register(program(-1), kind="sub")
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            first.register(program(-1), kind="sub")
        first.unregister(duplicate)
        first.register(program(-1), kind="sub")


class _LocalRegistration:
    def __init__(self, context):
        self.worker = context.inner_worker
        self.handle = self.worker.register(_cpu)
        self.child_first = context.parameters["child_first"]

    @contextmanager
    def task_scope(self, args):
        assert self.handle is not None
        if args.scalar_count():
            assert self.handle.digest == args.handle(0).digest
            if self.child_first:
                self.worker.unregister(self.handle)
            yield
        else:
            args.add_handle(self.handle)
            yield
            self.worker.unregister(self.handle)

    def close(self):
        self.handle = None


def _run_shared_cpu(orch, args, _config):
    orch.submit_sub(args.handle(0), _args())


@pytest.mark.direct_mpi
@pytest.mark.parametrize("child_first", [False, True])
def test_mpi_hook_and_parent_release_same_program_independently(require_mpi, child_first):
    require_mpi(native=True, default_mpich=True)
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    hook = NodeStartupHook(f"{__name__}:_LocalRegistration", {"child_first": child_first})
    with Worker(WorkerSpec(4, children=[stage]), platform="a2a3sim", transport="mpi", startup_hook=hook) as root:
        dispatch = root.register(_run_shared_cpu, kind="orch", level=3)
        entry = root.register(
            lambda orch, args, cfg: orch.submit_next_level(dispatch, args, cfg, worker=0), kind="orch"
        )
        root.init()
        shared = root.register(_cpu, kind="sub", level=2)
        root.run(entry, _args(shared))
        root.unregister(shared)
        if not child_first:
            # Only the hook's original handle remains on the second invocation.
            root.run(entry, TaskArgs())
        for i in range(MAX_REGISTERED_CALLABLE_IDS):
            root.register(lambda args, value=i: value, kind="sub", level=2)


def test_forwarded_handle_does_not_hold_the_last_direct_slot():
    stage = WorkerSpec(3, name="stage", children=[WorkerSpec(kind="sub", name="cpu")])
    spec = WorkerSpec(4, children=[stage, WorkerSpec(kind="sub", name="local")])
    with Worker(spec, transport="mailbox") as root:
        cpu = root.child("stage").child("cpu")
        forwarded = root.register(_cpu, children=[cpu])
        for i in range(MAX_REGISTERED_CALLABLE_IDS - 1):
            root.register(lambda args, index=i: index, kind="sub")
        mixed = root.register(_cpu, children=[cpu, root.child("local")])
        root.register(_dispatch, kind="orch")
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            root.register(lambda args: None, kind="sub")

        root.unregister(mixed)
        root.register(lambda args: None, kind="sub")
        with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS"):
            root.register(_cpu, kind="sub")
        root.unregister(forwarded)


def test_lost_mailbox_reply_rolls_back_only_the_new_subtree_loans(monkeypatch):
    from simpler._scoped_registration import REGISTER_SUBTREE, UNREGISTER_SUBTREE  # noqa: PLC0415

    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage, stage]), transport="mailbox") as root:
        first = root.child(root.topology.workers[0])
        dispatch = first.register(_dispatch, kind="orch")
        sub = first.register(_cpu, kind="sub")
        root.init()
        native = type(root._worker)
        send = native.broadcast_control_all
        releases = []

        def lose_reply(self, pool, command, payload, digest, **options):
            results = send(self, pool, command, payload, digest, **options)
            if command == REGISTER_SUBTREE and options["workers"] == [1]:
                raise TimeoutError("lost registration reply")
            if command == UNREGISTER_SUBTREE:
                releases.extend(options["workers"])
            return results

        with monkeypatch.context() as patch:
            patch.setattr(native, "broadcast_control_all", lose_reply)
            with pytest.raises(TimeoutError, match="lost registration reply"):
                root.register(_cpu, kind="sub", level=2)
        assert sorted(releases) == [0, 1]
        root.run(
            root.register(lambda orch, args, cfg: orch.submit_next_level(dispatch, args, cfg, worker=0), kind="orch"),
            _args(sub),
        )
