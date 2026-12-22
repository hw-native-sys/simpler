# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Program arguments across scheduler and compute boundaries."""

import pytest
from simpler.task_interface import TaskArgs
from simpler.worker import Worker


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


def test_relay_through_l6_and_expire_borrowed_programs():
    leaf = Worker(level=3, num_sub_workers=1)
    sub = leaf.register(_cpu)
    root = leaf
    registrations = [sub]
    for level in range(4, 7):
        parent = Worker(level=level, num_sub_workers=0)
        parent.add_worker(root)
        registrations.insert(0, parent.register(_dispatch if level == 4 else _relay))
        root = parent
    with root:
        root.init()
        args = _args(*registrations)
        run = root.submit(_relay, args)
        try:
            with pytest.raises(RuntimeError, match="unretired run"):
                leaf.unregister(sub)
        finally:
            run.wait()
        root.run(_relay, args)
        leaf.unregister(sub)
        with pytest.raises(KeyError, match="not live"):
            root.run(_relay, args)
        assert args.handle(0) is registrations[0]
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

        with pytest.raises(KeyError, match="not live"):
            root.run(group, _args(stale))
        with Worker(level=3, num_sub_workers=1) as foreign:
            with pytest.raises(KeyError, match="does not belong"):
                root.run(group, _args(foreign.register(_cpu)))
        root.run(group, TaskArgs())
