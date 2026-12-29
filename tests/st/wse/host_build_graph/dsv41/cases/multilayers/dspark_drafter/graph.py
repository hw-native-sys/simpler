# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe actual L2 submissions and verify the producer paths of one Draft graph."""

import json
import os
from collections import defaultdict
from contextlib import contextmanager
from unittest.mock import patch

from simpler.wse import SramBinding

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records

from ...common import task_barrier
from ...layers.dspark_swa import attention, barriers


@contextmanager
def single_run(worker):
    submissions, waits = [], []
    submit = worker._submit_locked
    wait = SramBinding.wait
    copy_from = worker.copy_from

    def observe(*args, **kwargs):
        run = submit(*args, **kwargs)
        submissions.append(run)
        return run

    def finish(batch, run, *args, **kwargs):
        wait(batch, run, *args, **kwargs)
        assert run.finalized
        waits.append(run)

    def read(*args, **kwargs):
        assert len(waits) == 1, "intermediate Draft Host read"
        return copy_from(*args, **kwargs)

    with (
        patch.object(worker, "_submit_locked", side_effect=observe),
        patch.object(SramBinding, "wait", finish),
        patch.object(worker, "copy_from", side_effect=read),
    ):
        yield submissions
    assert len(submissions) == 1 and waits == submissions
    assert not worker._fixed_allocations


def check_graph(folder, *, device=None):
    graph = json.loads((folder / "deps.json").read_bytes())
    tasks = sorted(graph["tasks"], key=lambda t: int(t["task_id"]))
    ids = defaultdict(list)
    for task in tasks:
        ids[task["kernel_ids"][0]].append(str(task["task_id"]))
    for kernel in (236, 233, 253, 255, 2):
        assert len(ids[kernel]) == 1
    for kernel in (231, 201, 229, 134, 234, 238, 244, 136):
        assert len(ids[kernel]) == 3
    assert len(ids[221]) == 6
    predecessors = defaultdict(set)
    for edge in graph["edges"]:
        predecessors[str(edge["succ"])].add(str(edge["pred"]))

    chains = []
    for i in range(3):
        chains.extend(
            (
                [ids[236][0], ids[231][i], ids[221][2 * i], ids[134][i]],
                [ids[233][0] if not i else ids[136][i - 1], ids[201][i], ids[229][i], ids[221][2 * i + 1], ids[134][i]],
                [ids[k][i] for k in (134, 234, 238, 244, 136)],
            )
        )
    chains.append([ids[136][-1], ids[253][0], ids[255][0], ids[2][0]])
    for chain in chains:
        for start, end in zip(chain, chain[1:], strict=False):
            pending, seen = [end], set()
            while pending:
                task = pending.pop()
                seen.add(task)
                pending.extend(predecessors[task] - seen)
            assert start in seen, (start, end, predecessors[end])
    if device is None:
        return
    rows, headers, issues = read_records(
        folder, folders=[folder], capture_id=os.environ["SIMPLER_WSE_MEMORY_CAPTURE_ID"]
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1, issues
    intervals = defaultdict(list)
    for begin, end in kernels.values():
        assert endpoint(begin) == endpoint(end)
        intervals[str(begin["task_id"])].append((begin, end))
    for task in tasks:
        spans = intervals[str(task["task_id"])]
        assert len(spans) == task["block_num"] * 4 == len({endpoint(a) for a, _ in spans})
    for chain in chains:
        task_barrier._ordered([(tid, task_barrier._bounds(intervals[tid])) for tid in chain])
    barriers.check_moe_tasks(graph, kernels, rounds, device)
    attention.check_attention_tasks(graph, kernels, rounds, device)
