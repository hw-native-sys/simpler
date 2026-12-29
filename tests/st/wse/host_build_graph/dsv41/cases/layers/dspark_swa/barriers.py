# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the local PE rounds and dependency edges of each Draft MoE dispatch."""

import json
import os
from collections import Counter, defaultdict

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from tests.st.wse.host_build_graph.dsv41.cases.common import task_barrier
from tests.st.wse.host_build_graph.dsv41.common.topology import cores_for


def check_moe(folder, device, *, cores=None):
    graph = json.loads((folder / "deps.json").read_bytes())
    assert len(graph["tasks"]) == 3
    rows, headers, issues = read_records(
        folder, folders=[folder], capture_id=os.environ["SIMPLER_WSE_MEMORY_CAPTURE_ID"]
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1, issues
    check_moe_tasks(graph, kernels, rounds, device, cores=cores)


def _data_edges(graph, gate, ffn, combine, hc):
    # Depgen numbers tensor arguments across blocks. Check every view, including
    # the twenty ranks which only participate in Down and the collective.
    expected = {}
    for rank in range(80):
        if hc is not None:
            expected[hc, gate, rank * 8] = 1024
            expected[hc, combine, rank * 9 + 5] = 4096
            expected[hc, combine, rank * 9 + 6] = 768
        expected[gate, ffn, rank * 7] = 40
        expected[gate, ffn, rank * 7 + 1] = 42240 if rank < 60 else 64
        expected[gate, combine, rank * 9] = 192
        expected[gate, combine, rank * 9 + 1] = 40
        expected[ffn, combine, rank * 9 + 2] = 2048
    for edge in graph["edges"]:
        pred, succ = str(edge["pred"]), str(edge["succ"])
        if pred not in (hc, gate, ffn) or succ not in (gate, ffn, combine):
            continue
        assert edge["source"] == "tensormap" and edge["overlap"] == "covered"
        size = expected.pop((pred, succ, edge["arg"]))
        assert edge["consumer_dtype"] == "UINT8"
        assert edge["producer_shape"] == edge["consumer_shape"] == [size]
        assert edge["producer_start_offset"] == edge["consumer_start_offset"]
    assert not expected, expected


def check_moe_tasks(graph, kernels, rounds, device, *, cores=None):
    """Check task instances separately when K238/K244/K136 recur across Draft layers."""
    cores = cores_for(80, None) if cores is None else tuple(cores)
    assert len(cores) == len(set(cores)) == 80
    counts = {238: 5, 244: 4, 136: 1}
    ids = {}
    tasks = sorted(graph["tasks"], key=lambda t: int(t["task_id"]))
    for task in tasks:
        selected = set(task["kernel_ids"]).intersection(counts)
        if selected:
            assert task["scope"] == "auto" and task["block_num"] == 80
            (kernel,) = selected
            ids[str(task["task_id"])] = kernel
    assert len(ids) in (3, 9) and list(ids.values()) == list(counts) * (len(ids) // 3)
    records = defaultdict(list)
    for begin, end in kernels.values():
        task = str(begin["task_id"])
        if task in ids:
            assert begin["core_id"] == cores[begin["block_idx"]]
            records[task].append((begin, end))
    for task in ids:
        assert len(records[task]) == 320
        assert {endpoint(b) for b, _ in records[task]} == task_barrier._members((device,), cores)
    hc = [str(t["task_id"]) for t in tasks if 234 in t["kernel_ids"]]
    if len(graph["tasks"]) != 3:
        assert len(hc) == len(ids) // 3
    ordered = list(ids)
    for start in range(0, len(ordered), 3):
        layer = ordered[start : start + 3]
        _data_edges(graph, *layer, hc[start // 3] if hc else None)
        task_barrier._ordered([(task, task_barrier._bounds(records[task])) for task in layer])
    actual = Counter()
    for barrier in rounds:
        first = barrier["arrivals"][0]
        task = str(first["task_id"])
        if task not in ids:
            continue
        assert barrier["complete"] and first["kind"] == "block"
        rank = first["block_idx"]
        members = {endpoint(event) for event in barrier["arrivals"].values()}
        assert members == task_barrier._members((device,), (cores[rank],))
        actual[task, rank] += 1
    assert actual == Counter({(t, r): counts[k] for t, k in ids.items() for r in range(80)})
