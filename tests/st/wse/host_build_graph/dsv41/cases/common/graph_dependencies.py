# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the captured MLA branches using depgen task identities and real edges."""

import json
from collections import deque
from pathlib import Path

ROLE_KERNELS = {
    "norm": {201},
    "hidden": {229},
    "projection": {1},
    "qa": {14},
    "q": {17, 137},
    "kv": {18},
    "cache": {20},
}


def _task_id(value):
    assert type(value) in (int, str) and str(value), f"invalid actual task ID: {value!r}"
    return str(value)


def _path(graph, start, targets):
    parents = {start: None}
    pending = deque([start])
    while pending:
        current = pending.popleft()
        if current in targets:
            result = [current]
            while parents[result[-1]] is not None:
                result.append(parents[result[-1]])
            return list(reversed(result))
        for successor in sorted(graph[current]):
            if successor not in parents:
                parents[successor] = current
                pending.append(successor)
    return None


def _assert_attention_inputs(tasks, explicit, *, separate_attention):
    def task_id(*kernels):
        matches = [_task_id(t["task_id"]) for t in tasks if set(kernels).intersection(t["kernel_ids"])]
        assert len(matches) == 1, f"expected one native task for {kernels}"
        return matches[0]

    if separate_attention:
        assert all(134 not in t["kernel_ids"] for t in tasks)
    join = () if separate_attention else (task_id(134),)
    query, window = task_id(216), task_id(221)
    for branch in ((task_id(17, 137), query, *join), (task_id(18), task_id(20), window, *join)):
        for source, consumer in zip(branch[:-1], branch[1:], strict=True):
            assert _path(explicit, source, {consumer}), f"missing explicit attention path {source} -> {consumer}"


def _independent(graph, branch, kv):
    for source, targets in ((branch, kv), (kv, branch)):
        for task_id in sorted(source):
            path = _path(graph, task_id, targets)
            assert path is None, f"QA/Q and KV have an unexpected ancestor path: {' -> '.join(path)}"


def _require_paths(graph, sources, targets, label):
    for source in sorted(sources):
        for target in sorted(targets):
            path = _path(graph, source, {target})
            assert path is not None, f"missing {label} path {source} -> {target}"


def assert_front_branch_independence(deps_path, *, separate_attention=False):
    """Validate one Device's real depgen graph and return JSON-ready evidence.

    K201 feeds K229. Its DMA senders share QA Cores, so K229 finishes before
    the independent K1 and K18 branches. Query delivery may join both.
    numeric width.
    """
    document = json.loads(Path(deps_path).read_text())
    _, _, evidence = _front_graph(document, separate_attention=separate_attention)
    return evidence


def _task_graph(document):
    """Check every dependency, including implicit edges, before examining explicit producer paths."""
    assert document.get("runtime") == "host_build_graph", "expected an actual host_build_graph depgen capture"
    tasks = document["tasks"]
    identifiers = [_task_id(task["task_id"]) for task in tasks]
    assert len(set(identifiers)) == len(identifiers), "duplicate actual task IDs in depgen capture"
    graph = {task_id: set() for task_id in identifiers}
    explicit = {task_id: set() for task_id in identifiers}
    roles = {role: set() for role in ROLE_KERNELS}
    for task, task_id in zip(tasks, identifiers, strict=True):
        kernels = task.get("kernel_ids")
        assert isinstance(kernels, list) and all(type(kernel) is int for kernel in kernels), (
            f"task {task_id} lacks real kernel_ids"
        )
        for role, selected in ROLE_KERNELS.items():
            if selected.intersection(kernels):
                roles[role].add(task_id)
    for role, task_ids in roles.items():
        assert task_ids, f"capture has no {role} task for kernel_ids {sorted(ROLE_KERNELS[role])}"
    explicit_edges = set()
    for edge in document["edges"]:
        predecessor, successor = _task_id(edge["pred"]), _task_id(edge["succ"])
        assert predecessor in graph and successor in graph, (
            f"edge references an absent actual task ID: {predecessor} -> {successor}"
        )
        graph[predecessor].add(successor)
        if edge.get("source") == "explicit":
            explicit[predecessor].add(successor)
            explicit_edges.add((predecessor, successor))
    indegrees = dict.fromkeys(graph, 0)
    for successors in graph.values():
        for successor in successors:
            indegrees[successor] += 1
    pending = deque(task_id for task_id, degree in indegrees.items() if degree == 0)
    visited = 0
    while pending:
        task_id = pending.popleft()
        visited += 1
        for successor in graph[task_id]:
            indegrees[successor] -= 1
            if indegrees[successor] == 0:
                pending.append(successor)
    assert visited == len(graph), "actual depgen task graph contains a cycle"
    return graph, explicit, roles, explicit_edges


def _front_graph(document, *, separate_attention=False):
    graph, explicit, roles, explicit_edges = _task_graph(document)
    qa_branch = roles["projection"] | roles["qa"] | roles["q"]
    kv_branch = roles["kv"] | roles["cache"]
    _independent(graph, qa_branch, kv_branch)
    _require_paths(explicit, roles["hidden"], roles["projection"], "explicit K229 to K1")
    _require_paths(explicit, roles["norm"], roles["hidden"], "explicit K201 to K229")
    _require_paths(explicit, roles["hidden"], roles["kv"], "explicit K229 to K18")
    qa_to_q = {}
    for q_id in sorted(roles["q"]):
        paths = [_path(explicit, qa_id, {q_id}) for qa_id in sorted(roles["qa"])]
        path = next((path for path in paths if path is not None), None)
        assert path is not None, f"Q task {q_id} has no explicit dependency path from an actual QA14 task"
        qa_to_q[q_id] = path
    _assert_attention_inputs(document["tasks"], explicit, separate_attention=separate_attention)
    return (
        graph,
        explicit,
        {
            "task_ids": sorted(graph),
            "roles": {role: sorted(task_ids) for role, task_ids in roles.items()},
            "explicit_edges": [{"pred": pred, "succ": succ} for pred, succ in sorted(explicit_edges)],
            "qa_to_q_paths": qa_to_q,
        },
    )


def resident_layer_graphs(document):
    """Split one Device's DAG by explicit ancestry, not task order or numeric IDs."""
    from ...multilayers.l0_l39.bindings import KERNEL_VARIANTS  # noqa: PLC0415

    # All three families share the C1 QA, Gate and FFN binaries. Only L20 uses compensated WO-A.
    common = {child: kernel for kernel, child in KERNEL_VARIANTS["c1_reindex"].items()}
    document = dict(
        document,
        tasks=[dict(t, kernel_ids=[common.get(k, k) for k in t["kernel_ids"]]) for t in document["tasks"]],
    )
    graph, explicit, _, _ = _task_graph(document)
    starts = [_task_id(t["task_id"]) for t in document["tasks"] if 201 in t["kernel_ids"]]
    assert len(starts) == 3, "expected three resident HC inputs"
    suffixes = [{tid for tid in graph if _path(explicit, start, {tid})} for start in starts]
    suffixes.sort(key=len, reverse=True)
    assert suffixes[0] == set(graph) and suffixes[2] < suffixes[1] < suffixes[0], "disconnected resident layers"
    layers, roles = {}, {}
    for number, suffix, following in zip((20, 24, 25), suffixes, [*suffixes[1:], set()], strict=True):
        ids = suffix - following
        tasks = [task for task in document["tasks"] if _task_id(task["task_id"]) in ids]
        compensated = KERNEL_VARIANTS["c1_full"][101]
        wo = [k for task in tasks for k in task["kernel_ids"] if k in (101, compensated)]
        assert wo == [compensated if number == 20 else 101], f"L{number} has the wrong WO-A variant"
        for task in tasks:
            task["kernel_ids"] = [101 if k == compensated else k for k in task["kernel_ids"]]
        edges = [edge for edge in document["edges"] if _task_id(edge["pred"]) in ids and _task_id(edge["succ"]) in ids]
        layers[number] = dict(runtime=document["runtime"], tasks=tasks, edges=edges)
        _front_graph(layers[number])
        for task in tasks:
            for kernel in {60, 132, 134, 136, 138, 201}.intersection(task["kernel_ids"]):
                assert (number, kernel) not in roles
                roles[number, kernel] = _task_id(task["task_id"])
    cache = (20, 132) if (20, 132) in roles else (20, 60)
    for source, target in (
        ((20, 136), (24, 201)),
        ((24, 136), (25, 201)),
        (cache, (24, 138)),
        ((20, 138), (24, 138)),
        (cache, (25, 134)),
        ((24, 138), (25, 134)),
    ):
        assert roles[target] in explicit[roles[source]], f"missing explicit resident edge {source} -> {target}"
    return layers


def assert_scan_attention_graph(document, *, attention_blocks=20):
    """Check one real Device graph using its own TaskIds."""
    assert document["runtime"] == "host_build_graph"
    tasks = document["tasks"]
    assert len(tasks) == 2
    by_kernel = {}
    for task in tasks:
        ids = [k for k in task["kernel_ids"] if k >= 0]
        assert len(ids) == 1 and ids[0] not in by_kernel
        kernel = ids[0]
        assert kernel in (138, 134)
        assert attention_blocks in (20, 30)
        assert task["block_num"] == (30 if kernel == 138 else attention_blocks)
        by_kernel[kernel] = _task_id(task["task_id"])
    assert len(set(by_kernel.values())) == 2
    edges = [(_task_id(e["pred"]), _task_id(e["succ"]), e.get("source")) for e in document["edges"]]
    assert edges == [(by_kernel[138], by_kernel[134], "explicit")], edges
    return by_kernel


def _layer_plan(child, active, *, engram=False):
    """Submission order, Block counts and placement-independent direct predecessors."""
    assert type(child) is int and 0 <= child < 4
    assert type(active) is int and 0 < active <= 30
    index = 132 if child == 0 else 61
    plan = {
        **({104: (20, ())} if engram else {}),
        201: (20, (104,) if engram else ()),
        229: (30, (201,)),
        18: (10, (229,)),
        20: (8, (18,)),
        61: (20, (201, 229)),
    }
    plan.update(
        {
            131: (20, (201, 61)),
            1: (20, (229, 131)),
            14: (20, (1,)),
            226: (20, (14,)),
            17: (16, (226,)),
            "qb": (16, (226, 17)),
            216: (30, (18, 20, 131, 226, 17, "qb")),
            221: (30, (20, 216)),
            "post": (active, (131, "qb", 216, 221)),
            **({132: (8, (61,))} if child == 0 else {}),
            138: (30, (index, "post", 221) if active < 30 else (index, "post")),
            134: (20, (216, 221, 138)),
            26: (16, (134,)),
            101: (20, (26,)),
            234: (20, (101,)),
            238: (30, (234,)),
            244: (30, (238,)),
        }
    )
    return plan


def _layer_roles(actual, plan, explicit):
    ids, projections = {}, []
    for tid, task in actual.items():
        kernels = [k for k in task["kernel_ids"] if k >= 0]
        assert len(kernels) == 1, f"ambiguous layer kernel identity on task {tid}"
        kernel = kernels[0]
        if kernel == 130:
            projections.append(tid)
            continue
        role = 17 if kernel == 137 else kernel
        assert role not in ids and role in plan, f"unexpected layer kernel {kernel}"
        ids[role] = tid
    assert ids.keys() == plan.keys() - {"qb", "post"}, "missing layer kernel"
    assert len(projections) == 2, "expected two distinct K130 tasks"
    # Post can have exactly as many Blocks as QB. K216 publishes QB to Post.
    qb = [tid for tid in projections if ids[216] in explicit[tid]]
    post = [tid for tid in projections if tid in explicit[ids[216]]]
    assert len(qb) == len(post) == 1 and qb != post, "QB and Post must be ordered across K216"
    ids.update(qb=qb[0], post=post[0])
    for role, tid in ids.items():
        count = actual[tid]["block_num"]
        assert type(count) is int and count == plan[role][0], f"wrong Block count for {role}: {count}"
    return ids


def _layer_dependencies(plan, orders):
    if orders is not None:
        assert orders.keys() == plan.keys(), "physical layer roles differ from the dispatch"
    last = {}
    required = set()
    for role, (blocks, predecessors) in plan.items():
        required.update((pred, role) for pred in predecessors)
        if orders is None:
            continue
        row = orders[role]
        assert len(row) == len(set(row)) == blocks and all(type(k) is int and 0 <= k < 30 for k in row), (
            f"invalid physical Core row for {role}"
        )
        for core in row:
            if core in last:
                required.add((last[core], role))
            last[core] = role
    return required


def assert_layer_graph(document, child, active, *, orders=None):
    """Check one complete Device graph with the actual producer and Core reuse dependencies."""
    graph, explicit, front = _front_graph(document)
    assert len(front["explicit_edges"]) == sum(e.get("source") == "explicit" for e in document["edges"]), (
        "duplicate explicit layer dependency"
    )
    actual = {_task_id(task["task_id"]): task for task in document["tasks"]}
    plan = _layer_plan(child, active, engram=orders is not None and 104 in orders)
    for kernel in (134, 101):
        if orders is not None and len(orders[kernel]) == 30:
            plan[kernel] = (30, plan[kernel][1])
    ids = _layer_roles(actual, plan, explicit)
    if child == 0:
        assert _path(graph, ids[132], {ids[131]}) is None, "Key blocks Index Weights"
    dense = {ids[k] for k in (61, 131, 226, "qb")}
    _independent(graph, dense, {ids[18], ids[20]})
    pair = {ids[138], ids[134]}
    scan = assert_scan_attention_graph(
        dict(
            runtime=document["runtime"],
            tasks=[actual[i] for i in pair],
            edges=[e for e in document["edges"] if {_task_id(e["pred"]), _task_id(e["succ"])} <= pair],
        ),
        attention_blocks=plan[134][0],
    )
    assert all(ids[k] == v for k, v in scan.items())
    required = _layer_dependencies(plan, orders)
    for first, last in sorted(required, key=str):
        assert ids[last] in explicit[ids[first]], f"missing layer dependency {first} -> {last} (direct explicit edge)"
    if orders is not None:
        roles = {tid: role for role, tid in ids.items()}
        for source, successors in graph.items():
            for target in successors:
                edge = roles[source], roles[target]
                assert edge in required, f"unexpected layer dependency {edge[0]} -> {edge[1]}"
    return ids
