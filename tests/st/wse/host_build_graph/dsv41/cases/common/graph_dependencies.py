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
    predecessors = {tid for tid, successors in explicit.items() if window in successors}
    assert predecessors == {task_id(20)}, f"K221 expects only K20 as an explicit predecessor, got {predecessors}"


def _independent(graph, branch, kv):
    for source, targets in ((branch, kv), (kv, branch)):
        for task_id in sorted(source):
            path = _path(graph, task_id, targets)
            assert path is None, f"independent branches have an unexpected ancestor path: {' -> '.join(path)}"


def _require_paths(graph, sources, targets, label):
    for source in sorted(sources):
        for target in sorted(targets):
            path = _path(graph, source, {target})
            assert path is not None, f"missing {label} path {source} -> {target}"


def assert_front_branch_independence(deps_path, *, separate_attention=False):
    """Validate one Device's real depgen graph and return JSON-ready evidence.

    K201 feeds both K1 and K229. K229 feeds K18. QA14 feeds Q17/137 through
    explicit task edges. QA/Q and the K229 to K18 to K20 branch share no
    ancestor path, including K1 and K229. They can join at Query delivery
    (K216). Task IDs remain exact strings, independent of task order and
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
    kv_branch = roles["hidden"] | roles["kv"] | roles["cache"]
    _independent(graph, qa_branch, kv_branch)
    _require_paths(explicit, roles["norm"], roles["projection"], "explicit K201 to K1")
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


def assert_index_dependencies(ids, edges):
    """Check Indexer inputs after resolving the two K130 calls around K216."""
    graph = {tid: set() for tid in ids.values()}
    producers = set()
    for edge in edges:
        source, target = _task_id(edge["pred"]), _task_id(edge["succ"])
        graph[source].add(target)
        if target == ids["post"] and edge["source"] == "explicit":
            producers.add(source)
    assert {ids[131], ids["qb"], ids[216]} <= producers, f"missing direct Indexer Post input in {producers}"
    if 132 in ids:
        assert _path(graph, ids[132], {ids[131]}) is None, "Key blocks Index Weights"
    dense = {ids[k] for k in (60, 61, 131, 226, "qb") if k in ids}
    _independent(graph, dense, {ids[229], ids[18], ids[20]})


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


def assert_scan_attention_graph(document):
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
        assert task["block_num"] == (30 if kernel == 138 else 20)
        by_kernel[kernel] = _task_id(task["task_id"])
    assert len(set(by_kernel.values())) == 2
    edges = [(_task_id(e["pred"]), _task_id(e["succ"]), e.get("source")) for e in document["edges"]]
    assert edges == [(by_kernel[138], by_kernel[134], "explicit")], edges
    return by_kernel
