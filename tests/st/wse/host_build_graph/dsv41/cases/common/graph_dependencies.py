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

ROLE_KERNELS = {"projection": {1}, "qa": {14}, "q": {17, 137}, "kv": {18}, "cache": {20}}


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


def _assert_attention_inputs(tasks, explicit):
    def task_id(*kernels):
        matches = [_task_id(t["task_id"]) for t in tasks if set(kernels).intersection(t["kernel_ids"])]
        assert len(matches) == 1, f"expected one native task for {kernels}"
        return matches[0]

    attention = task_id(134)
    query, window = task_id(216), task_id(221)
    for branch in ((task_id(17, 137), query, attention), (task_id(18), task_id(20), window, attention)):
        for source, consumer in zip(branch[:-1], branch[1:], strict=True):
            assert _path(explicit, source, {consumer}), f"missing explicit attention path {source} -> {consumer}"


def assert_front_branch_independence(deps_path):
    """Validate one Device's real depgen graph and return JSON-ready evidence.

    QA14 feeds Q17/137 through explicit task edges. QA/Q and the KV18 to K20
    branch share no ancestor path. They can join at Query delivery (K216).
    Task IDs remain exact strings, independent of task order and numeric width.
    """
    document = json.loads(Path(deps_path).read_text())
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
    branch = roles["projection"] | roles["qa"] | roles["q"]
    kv = roles["kv"] | roles["cache"]
    for source, targets in ((branch, kv), (kv, branch)):
        for task_id in sorted(source):
            path = _path(graph, task_id, targets)
            assert path is None, f"QA/Q and KV have an unexpected ancestor path: {' -> '.join(path)}"
    qa_to_q = {}
    for q_id in sorted(roles["q"]):
        paths = [_path(explicit, qa_id, {q_id}) for qa_id in sorted(roles["qa"])]
        path = next((path for path in paths if path is not None), None)
        assert path is not None, f"Q task {q_id} has no explicit dependency path from an actual QA14 task"
        qa_to_q[q_id] = path
    _assert_attention_inputs(tasks, explicit)
    return {
        "task_ids": sorted(graph),
        "roles": {role: sorted(task_ids) for role, task_ids in roles.items()},
        "explicit_edges": [{"pred": pred, "succ": succ} for pred, succ in sorted(explicit_edges)],
        "qa_to_q_paths": qa_to_q,
    }
