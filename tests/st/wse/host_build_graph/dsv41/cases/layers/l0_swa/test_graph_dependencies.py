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

import pytest

from ...common.dispatch_counts import capture_counts, single_dispatch

ROLE_KERNELS = {"qa": {14}, "q": {17, 137}, "kv": {18}}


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


def assert_front_branch_independence(deps_path):
    """Validate one Device's real depgen graph and return JSON-ready evidence.

    QA14 feeds Q17/137 through explicit task edges. QA/Q and KV18 share no
    ancestor path in either direction; a shared predecessor or successor is valid.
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
    branch = roles["qa"] | roles["q"]
    for source, targets in ((branch, roles["kv"]), (roles["kv"], branch)):
        for task_id in sorted(source):
            path = _path(graph, task_id, targets)
            assert path is None, f"QA/Q and KV have an unexpected ancestor path: {' -> '.join(path)}"
    qa_to_q = {}
    for q_id in sorted(roles["q"]):
        paths = [_path(explicit, qa_id, {q_id}) for qa_id in sorted(roles["qa"])]
        path = next((path for path in paths if path is not None), None)
        assert path is not None, f"Q task {q_id} has no explicit dependency path from an actual QA14 task"
        qa_to_q[q_id] = path
    return {
        "task_ids": sorted(graph),
        "roles": {role: sorted(task_ids) for role, task_ids in roles.items()},
        "explicit_edges": [{"pred": pred, "succ": succ} for pred, succ in sorted(explicit_edges)],
        "qa_to_q_paths": qa_to_q,
    }


@pytest.fixture
def captured_graph(tmp_path):
    def write(q_kernel=17, extra_edges=()):
        ids = {
            "hc": "9007199254740995",
            "qa": "18446744073709541001",
            "q": "4421",
            "kv": "903",
            "bind": "31",
            "join": "8",
        }
        kernels = {"hc": 13, "qa": 14, "q": q_kernel, "kv": 18, "bind": 226, "join": 19}
        tasks = [
            {"task_id": ids[name], "kernel_ids": [-1, kernels[name], -1]}
            for name in ("q", "join", "kv", "qa", "hc", "bind")
        ]
        edges = [
            {"pred": ids[pred], "succ": ids[succ], "source": source, "arg": -1}
            for pred, succ, source in (
                ("hc", "qa", "explicit"),
                ("hc", "kv", "explicit"),
                ("qa", "bind", "explicit"),
                ("bind", "q", "explicit"),
                ("q", "join", "explicit"),
                ("kv", "join", "explicit"),
                *extra_edges,
            )
        ]
        path = tmp_path / "deps.json"
        path.write_text(json.dumps({"runtime": "host_build_graph", "tasks": tasks, "edges": edges}))
        return path, ids

    return write


@pytest.mark.parametrize("q_kernel", [17, 137])
def test_independent_front_branches(captured_graph, q_kernel):
    path, ids = captured_graph(q_kernel)
    evidence = assert_front_branch_independence(path)
    assert evidence["roles"] == {"qa": [ids["qa"]], "q": [ids["q"]], "kv": [ids["kv"]]}
    assert evidence["qa_to_q_paths"] == {ids["q"]: [ids["qa"], ids["bind"], ids["q"]]}
    assert {"pred": ids["qa"], "succ": ids["bind"]} in evidence["explicit_edges"]


@pytest.mark.parametrize(
    "pred,succ,source",
    [
        ("qa", "kv", "explicit"),
        ("kv", "qa", "tensormap"),
        ("q", "kv", "explicit"),
        ("kv", "q", "explicit"),
        ("kv", "bind", "tensormap"),
    ],
)
def test_rejects_cross_branch_ancestors(captured_graph, pred, succ, source):
    path, ids = captured_graph(extra_edges=((pred, succ, source),))
    with pytest.raises(AssertionError, match="unexpected ancestor path") as error:
        assert_front_branch_independence(path)
    assert ids["kv"] in str(error.value)


def test_rejects_absent_edge_task_id(captured_graph):
    path, _ids = captured_graph()
    document = json.loads(path.read_text())
    document["edges"][0]["pred"] = "0"
    path.write_text(json.dumps(document))
    with pytest.raises(AssertionError, match="absent actual task ID: 0"):
        assert_front_branch_independence(path)


def test_requires_explicit_qa_to_q_path(captured_graph):
    path, ids = captured_graph()
    document = json.loads(path.read_text())
    for edge in document["edges"]:
        if edge["pred"] == ids["qa"]:
            edge["source"] = "tensormap"
    path.write_text(json.dumps(document))
    with pytest.raises(AssertionError, match="no explicit dependency path"):
        assert_front_branch_independence(path)


def test_rejects_missing_kernel_role(captured_graph):
    path, _ids = captured_graph()
    document = json.loads(path.read_text())
    for task in document["tasks"]:
        if 18 in task["kernel_ids"]:
            task["kernel_ids"] = [-1, 219, -1]
    path.write_text(json.dumps(document))
    with pytest.raises(AssertionError, match="no kv task"):
        assert_front_branch_independence(path)


def test_rejects_duplicate_task_ids(captured_graph):
    path, _ids = captured_graph()
    document = json.loads(path.read_text())
    document["tasks"].append(document["tasks"][0])
    path.write_text(json.dumps(document))
    with pytest.raises(AssertionError, match="duplicate actual task IDs"):
        assert_front_branch_independence(path)


def test_rejects_cycle(captured_graph):
    path, _ids = captured_graph(extra_edges=(("q", "qa", "explicit"),))
    with pytest.raises(AssertionError, match="contains a cycle"):
        assert_front_branch_independence(path)


@pytest.mark.parametrize("nodes", [1, 3])
def test_group_nodes_are_counted_once_per_run_slot(tmp_path, nodes):
    # A single callback can submit Scan, Fetch and Attention as three separate groups.
    for slot in range(nodes):
        for device in range(4):
            root = tmp_path / "capture" / f"rank{device}" / f"d{slot}"
            root.mkdir(parents=True)
            identity = dict(
                owner_instance_id="owner",
                run_id=1,
                task_slot=slot,
                group_size=4,
                group_index=device,
                chip_rank=device,
                endpoint_dispatch_id=slot + 1,
                host_pid=100 + device,
            )
            (root / "dispatch_identity.json").write_text(json.dumps(identity))
            (root / "wse_sram.json").write_text(json.dumps(dict(device_id=device)))
            tasks = [dict(task_id=i, kernel_ids=[kernel, -1, -1]) for i, kernel in enumerate((218, 219, 18))]
            (root / "deps.json").write_text(json.dumps(dict(tasks=tasks)))
    counts = capture_counts(tmp_path)
    assert counts["next_level"] == nodes
    assert counts["tasks"] == 12 * nodes
    assert counts["copy"] == counts["directory"] == counts["compute"] == 4 * nodes
    counts.update(host_submissions=1, completion_waits=1)
    assert single_dispatch(counts, range(4)) == (nodes == 1)
    (root / "dispatch_identity.json").unlink()
    with pytest.raises(ValueError, match="unmatched"):
        capture_counts(tmp_path)
