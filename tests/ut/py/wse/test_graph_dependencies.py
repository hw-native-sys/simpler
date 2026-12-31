# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Synthetic depgen captures for the DSV41 L0 graph and grouped dispatches."""

import json

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import (
    assert_front_branch_independence,
    assert_index_dependencies,
)
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.dispatch_counts import capture_counts, single_dispatch


def _window_shards(ids):
    return [
        dict(
            pred=ids["cache"],
            succ=ids["window"],
            source="tensormap",
            tensor_id=str(i),
            producer_shape=[136],
            consumer_shape=[136],
            producer_start_offset="0",
            consumer_start_offset="0",
            consumer_dtype="UINT8",
            consumer_strides=[1],
            producer_strides=[1],
        )
        for i in range(32)
    ]


@pytest.fixture
def captured_graph(tmp_path):
    def write(q_kernel=17, extra_edges=()):
        ids = {
            "projection": "101",
            "norm": "9007199254740995",
            "hidden": "22901",
            "qa": "18446744073709541001",
            "q": "4421",
            "kv": "903",
            "bind": "31",
            "join": "8",
            "query": "216",
            "cache": "20",
            "window": "221",
        }
        kernels = {
            "norm": 201,
            "hidden": 229,
            "projection": 1,
            "qa": 14,
            "q": q_kernel,
            "kv": 18,
            "bind": 226,
            "join": 134,
            "query": 216,
            "cache": 20,
            "window": 221,
        }
        tasks = [
            {"task_id": ids[name], "kernel_ids": [-1, kernels[name], -1]}
            for name in (
                "q",
                "join",
                "kv",
                "qa",
                "projection",
                "norm",
                "hidden",
                "bind",
                "query",
                "cache",
                "window",
            )
        ]
        edges = [
            {"pred": ids[pred], "succ": ids[succ], "source": source, "arg": -1}
            for pred, succ, source in (
                ("norm", "projection", "explicit"),
                ("norm", "hidden", "explicit"),
                ("hidden", "kv", "explicit"),
                ("projection", "qa", "explicit"),
                ("qa", "bind", "explicit"),
                ("bind", "q", "explicit"),
                ("q", "query", "explicit"),
                ("query", "join", "explicit"),
                ("kv", "cache", "explicit"),
                ("window", "join", "explicit"),
                *extra_edges,
            )
        ]
        edges.extend(_window_shards(ids))
        path = tmp_path / "deps.json"
        path.write_text(json.dumps({"runtime": "host_build_graph", "tasks": tasks, "edges": edges}))
        return path, ids

    return write


@pytest.mark.parametrize("q_kernel", [17, 137])
def test_independent_front_branches(captured_graph, q_kernel):
    path, ids = captured_graph(q_kernel)
    evidence = assert_front_branch_independence(path)
    assert evidence["roles"] == {
        "norm": [ids["norm"]],
        "hidden": [ids["hidden"]],
        "projection": [ids["projection"]],
        "qa": [ids["qa"]],
        "q": [ids["q"]],
        "kv": [ids["kv"]],
        "cache": [ids["cache"]],
    }
    assert evidence["qa_to_q_paths"] == {ids["q"]: [ids["qa"], ids["bind"], ids["q"]]}
    assert {"pred": ids["qa"], "succ": ids["bind"]} in evidence["explicit_edges"]


@pytest.mark.parametrize(
    "pred,succ,source",
    [
        ("projection", "kv", "explicit"),
        ("projection", "cache", "explicit"),
        ("kv", "projection", "explicit"),
        ("cache", "projection", "tensormap"),
        ("qa", "kv", "explicit"),
        ("kv", "qa", "tensormap"),
        ("q", "kv", "explicit"),
        ("kv", "q", "explicit"),
        ("q", "cache", "explicit"),
        ("cache", "q", "explicit"),
        ("cache", "qa", "tensormap"),
        ("kv", "bind", "tensormap"),
    ],
)
def test_rejects_cross_branch_ancestors(captured_graph, pred, succ, source):
    path, ids = captured_graph(extra_edges=((pred, succ, source),))
    with pytest.raises(AssertionError, match="unexpected ancestor path") as error:
        assert_front_branch_independence(path)
    assert ids["cache" if "cache" in (pred, succ) else "kv"] in str(error.value)


def test_query_delivery_can_join_cache(captured_graph):
    path, _ = captured_graph(extra_edges=(("cache", "query", "explicit"),))
    assert_front_branch_independence(path)


def test_window_rejects_explicit_query_wait(captured_graph):
    path, _ = captured_graph(extra_edges=(("query", "window", "explicit"),))
    with pytest.raises(AssertionError, match="K221"):
        assert_front_branch_independence(path)


def test_window_rejects_unrelated_tensor_wait(captured_graph):
    path, _ = captured_graph(extra_edges=(("query", "window", "tensormap"),))
    with pytest.raises(AssertionError, match="K221"):
        assert_front_branch_independence(path)


def test_window_requires_all_shards(captured_graph):
    path, ids = captured_graph()
    doc = json.loads(path.read_text())
    doc["edges"] = [e for e in doc["edges"] if e["succ"] != ids["window"]]
    shards = _window_shards(ids)
    for edges in (
        shards,
        [dict(pred=ids["cache"], succ=ids["window"], source="explicit")],
        shards[:-1],
        [*shards[:-1], shards[0]],
        [*shards[:-1], dict(shards[-1], consumer_start_offset="1")],
    ):
        path.write_text(json.dumps(dict(doc, edges=doc["edges"] + edges)))
        if edges is shards:
            assert_front_branch_independence(path)
        else:
            with pytest.raises(AssertionError, match="shard"):
                assert_front_branch_independence(path)


@pytest.mark.parametrize("direction", [("projection", "hidden"), ("hidden", "projection")])
def test_shared_norm_readers_are_independent(captured_graph, direction):
    path, _ = captured_graph(extra_edges=((*direction, "tensormap"),))
    with pytest.raises(AssertionError, match="unexpected ancestor path"):
        assert_front_branch_independence(path)


@pytest.fixture
def index_graph():
    ids = {k: f"task-{k}" for k in (229, 18, 20, 60, 131, 132, 226, 216, "qb", "post")}
    edges = [
        dict(pred=ids[a], succ=ids[b], source="explicit")
        for a, b in ((226, "qb"), (131, "post"), ("qb", "post"), (60, 132))
    ]
    return ids, edges


@pytest.mark.parametrize("producer", [131, "qb"])
def test_index_post_rejects_only_indirect_input(index_graph, producer):
    ids, edges = index_graph
    edges[:] = [e for e in edges if (e["pred"], e["succ"]) != (ids[producer], ids["post"])]
    edges.extend(dict(pred=ids[a], succ=ids[b], source="explicit") for a, b in ((producer, 216), (216, "post")))
    with pytest.raises(AssertionError, match="Post"):
        assert_index_dependencies(ids, edges)


@pytest.mark.parametrize("producer", [131, "qb"])
def test_index_post_requires_direct_producers(index_graph, producer):
    ids, edges = index_graph
    assert_index_dependencies(ids, edges)
    for edge in edges:
        if (edge["pred"], edge["succ"]) == (ids[producer], ids["post"]):
            edge["source"] = "tensormap"
    assert_index_dependencies(ids, edges)
    edges[:] = [e for e in edges if (e["pred"], e["succ"]) != (ids[producer], ids["post"])]
    with pytest.raises(AssertionError, match="Post"):
        assert_index_dependencies(ids, edges)


@pytest.mark.parametrize(
    "source,target", [(131, 216), ("qb", 216), (216, "post"), (132, 131), (18, "qb"), (131, 20), (60, 18), (229, 226)]
)
@pytest.mark.parametrize("kind", ["explicit", "tensormap"])
def test_rejects_serialized_index_branches(index_graph, source, target, kind):
    ids, edges = index_graph
    edges.append(dict(pred=ids[source], succ=ids[target], source=kind))
    with pytest.raises(AssertionError, match="Key blocks|unexpected ancestor path"):
        assert_index_dependencies(ids, edges)


def test_rejects_absent_edge_task_id(captured_graph):
    path, _ids = captured_graph()
    document = json.loads(path.read_text())
    document["edges"][0]["pred"] = "0"
    path.write_text(json.dumps(document))
    with pytest.raises(AssertionError, match="absent actual task ID: 0"):
        assert_front_branch_independence(path)


def test_requires_qa_to_q_path(captured_graph):
    path, ids = captured_graph()
    document = json.loads(path.read_text())
    for edge in document["edges"]:
        if edge["pred"] == ids["qa"]:
            edge["source"] = "tensormap"
    path.write_text(json.dumps(document))
    assert_front_branch_independence(path)
    document["edges"] = [e for e in document["edges"] if e["pred"] != ids["qa"]]
    path.write_text(json.dumps(document))
    with pytest.raises(AssertionError, match="no dependency path"):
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
            tasks = [
                dict(task_id=i, block_num=i + 1, kernel_ids=[kernel, -1, -1])
                for i, kernel in enumerate((218, 219, 18, 232, 226, 999))
            ]
            (root / "deps.json").write_text(json.dumps(dict(tasks=tasks)))
    counts = capture_counts(tmp_path)
    assert counts["next_level"] == nodes
    assert counts["tasks"] == 24 * nodes
    assert counts["blocks"] == 84 * nodes
    assert counts["bind"] == counts["communication"] == counts["unclassified"] == 4 * nodes
    assert counts["copy"] == counts["directory"] == counts["compute"] == 4 * nodes
    counts.update(host_submissions=1, completion_waits=1)
    assert single_dispatch(counts, range(4)) == (nodes == 1)
    (root / "dispatch_identity.json").unlink()
    with pytest.raises(ValueError, match="unmatched"):
        capture_counts(tmp_path)


@pytest.mark.parametrize("missing", ["q", "query", "kv", "cache", "window"])
def test_attention_requires_query_and_window(captured_graph, missing):
    path, ids = captured_graph()
    doc = json.loads(path.read_text())
    doc["edges"] = [edge for edge in doc["edges"] if edge["pred"] != ids[missing]]
    path.write_text(json.dumps(doc))
    with pytest.raises(AssertionError, match="missing attention path"):
        assert_front_branch_independence(path)
