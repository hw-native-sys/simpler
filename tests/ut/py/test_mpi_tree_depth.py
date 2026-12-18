# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Rank placement and routing through nested Direct MPI schedulers."""

import json

import pytest
from simpler import WorkerSpec
from simpler.mpi_direct_cleanup import MpiDirectCleanupLedger
from simpler.mpi_direct_runtime import _create_rank_worker
from simpler.mpi_direct_topology import (
    MpiDirectTopology,
    load_runtime_manifest_data,
    worker_topology_from_mpi,
)
from simpler.worker import Worker


def _tree():
    # Host grouping puts the L4 parent after one of its children. Each host
    # owns device 3, and a compute child and a CPU SubWorker share ID 20.
    local = {"host": "host-a", "platform": "a2a3sim"}
    peer = {"host": "host-b", "platform": "a2a3sim"}
    cpu = {"host": "host-a", "platform": "cpu", "runtime": "python", "level": 0}
    return {
        "controller_host": "host-a",
        "controller_level": 6,
        "executor_ranks": [
            {**local, "rank": 1, "parent_rank": 0, "level": 5, "worker_id": 0, "logical_id": 50},
            {**local, "rank": 2, "parent_rank": 6, "level": 3, "worker_id": 0, "logical_id": 30},
            {**local, "rank": 3, "parent_rank": 2, "level": 2, "worker_id": 1, "logical_id": 21, "device_ids": [3]},
            {**cpu, "rank": 4, "parent_rank": 2, "worker_id": 2, "subworker_id": 20},
            {**cpu, "rank": 5, "parent_rank": 1, "worker_id": 1, "subworker_id": 40},
            {**peer, "rank": 6, "parent_rank": 1, "level": 4, "worker_id": 0, "logical_id": 40},
            {**peer, "rank": 7, "parent_rank": 2, "level": 2, "worker_id": 0, "logical_id": 20, "device_ids": [3]},
        ],
    }


def test_rank_manifest_preserves_logical_paths_and_reports():
    topology = MpiDirectTopology.from_dict(_tree())
    topology, session = load_runtime_manifest_data(topology.runtime_manifest(17))
    assert topology.worker_path(7) == "L6/L5[50]/L4[40]/L3[30]/L2[20]"
    assert [child.worker_id for child in topology.children_of(2)] == [0, 1, 2]
    reports = MpiDirectCleanupLedger(topology, "job", session).snapshot()
    assert [(reports[i].role, reports[i].worker_id) for i in (0, 1, 6, 2, 7, 4)] == [
        ("L6", None),
        ("L5", 50),
        ("L4", 40),
        ("L3", 30),
        ("L2", 20),
        ("SUB", 20),
    ]


def test_nested_device_order_and_direct_subworker_ownership():
    topology = MpiDirectTopology.from_dict(_tree())
    for rank in (1, 6, 2):
        scheduler = topology.executor_for_rank(rank)
        assert topology.device_members(scheduler) == ((3, "host-b", 1), (3, "host-a", 0))
        # L4 (rank 6) can reach the chips but does not own the SubWorker under L3.
        assert topology.has_subworkers(scheduler) is (rank in (1, 2))
    assert not topology.has_subworkers(topology.executor_for_rank(3))
    assert not topology.device_members(topology.executor_for_rank(4))


@pytest.mark.parametrize(
    ("rank", "change", "message"),
    [
        (2, {"parent_rank": 1}, "direct L4 parent"),
        (5, {"parent_rank": 3}, "scheduler parent"),
        (6, {"worker_id": 2}, "dense and ordered"),
        (6, {"device_ids": [7]}, "declare all devices as L2 ranks"),
        (3, {"logical_id": 20}, "logical_ids must be unique"),
        (6, {"logical_id": -1}, "logical_id must be"),
        (6, {"logical_id": 2**31}, "logical_id must be"),
        (1, {"logical_id": True}, "logical_id must be"),
        (4, {"logical_id": 8}, "logical_id must be"),
    ],
)
def test_invalid_intermediate_routes_are_rejected_before_launch(rank, change, message):
    tree = _tree()
    tree["executor_ranks"][rank - 1].update(change)
    with pytest.raises(ValueError, match=message):
        MpiDirectTopology.from_dict(tree)


def test_named_siblings_keep_declaration_order_across_rank_and_slot_sorting():
    host, peer = "192.0.2.1", "192.0.2.2"
    scheduler = WorkerSpec(
        3,
        host=host,
        name="node",
        worker_id=30,
        children=[
            WorkerSpec(2, name="local", worker_id=21, device_id=3),
            WorkerSpec(kind="sub", name="prepare", worker_id=20),
            WorkerSpec(2, name="remote", worker_id=20, host=peer, device_id=3),
        ],
    )
    group = WorkerSpec(4, host=peer, name="group", children=[scheduler])
    pool = WorkerSpec(5, name="pool", children=[WorkerSpec(kind="sub", name="audit"), group])
    declaration = WorkerSpec(6, host=host, name="cluster", children=[pool])
    with Worker(declaration, platform="a2a3sim", transport="mpi") as worker:
        launch = worker._owned_mpi_launch
        assert launch is not None
        launch.set_runtime_env(None)
        topology = MpiDirectTopology.from_dict(launch._deployment)
    loaded, _ = load_runtime_manifest_data(json.loads(json.dumps(topology.runtime_manifest(17))))
    assert loaded.controller_name == "cluster"
    rank = next(spec.rank for spec in loaded.executors if spec.name == "node")
    assert [child.name for child in loaded.children_of(rank)] == ["remote", "local", "prepare"]
    assert [child.declaration_index for child in loaded.children_of(rank)] == [2, 0, 1]

    root = worker_topology_from_mpi(loaded, 0)
    assert (root.name, root.worker_id, root.level) == ("cluster", None, 6)
    assert [child.name for child in root["pool"].children] == ["audit", "group"]
    local = worker_topology_from_mpi(loaded, rank)
    for node in (root["pool"]["group"]["node"], local):
        assert (node.name, node.worker_id, node.host) == ("node", 30, host)
        assert [child.name for child in node.children] == ["local", "prepare", "remote"]
        assert [child.worker_id for child in node.workers] == [21, 20]
        assert node.subworkers == (node["prepare"],)
        assert node["prepare"].level is None and node["prepare"].worker_id == 20
        assert (node["remote"].host, node["remote"].device_id) == (peer, 3)


@pytest.mark.parametrize("index", [True, -1, 3, 1.5])
def test_declaration_index_must_be_an_integer_within_the_parent(index):
    data = _tree()
    data["executor_ranks"][2]["declaration_index"] = index
    with pytest.raises(ValueError, match="declaration_index"):
        MpiDirectTopology.from_dict(data)


@pytest.mark.parametrize(("field", "value"), [("name", "same"), ("declaration_index", 0)])
def test_siblings_of_different_kinds_cannot_share_name_or_position(field, value):
    data = _tree()
    for child in (2, 3):
        data["executor_ranks"][child][field] = value
    with pytest.raises(ValueError, match=field):
        MpiDirectTopology.from_dict(data)


@pytest.mark.parametrize("controller", [False, True])
def test_invalid_names_are_rejected_before_launch(controller):
    data = _tree()
    if controller:
        data["controller_name"] = " "
    else:
        data["executor_ranks"][0]["name"] = 4
    with pytest.raises(ValueError, match="name"):
        MpiDirectTopology.from_dict(data)


def test_mpi_executor_recovers_mailbox_children_without_inheriting_the_parent_name():
    data = {
        "controller_host": "host-a",
        "executor_ranks": [
            {
                "host": "host-a",
                "rank": 1,
                "worker_id": 0,
                "logical_id": 15,
                "platform": "a2a3sim",
                "name": "node",
                "declaration_index": 0,
                "device_ids": [4, 5],
                "num_sub_workers": 1,
            },
        ],
    }
    topology = MpiDirectTopology.from_dict(data)
    node = worker_topology_from_mpi(topology, 0)["node"]
    assert node.worker_id == 15
    assert [(c.name, c.worker_id, c.level, c.device_id) for c in node.children] == [
        (None, 0, 2, 4),
        (None, 1, 2, 5),
        (None, 2, None, None),
    ]


@pytest.mark.parametrize("level", [2, 3])
def test_rank_without_mpi_children_exposes_its_own_logical_identity(level):
    topology = MpiDirectTopology.from_dict(
        {
            "controller_host": "host-a",
            "controller_level": level + 1,
            "controller_platform": "a2a3sim",
            "executor_ranks": [
                {
                    "host": "host-b",
                    "rank": 1,
                    "level": level,
                    "worker_id": 0,
                    "logical_id": 8,
                    "platform": "a2a3sim",
                    "name": "target",
                    "device_ids": [5],
                },
            ],
        }
    )
    with _create_rank_worker(topology, topology.executor_for_rank(1)) as worker:
        node = worker.topology
        assert (node.name, node.worker_id, node.host) == ("target", 8, "host-b")
        chip = node if level == 2 else node.workers[0]
        assert (chip.host, chip.device_id) == ("host-b", 5)
