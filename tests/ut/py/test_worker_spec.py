# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public declarations for recursive Worker trees."""

import inspect
import pickle
from dataclasses import FrozenInstanceError

import pytest
from simpler import Worker, WorkerSpec, WorkerTopology
from simpler.mpi_direct_topology import load_runtime_manifest_data, worker_topology_from_mpi
from simpler.task_interface import TaskArgs


def test_worker_tree_reserves_explicit_ids_before_automatic_numbering():
    children = [
        WorkerSpec(2, name="first", device_id=7),
        WorkerSpec(kind="sub", name="prepare"),
        WorkerSpec(2, device_id=9, worker_id=0),
        WorkerSpec(kind="sub", worker_id=0),
        WorkerSpec(2, device_id=2, worker_id=25),
        WorkerSpec(kind="sub"),
        WorkerSpec(2, device_id=8),
    ]
    node = WorkerSpec(3, children=children)
    children.clear()
    assert pickle.loads(pickle.dumps(node)) == node
    with Worker(node, platform="a2a3sim", transport="mailbox") as worker:
        topo = worker.topology
        assert isinstance(topo, WorkerTopology)
        assert worker.spec is node
        assert node.children[0].worker_id is None
        assert topo.worker_id is None
        assert [c.worker_id for c in topo.children] == [1, 1, 0, 0, 25, 2, 2]
        assert [c.device_id for c in topo.workers] == [7, 9, 2, 8]
        assert topo["first"] is topo.workers[0]
        assert topo["prepare"] is topo.subworkers[0]
        with pytest.raises(FrozenInstanceError):
            setattr(topo, "host", "192.0.2.10")  # noqa: B010
        with pytest.raises(KeyError):
            topo["unknown"]


@pytest.mark.parametrize("level", [True, 0, 1, 7, "3", None])
def test_invalid_levels(level):
    with pytest.raises(ValueError, match="level"):
        WorkerSpec(level)


@pytest.mark.parametrize("key", [False, -1, 2**31, 1.5])
def test_invalid_logical_or_physical_ids(key):
    with pytest.raises(ValueError, match="device_id"):
        WorkerSpec(2, device_id=key)
    with pytest.raises(ValueError, match="worker_id"):
        WorkerSpec(kind="sub", worker_id=key)


@pytest.mark.parametrize("name", ["", "  ", 7])
def test_invalid_names(name):
    with pytest.raises(ValueError, match="name"):
        WorkerSpec(kind="sub", name=name)


def test_invalid_siblings_and_roles():
    with pytest.raises(ValueError, match="duplicate child name"):
        WorkerSpec(3, children=[WorkerSpec(2, name="x", device_id=0), WorkerSpec(kind="sub", name="x")])
    for child in (WorkerSpec(kind="sub", worker_id=7), WorkerSpec(2, device_id=0, worker_id=7)):
        with pytest.raises(ValueError, match="duplicate .*worker_id"):
            WorkerSpec(3, children=[child, child])
    with pytest.raises(ValueError, match="root"):
        Worker(WorkerSpec(kind="sub"))
    with pytest.raises(ValueError, match="kind"):
        WorkerSpec(3, kind="bad")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="level"):
        WorkerSpec(3, kind="sub")
    with pytest.raises(ValueError, match="children"):
        WorkerSpec(kind="sub", children=[WorkerSpec(kind="sub")])


def test_declarations_keep_scheduler_and_device_fields_separate():
    assert set(inspect.signature(WorkerSpec).parameters) == {
        "level",
        "kind",
        "name",
        "worker_id",
        "host",
        "device_id",
        "children",
    }
    assert "global_device_ranks" not in inspect.signature(Worker).parameters
    with pytest.raises(TypeError, match="global_device_ranks"):
        Worker(WorkerSpec(3), global_device_ranks=[])
    with pytest.raises(ValueError, match="worker_id"):
        Worker(WorkerSpec(2, device_id=1, worker_id=0))
    with pytest.raises(ValueError, match="requires device_id"):
        WorkerSpec(2)
    with pytest.raises(ValueError, match="cannot own"):
        WorkerSpec(2, device_id=1, children=[WorkerSpec(kind="sub")])
    with pytest.raises(ValueError, match="device_id"):
        WorkerSpec(3, device_id=0)
    with pytest.raises(TypeError, match="must be a WorkerSpec"):
        WorkerSpec(3, children=[object()])  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="WorkerSpec"):
        Worker(3)
    with pytest.raises(TypeError, match="device_ids"):
        Worker(WorkerSpec(3), device_ids=[0])


def test_root_address_checked_at_init_before_accessing_the_device(monkeypatch):
    local, peer = "192.0.2.10", "192.0.2.11"
    monkeypatch.setattr("simpler.mpi_direct_worker_launch._source_address", lambda _host: local)

    def device_init(self):
        raise RuntimeError("reached device init")

    monkeypatch.setattr(Worker, "_init_level2", device_init)
    for host in (None, "127.0.0.1", local):
        with (
            Worker(WorkerSpec(2, device_id=0, host=host)) as worker,
            pytest.raises(RuntimeError, match="reached device"),
        ):
            worker.init()
    with Worker(WorkerSpec(2, device_id=0, host=peer)) as worker:
        assert worker.topology.host == peer and worker.topology.global_device_rank == 0
        with pytest.raises(ValueError, match="root host"):
            worker.init()


def test_inherited_and_explicit_placement_conflict_across_branches():
    local = "192.0.2.10"
    peer = "192.0.2.11"
    leaf = WorkerSpec(2, device_id=2, name="chip")
    node = WorkerSpec(3, host=peer, worker_id=9, name="peer", children=[leaf])
    other = WorkerSpec(3, children=[WorkerSpec(2, device_id=2, host=peer)])
    with pytest.raises(ValueError, match="multiple L2 owners"):
        Worker(WorkerSpec(4, host=local, children=[node, other]))
    root = WorkerSpec(4, host=local, children=[node, WorkerSpec(3, name="home", children=[leaf])])
    with pytest.raises(ValueError, match="mailbox"):
        Worker(root, transport="mailbox")
    with Worker(root, platform="a2a3sim") as worker:
        assert worker.spec is root
        assert worker.topology["home"]["chip"].host == local
        assert worker.topology["peer"]["chip"].host == peer
        assert str(worker.topology).splitlines() == [
            "L4 @ 192.0.2.10",
            "|-- peer L3 id=9 @ 192.0.2.11",
            "|   `-- chip L2 id=0 @ 192.0.2.11 device=2",
            "`-- home L3 id=0 @ 192.0.2.10",
            "    `-- chip L2 id=0 @ 192.0.2.10 device=2",
        ]
        topology = worker._owned_mpi_launch.topology
        assert [(e.host, e.global_device_ranks) for e in topology.executors if e.level == 2] == [
            (local, (0,)),
            (peer, (1,)),
        ]
        assert leaf.host is None


def test_local_worker_tree_uses_sparse_ids_for_both_kinds_of_submission(tmp_path):
    cpu = WorkerSpec(kind="sub", name="sub", worker_id=7)
    nodes = [WorkerSpec(3, name=name, worker_id=key, children=[cpu]) for name, key in (("a", 25), ("b", 7))]
    spec = WorkerSpec(4, children=[nodes[0], cpu, nodes[1]])
    with Worker(spec, platform="a2a3sim") as worker, Worker(spec, platform="a2a3sim") as other:
        topo = worker.topology

        def record(orch, args, _cfg):
            assert orch.topology.worker_id == args.scalar(0)
            assert orch.topology["sub"].worker_id == 7
            (tmp_path / str(args.scalar(0))).touch()

        child = worker.register(record)
        for bad in (other.topology["sub"], topo["b"], topo["a"]["sub"]):
            with pytest.raises(ValueError, match="direct sub"):
                worker.register(lambda args: None, workers=[bad])
        sub = worker.register(lambda args: (tmp_path / "sub").touch(), workers=[topo["sub"]])
        worker.init()
        with pytest.raises(RuntimeError, match="before init"):
            worker.register(print, subtree=topo["a"])

        def submit(orch, _args, cfg):
            assert orch.topology is topo
            reqs = [TaskArgs(), TaskArgs()]
            for key, arg in zip((25, 7), reqs):
                arg.add_scalar(key)
            with pytest.raises(ValueError, match="direct worker"):
                orch.submit_next_level(child, reqs[0], cfg, worker=topo["sub"])
            with pytest.raises(ValueError, match="direct sub"):
                orch.submit_sub(sub, worker=topo["a"]["sub"])
            orch.submit_next_level_group(child, reqs, cfg, workers=[topo["a"], 7])
            orch.submit_sub(sub, worker=topo["sub"])

        worker.run(submit)
        assert {f.name for f in tmp_path.iterdir()} == {"7", "25", "sub"}


def test_mailbox_descendants_reuse_the_resolved_parent_route(monkeypatch):
    local = "192.0.2.10"
    monkeypatch.setattr("simpler.mpi_direct_worker_launch._source_address", lambda _host: local)
    leaf = WorkerSpec(kind="sub", host=local, name="cpu")
    node = WorkerSpec(3, name="node", children=[leaf])
    pod = WorkerSpec(4, name="pod", children=[node])
    with Worker(WorkerSpec(5, children=[pod]), platform="a2a3sim") as worker:
        assert worker.topology["pod"]["node"]["cpu"].host == worker.topology.host
        assert leaf.host == local


@pytest.mark.parametrize("transport", ["mailbox", "mpi"])
def test_subtree_registration_is_scoped_to_one_scheduler_before_startup(transport):
    leaf = WorkerSpec(kind="sub", name="io", worker_id=7)
    nodes = [WorkerSpec(3, name=name, children=[leaf]) for name in ("a", "b")]
    pod = WorkerSpec(4, name="pod", children=nodes)
    tree = WorkerSpec(5, children=[pod])
    with Worker(tree, transport=transport) as root, Worker(tree, transport=transport) as other:
        a, b = root.topology["pod"].workers
        with pytest.raises(ValueError, match="descendant"):
            root.register(print, subtree=other.topology["pod"]["a"])
        with pytest.raises(ValueError, match="direct sub"):
            root.register(print, subtree=a, workers=[b["io"]])
        args = dict(subtree=a, workers=[a["io"]])
        first, second = root.register(print, **args), root.register(print, **args)
        assert first.hashid == second.hashid
        with pytest.raises(KeyError):
            root.unregister(first, subtree=b)
        root.unregister(first, subtree=a)
        root.unregister(second, subtree=a)


def test_execution_options_and_device_ranks_follow_logical_tree_order():
    chips = [WorkerSpec(2, worker_id=9, device_id=0), WorkerSpec(kind="sub"), WorkerSpec(2, device_id=1)]
    first = WorkerSpec(3, worker_id=25, children=[WorkerSpec(2, device_id=2)])
    second = WorkerSpec(3, worker_id=7, children=chips)
    root = WorkerSpec(4, children=[first, second])
    for transport in ("mailbox", "mpi"):
        with Worker(
            root,
            transport=transport,
            platform="a2a3",
            runtime="host_build_graph",
            enable_sdma=True,
            collect_across_runs=True,
            heap_ring_size=65536,
        ) as worker:
            assert [chip.global_device_rank for node in worker.topology.workers for chip in node.children] == [
                2,
                1,
                None,
                0,
            ]
            nodes = worker._resolved_global_nodes().values()
            assert [(node.device_ids, node.global_device_ranks) for node in nodes] == [((1, 0), (0, 1)), ((2,), (2,))]
            if transport == "mpi":
                assert worker._owned_mpi_launch is not None
                topology, _ = load_runtime_manifest_data(worker._owned_mpi_launch.topology.runtime_manifest(9))
                executors = topology.executors
                restored = worker_topology_from_mpi(topology, 0)
                assert [chip.global_device_rank for node in restored.workers for chip in node.workers] == [2, 1, 0]
                assert all(e.runtime == "host_build_graph" and e.collect_across_runs for e in executors if e.level)
                assert all(e.enable_sdma for e in executors if e.level)
                assert topology.heap_ring_size == 65536
                assert all(e.comm_profile == "a3-fabric-v1" for e in executors if e.level)
            else:
                for child in worker._next_level_workers:
                    assert child._config["heap_ring_size"] == 65536
                    assert child._config["comm_profile"] == "a3-fabric-v1"
                    assert child._config["runtime"] == "host_build_graph"
                    assert child._config["enable_sdma"] and child._config["collect_across_runs"]
