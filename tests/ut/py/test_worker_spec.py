# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline Worker declarations and resolved topology."""

import socket
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from ipaddress import IPv4Address
from unittest.mock import Mock

import pytest
from _task_interface import _local_ipv4_addresses
from simpler import Worker, WorkerSpec, WorkerTopology, _worker_tree
from simpler.startup_artifacts import StartupArtifactSpec


def test_resolve_standalone_chip():
    chip = WorkerSpec(2, device_id=3)
    node = chip.resolve()
    assert isinstance(node, WorkerTopology)
    assert node.worker_id is None
    assert node.host == "127.0.0.1"
    assert node.device_id == 3
    assert node.global_device_rank == 0
    assert node.children == ()
    with pytest.raises(FrozenInstanceError):
        node.device_id = 4


def test_mixed_tree_keeps_declaration_order_and_ranks_by_logical_id():
    a, b = "192.0.2.10", "192.0.2.20"

    def stage(name, key, host, peer, device):
        return WorkerSpec(
            3,
            name=name,
            worker_id=key,
            host=host,
            children=[
                WorkerSpec(2, name="chip", device_id=device),
                WorkerSpec(kind="sub", name="cpu"),
                WorkerSpec(2, name="peer_chip", device_id=device + 1, host=peer, worker_id=0),
                WorkerSpec(kind="sub", name="peer_cpu", host=peer, worker_id=0),
            ],
        )

    pod = WorkerSpec(
        4,
        name="pod",
        host=a,
        children=[
            stage("prefill", 25, a, b, 0),
            WorkerSpec(kind="sub", name="notify"),
            stage("decode", 7, b, a, 2),
            WorkerSpec(kind="sub", name="peer_notify", host=b),
        ],
    )
    site = WorkerSpec(6, host=a, children=[WorkerSpec(5, children=[pod])]).resolve()
    tree = site.workers[0]["pod"]
    assert [node.worker_id for node in tree.workers] == [25, 7]
    assert [node.worker_id for node in tree.subworkers] == [0, 1]
    assert tree["notify"].level == tree["decode"].level == 3
    decode = tree["decode"]
    assert [node.worker_id for node in decode.children] == [1, 1, 0, 0]
    assert [node.host for node in decode.children] == [b, b, a, a]
    assert decode["cpu"].level == decode["chip"].level == 2
    assert [node.global_device_rank for node in decode.children] == [1, None, 0, None]
    assert [chip.global_device_rank for chip in tree["prefill"].workers] == [3, 2]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"level": 7}, "level"),
        ({"level": 2.0, "device_id": 0}, "level"),
        ({"level": 2}, "device_id"),
        ({"level": 2, "device_id": -1}, "device_id"),
        ({"level": 2, "device_id": 0, "children": [WorkerSpec(kind="sub")]}, "children"),
        ({"level": 3, "device_id": 1}, "device_id"),
        ({"level": 3, "kind": "chip"}, "kind"),
        ({"kind": "sub", "level": 2}, "level"),
        ({"kind": "sub", "device_id": 1}, "device_id"),
        ({"kind": "sub", "children": [WorkerSpec(kind="sub")]}, "children"),
        ({"level": 4, "worker_id": False}, "worker_id"),
        ({"level": 4, "name": "  "}, "name"),
        ({"level": 4, "host": "0.0.0.0"}, "host"),
        ({"level": 4, "host": 1}, "host"),
        ({"level": 4, "host": "192.0.2.01"}, "host"),
    ],
)
def test_reject_invalid_node(options, message):
    with pytest.raises(ValueError, match=message):
        WorkerSpec(**options)


def test_validate_parent_child_relationships():
    chip = WorkerSpec(2, device_id=0, name="first")
    cpu = WorkerSpec(kind="sub", worker_id=7)
    with pytest.raises(ValueError, match="level"):
        WorkerSpec(4, children=[chip])
    with pytest.raises(ValueError, match="name"):
        WorkerSpec(3, children=[chip, WorkerSpec(kind="sub", name="first")])
    with pytest.raises(ValueError, match="worker_id"):
        WorkerSpec(3, children=[cpu, cpu])
    with pytest.raises(TypeError, match="children"):
        WorkerSpec(3, children={chip, cpu})  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="WorkerSpec"):
        WorkerSpec(3, children=[object()])  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="root"):
        cpu.resolve()
    with pytest.raises(ValueError, match="worker_id"):
        WorkerSpec(3, worker_id=42, children=[chip]).resolve()


def test_device_ownership_is_unique_across_subtrees():
    chip = WorkerSpec(2, device_id=5)
    remote = WorkerSpec(3, host="192.0.2.20", children=[chip])
    other = WorkerSpec(3, children=[WorkerSpec(2, host="192.0.2.20", device_id=5)])
    with pytest.raises(ValueError, match="device 5 on 192.0.2.20"):
        WorkerSpec(4, host="192.0.2.10", children=[remote, other]).resolve()


def test_reject_noncanonical_host_even_with_a_permissive_ipv4_parser(monkeypatch):
    # Python 3.9.0–3.9.4 accepts leading zeros in IPv4 octets.
    monkeypatch.setattr("simpler.worker_spec.IPv4Address", lambda _: IPv4Address("192.0.2.1"))
    with pytest.raises(ValueError, match="host"):
        WorkerSpec(2, host="192.0.2.01", device_id=0)


def test_native_local_ipv4_addresses():
    addresses = _local_ipv4_addresses()
    assert "127.0.0.1" in addresses
    assert all(str(IPv4Address(ip)) == ip for ip in addresses)


def test_omitted_root_host_uses_routes_to_nested_nodes(monkeypatch):
    home, peer, alias = "192.0.2.10", "192.0.2.20", "192.0.2.11"
    children = [WorkerSpec(kind="sub", host=alias), WorkerSpec(kind="sub", host=peer)]
    spec = WorkerSpec(4, children=[WorkerSpec(3, children=children)])
    probe = Mock()
    monkeypatch.setattr(socket, "socket", lambda *_: nullcontext(probe))
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [home, alias])
    probe.getsockname.return_value = (home, 0)
    tree = spec.resolve()
    assert tree.host == home
    assert [c.host for c in tree.workers[0].subworkers] == [alias, peer]

    probe.connect.assert_called_once_with((peer, 9))
    with pytest.raises(ValueError, match="one IP address per physical host"):
        Worker(spec)

    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub", host=ip) for ip in (peer, "192.0.2.30")])
    probe.getsockname.side_effect = [(home, 0), (alias, 0)]
    with pytest.raises(ValueError, match="different local addresses"):
        spec.resolve()


def test_omitted_root_uses_the_only_declared_local_address(monkeypatch):
    home, alias = "192.0.2.10", "192.0.2.11"
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [home, alias])
    local = WorkerSpec(kind="sub", host=home)
    plan, mode = _worker_tree.resolve_launch_plan(WorkerSpec(3, children=[local]), {"transport": "mailbox"})
    assert mode == "local"
    assert plan.topology.subworkers[0].host == plan.topology.host == home

    spec = WorkerSpec(3, children=[local, WorkerSpec(kind="sub", host=alias)])
    with pytest.raises(ValueError, match="one IP address per physical host"):
        Worker(spec)


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("alias", ["192.0.2.11", "127.0.0.1"])
def test_explicit_root_rejects_multiple_local_addresses_only_at_launch(monkeypatch, device, alias):
    home = "192.0.2.10"
    local = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    other = WorkerSpec(3, host=alias, children=[WorkerSpec(2, device_id=device)])
    spec = WorkerSpec(4, host=home, children=[local, other])
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [home, alias])
    probe = Mock()
    probe.getsockname.return_value = (home, 0)
    monkeypatch.setattr(socket, "socket", lambda *_: nullcontext(probe))
    assert spec.resolve().workers[1].host == alias
    probe.connect.assert_not_called()

    with pytest.raises(ValueError, match="one IP address per physical host") as error:
        Worker(spec, transport="mailbox")
    assert home in str(error.value) and alias in str(error.value)


def test_secondary_address_can_be_the_only_address_of_the_host(monkeypatch):
    home, alias = "192.0.2.10", "192.0.2.11"
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [home, alias])
    probe = Mock()
    probe.getsockname.return_value = (home, 0)
    monkeypatch.setattr(socket, "socket", lambda *_: nullcontext(probe))
    spec = WorkerSpec(3, host=alias, children=[WorkerSpec(kind="sub")])
    with Worker(spec, transport="mailbox") as worker:
        assert worker.topology.subworkers[0].host == alias
    probe.connect.assert_not_called()


def test_explicit_root_checks_devices_per_host(monkeypatch):
    home, peer = "192.0.2.10", "192.0.2.20"
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [home, "192.0.2.11"])
    probe = Mock()
    probe.getsockname.return_value = (home, 0)
    monkeypatch.setattr(socket, "socket", lambda *_: nullcontext(probe))

    def pod(host, device):
        local = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
        other = WorkerSpec(3, host=host, children=[WorkerSpec(2, device_id=device)])
        return WorkerSpec(4, host=home, children=[local, other])

    with pytest.raises(ValueError, match="multiple L2 owners for device 0"):
        _worker_tree.resolve_launch_plan(pod(home, 0), {})

    plan, mode = _worker_tree.resolve_launch_plan(pod(None, 1), {"transport": "mailbox"})
    assert mode == "local"
    assert plan.topology.workers[1].workers[0].host == home
    plan, mode = _worker_tree.resolve_launch_plan(pod(peer, 0), {})
    assert mode == "mpi"
    assert plan.topology.workers[1].workers[0].host == peer
    probe.connect.assert_not_called()


def test_reusable_declarations_are_independent_of_the_parent():
    children = [WorkerSpec(kind="sub", name="io")]
    pool = WorkerSpec(3, name="pool", children=children)
    children.clear()
    site = WorkerSpec(4, host="192.0.2.10", children=[pool]).resolve()
    standalone = pool.resolve()
    assert pool.worker_id is None and pool.children[0].level is None
    assert standalone["io"] is standalone.subworkers[0]
    assert standalone["io"].host == "127.0.0.1"
    assert site["pool"]["io"].host == site.host
    assert standalone["io"] != pool.resolve()["io"]
    assert str(standalone).splitlines() == ["pool L3 @ 127.0.0.1", "`-- io SUB L2 id=0 @ 127.0.0.1"]
    with pytest.raises(FrozenInstanceError):
        pool.host = "192.0.2.10"
    with pytest.raises(KeyError):
        site["io"]


def test_each_resolution_shares_one_root_configuration():
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=1), WorkerSpec(kind="sub")])
    settings = {"platform": "a5sim", "runtime": "host_build_graph"}
    pod = _worker_tree.WorkerPlan.resolve(WorkerSpec(4, children=[stage]), settings)
    settings["platform"] = "a2a3sim"
    standalone = _worker_tree.WorkerPlan.resolve(stage, settings)
    nested = pod.children[0]
    assert nested.topology is pod.topology.workers[0]
    assert nested.settings is pod.settings
    assert all(node.settings is pod.settings for node in nested.children)
    assert nested.settings["platform"] == "a5sim"
    assert standalone.settings["platform"] == "a2a3sim"


def test_root_settings_snapshot_owns_startup_artifacts():
    artifact = StartupArtifactSpec("bundle.tar.gz", "0" * 64, "bundle")
    artifacts = [artifact]
    spec = WorkerSpec(4, children=[WorkerSpec(3, children=[WorkerSpec(kind="sub")])])
    plan = _worker_tree.WorkerPlan.resolve(spec, {"startup_artifacts": artifacts})
    artifacts.clear()

    assert plan.settings["startup_artifacts"] == (artifact,)
    assert plan.children[0].settings is plan.settings


def test_nested_root_settings_are_read_only_and_independent_of_the_caller():
    heaps = [1024, 2048]
    capacities = {"ring_heap": heaps}
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    plan = _worker_tree.WorkerPlan.resolve(spec, {"runtime_env": capacities})
    heaps.clear()
    capacities.clear()

    snapshot = plan.children[0].settings["runtime_env"]
    assert snapshot == {"ring_heap": (1024, 2048)}
    with pytest.raises(TypeError):
        snapshot["ring_heap"] = ()  # pyright: ignore[reportIndexIssue]


def test_root_settings_reject_unsupported_mutable_values():
    spec = WorkerSpec(2, device_id=0)
    with pytest.raises(TypeError, match="bytearray"):
        _worker_tree.WorkerPlan.resolve(spec, {"custom": bytearray(1)})
