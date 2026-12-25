# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import base64
import copy
import ctypes
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest
import simpler.mpi_direct_runtime as runtime_mod
import simpler.mpi_direct_supervisor as supervisor_mod
from simpler import WorkerSpec, remote_l3_session
from simpler import mpi_direct_protocol as protocol_mod
from simpler import mpi_direct_worker_launch as worker_launch_mod
from simpler import remote_l3_protocol as wire
from simpler.mpi_direct_cleanup import MpiDirectCleanupLedger, MpiDirectCleanupReport
from simpler.mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV, MpiDirectTag
from simpler.mpi_direct_runtime import _pre_mpi_gate
from simpler.mpi_direct_supervisor import (
    _EXPORTED_ENV_VARS,
    _build_command,
    _family_launcher_args,
    _gate_send,
    _host_slots,
    _mpi_vendor_family,
    _startup_gate,
)
from simpler.mpi_direct_topology import (
    MpiDirectTopology,
    build_l4_mpi_topology,
    expand_l4_mpi_topology,
    load_runtime_manifest_data,
)
from simpler.mpi_direct_worker_launch import _timed_mpi_call
from simpler.orchestrator import Orchestrator
from simpler.task_interface import (
    AddressSpace,
    ChipCallable,
    CommBufferSpec,
    DataType,
    RemoteAddressSpace,
    RemoteTensorRef,
    RuntimeEnv,
    TaskArgs,
    TaskCompletion,
    TensorArgType,
)
from simpler.worker import RemoteCallable, Worker, _Lifecycle

from examples.workers.l4.direct_mpi_tasks.main import task_args, transfer


def _topology_dict(*, second_host: str = "host-a") -> dict:
    return {
        "controller_rank": 0,
        "controller_host": "host-a",
        "startup_timeout_s": 10,
        "session_timeout_s": 5,
        "heartbeat_interval_s": 1,
        "launcher_args": [],
        "executor_ranks": [
            {
                "rank": 1,
                "worker_id": 0,
                "host": "host-a",
                "platform": "a2a3sim",
                "device_ids": [0],
                "comm_profile": "sim",
            },
            {
                "rank": 2,
                "worker_id": 1,
                "host": second_host,
                "platform": "a2a3sim",
                "device_ids": [1],
                "comm_profile": "sim",
            },
        ],
    }


@pytest.mark.parametrize("launcher", ["mpirun", "mpiexec"])
def test_mpi_prerequisites_require_mpirun_on_path(launcher, monkeypatch, require_mpi):
    require_mpi.cache_clear()
    try:
        monkeypatch.setattr("shutil.which", lambda name: f"/mpi/{name}" if name == launcher else None)
        mpi = SimpleNamespace(get_vendor=lambda: ("MPICH", (4, 3, 2)))
        monkeypatch.setattr(runtime_mod, "_import_mpi", lambda: mpi)
        monkeypatch.setattr(supervisor_mod, "_detect_launcher_family", lambda _: "mpich")

        if launcher == "mpiexec":
            for default_mpich in (False, True):
                with pytest.raises(pytest.skip.Exception, match="requires mpirun on PATH"):
                    require_mpi(default_mpich=default_mpich)
        else:
            assert require_mpi() == "/mpi/mpirun"
            with monkeypatch.context() as linux:
                linux.setattr(sys, "platform", "linux")
                assert require_mpi(default_mpich=True) == "/mpi/mpirun"
    finally:
        require_mpi.cache_clear()


@pytest.mark.parametrize(
    ("model", "family", "probe_rc", "outcome"),
    [
        ("Ascend910B4-1", "Ascend910B", 0, "skip"),
        ("Ascend910B2C", "Ascend910B", 0, "skip"),
        ("Ascend910_9392", "Ascend910_93", 0, "pass"),
        ("Ascend910B2Z", None, 0, "No CANN platform configuration"),
        ("Ascend910B2C", "", 0, "Unrecognized Short_SoC_version"),
        ("Ascend910B2C", "unknown", 0, "Unrecognized Short_SoC_version"),
        ("Ascend910_9392", None, 1, "SoC probe failed"),
    ],
)
def test_fabric_classifies_allocated_soc(tmp_path, monkeypatch, model, family, probe_rc, outcome):
    from simpler_setup import a3_fabric, hardware  # noqa: PLC0415

    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    # Exercise both CANN layouts and prefer the process architecture.
    arch_dir = "aarch64-linux" if model == "Ascend910B4-1" else "x86_64-linux"
    monkeypatch.setattr(a3_fabric.host_platform, "machine", lambda: arch_dir.removesuffix("-linux"))
    configs = tmp_path / arch_dir / "data" / "platform_config"
    configs.mkdir(parents=True)
    if family is not None:
        (configs / f"{model}.ini").write_text(f"Short_SoC_version={family}\n", encoding="utf-8")
    probe = Mock(return_value=SimpleNamespace(returncode=probe_rc, stdout=json.dumps(model), stderr="ACL failure"))
    monkeypatch.setattr(a3_fabric, "subprocess", SimpleNamespace(run=probe))
    if outcome in ("pass", "skip"):
        reason = hardware.unsupported_reason("a3_fabric", "a2a3", [4, 5])
        assert reason == (hardware.REQUIREMENTS["a3_fabric"].reason if outcome == "skip" else None)
    else:
        with pytest.raises(RuntimeError, match=outcome):
            hardware.unsupported_reason("a3_fabric", "a2a3", [4, 5])
    assert probe.call_args_list == [
        call(
            [sys.executable, "-c", a3_fabric._DEVICE_SOC_PROBE, device],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        for device in (["4", "5"] if outcome in ("pass", "skip") else ["4"])
    ]


@pytest.mark.parametrize(
    ("platform", "runtime", "profile"),
    [
        ("a2a3", "tensormap_and_ringbuffer", "a3-fabric-v1"),
        ("a2a3sim", "tensormap_and_ringbuffer", "sim"),
        ("a2a3sim", "host_build_graph", "sim"),
        ("a5", "tensormap_and_ringbuffer", "a5-fabric-v1"),
        ("a5sim", "tensormap_and_ringbuffer", "sim"),
        ("a5", "host_build_graph", "a5-fabric-v1"),
        ("a5sim", "host_build_graph", "sim"),
    ],
)
def test_l4_deployment_declares_callable_targets_before_init(platform, runtime, profile):
    declaration = {
        "controller_host": "192.0.2.10",
        "children": [
            {"host": "192.0.2.20", "device_ids": [4], "platform": platform, "runtime": runtime},
            {"host": "192.0.2.10", "device_ids": [4], "platform": platform, "runtime": runtime},
        ],
    }
    with Worker(level=4, deployment=declaration) as worker:
        launch = worker._owned_mpi_launch
        assert launch is not None
        if platform in ("a5", "a5sim"):
            assert launch.topology.controller_platform == platform
        children = launch.topology.children_of(0)
        assert [(spec.worker_id, spec.host) for spec in children] == [(0, "192.0.2.20"), (1, "192.0.2.10")]
        for child in children:
            (chip,) = launch.topology.children_of(child.rank)
            assert chip.level == 2 and chip.host == child.host and chip.device_ids == (4,)
            assert child.platform == chip.platform == platform
            assert child.runtime == chip.runtime == runtime
            assert child.comm_profile == chip.comm_profile == profile
            assert not runtime_mod._supports_l2_staging(launch.topology, child)
            assert runtime_mod._supports_l2_staging(launch.topology, chip) == (platform in ("a2a3", "a2a3sim"))
        declaration["children"].clear()
        worker.register(ChipCallable.build(signature=[], func_name="dispatch", binary=b"\0", children=[]))
        worker.register(RemoteCallable("app:dispatch"), workers=[0, 1])
        with pytest.raises(ValueError, match="workers must name"):
            worker.register(RemoteCallable("app:dispatch"), workers=[2])
        with pytest.raises(ValueError, match="already declares"):
            worker.add_worker(Worker(level=3))


@pytest.mark.parametrize(
    ("children", "message"),
    [
        ([], "non-empty"),
        ([{"host": "192.0.2.10", "device_ids": []}], "non-empty"),
        (
            [{"host": "192.0.2.10", "device_ids": [4]}, {"host": "192.0.2.10", "device_ids": [4]}],
            "multiple L2 owners",
        ),
    ],
)
def test_l4_deployment_rejects_invalid_placements(children, message):
    with pytest.raises(ValueError, match=message):
        Worker(level=4, deployment={"controller_host": "192.0.2.10", "children": children})


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
def test_l4_mpi_places_l2_children_across_hosts(platform):
    local, remote = "192.0.2.10", "192.0.2.20"
    deployment = {
        "controller_host": local,
        "children": [{"device_ids": [4, 4], "device_ips": [remote, None]}],
    }
    with Worker(level=4, platform=platform, deployment=deployment) as worker:
        assert worker._owned_mpi_launch is not None
        topology = worker._owned_mpi_launch.topology
        (node,) = topology.children_of(0)
        assert node.host == local and node.platform == platform
        chips = topology.children_of(node.rank)
        assert [(chip.worker_id, chip.host, chip.device_ids) for chip in chips] == [(0, remote, (4,)), (1, local, (4,))]
        profile = "a5-fabric-v1" if platform == "a5" else "sim"
        assert all(chip.platform == platform and chip.comm_profile == profile for chip in chips)


@pytest.mark.parametrize(
    ("parent", "children", "message"),
    [
        ("a5", [{"device_ids": [0], "runtime": "invalid"}], "runtime"),
        ("a5sim", [{"device_ids": [0], "runtime": "invalid"}], "runtime"),
        ("a5", [{"device_ids": [0], "platform": "a2a3"}], "platform"),
        ("a5", [{"device_ids": [0]}, {"role": "subworker", "platform": "a2a3"}], "platform"),
        (None, [{"device_ids": [0], "platform": "a5"}, {"device_ids": [1]}], "platform"),
        (None, [{"device_ids": [0]}, {"device_ids": [1], "platform": "a5"}], "platform"),
        (None, [{"device_ids": [0], "platform": "a5"}, {"device_ids": [1], "platform": "a5sim"}], "platform"),
    ],
)
def test_l4_mpi_rejects_unsupported_a5_placements(parent, children, message):
    with pytest.raises(ValueError, match=message):
        Worker(level=4, platform=parent, deployment={"children": children})


@pytest.mark.parametrize("parent", ["a5", None])
def test_l4_mpi_rejects_unsupported_a5_controller_runtime(parent):
    deployment = {"children": [{"device_ids": [0], "platform": "a5"}]}
    with pytest.raises(ValueError, match="runtime"):
        Worker(level=4, platform=parent, deployment=deployment, runtime="invalid")


def test_direct_mpi_profiles_without_native_extension():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['_task_interface'] = None; "
            "from simpler.mpi_direct_topology import direct_mpi_comm_profile; "
            "assert direct_mpi_comm_profile('a5') == 'a5-fabric-v1'",
        ],
        check=True,
    )


@pytest.mark.parametrize("platform, profile", [("a5", "a5-fabric-v1"), ("a5sim", "sim")])
@pytest.mark.parametrize("placement", ["l3", "l4", "inferred", "spec"])
def test_a5_direct_mpi_comm_profile_before_init(platform, profile, placement):
    options: dict[str, Any]
    if placement == "l3":
        options = dict(level=3, platform=platform, device_ids=[0], l2_transport="mpi")
    elif placement == "spec":
        spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
        options = dict(spec=spec, platform=platform, transport="mpi")
    else:
        child: dict[str, Any] = {"device_ids": [0]}
        options = dict(level=4, deployment={"children": [child]})
        if placement == "inferred":
            child["platform"] = platform
        else:
            options["platform"] = platform

    for explicit in ({}, {"comm_profile": profile}):
        with Worker(**options, **explicit) as worker:
            (child_spec,) = worker._mpi_direct_worker_specs
            assert child_spec.comm_profile == profile
    for invalid in ("sim" if platform == "a5" else "a5-fabric-v1", "a3-fabric-v1", "unknown"):
        with pytest.raises(ValueError, match="comm_profile"):
            Worker(**options, comm_profile=invalid)


_RANK_ENV_NAMES = ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "MV2_COMM_WORLD_RANK", "SLURM_PROCID")


@pytest.mark.parametrize("rank_name", _RANK_ENV_NAMES[:-1])
@pytest.mark.parametrize("slurm_rank", ["0", "not-a-rank"])
def test_launcher_rank_ignores_inherited_slurm_when_mpi_rank_exists(monkeypatch, rank_name, slurm_rank):
    for name in _RANK_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rank_name, "2")
    monkeypatch.setenv("SLURM_PROCID", slurm_rank)
    assert runtime_mod._launcher_rank() == 2


def test_launcher_rank_fallback_and_native_disagreement(monkeypatch):
    for name in _RANK_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="MPI launcher did not provide") as missing:
        runtime_mod._launcher_rank()
    assert all(name in str(missing.value) for name in _RANK_ENV_NAMES)
    monkeypatch.setenv("SLURM_PROCID", "3")
    assert runtime_mod._launcher_rank() == 3
    monkeypatch.setenv("PMI_RANK", "2")
    monkeypatch.setenv("PMIX_RANK", "1")
    with pytest.raises(RuntimeError, match="rank variables disagree"):
        runtime_mod._launcher_rank()


def _add_interface(sys_class: Path, name: str, state: str = "up"):
    interface = sys_class / "net" / name
    interface.mkdir(parents=True)
    (interface / "operstate").write_text(state + "\n")


def _check_mpi_init_devices(expected: str | None, platform: str = "a5"):
    configured = os.environ.get("UCX_NET_DEVICES")

    def init_thread(*, required):
        assert os.environ.get("UCX_NET_DEVICES") == expected
        return required

    mpi = Mock(THREAD_SERIALIZED=2, Init_thread=init_thread)
    mpi.Is_initialized.return_value = False
    mpi.COMM_WORLD.Get_rank.return_value = 0
    mpi.COMM_WORLD.Get_size.return_value = 1
    runtime_mod._init_mpi(mpi, 0, 1, platform=platform)
    assert os.environ.get("UCX_NET_DEVICES") == configured


@pytest.mark.parametrize(
    ("platform", "configured", "has_ipourma", "expected"),
    [
        ("a5", None, True, "eth2,lo,mlx5_0:1,wt0"),
        ("a5sim", None, True, "eth2,lo,mlx5_0:1,wt0"),
        ("a5", "ipourma0", True, "ipourma0"),
        ("a5", "all", True, "all"),
        ("a5", None, False, None),
        ("a2a3", None, True, None),
    ],
)
def test_mpi_init_selects_local_ucx_devices(monkeypatch, tmp_path, platform, configured, has_ipourma, expected):
    monkeypatch.setattr(runtime_mod, "_SYS_CLASS", tmp_path)
    interfaces = {"lo": "unknown", "eth2": "up", "eth3": "down", "wt0": "unknown"}
    if has_ipourma:
        interfaces.update(ipourma0="unknown", ipourma9="up")
    for name, state in interfaces.items():
        _add_interface(tmp_path, name, state)
    (tmp_path / "infiniband/mlx5_0/ports/1").mkdir(parents=True)
    if configured is None:
        monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    else:
        monkeypatch.setenv("UCX_NET_DEVICES", configured)

    _check_mpi_init_devices(expected, platform)


@pytest.fixture
def a5_sys_class(monkeypatch, tmp_path):
    monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    monkeypatch.setattr(runtime_mod, "_SYS_CLASS", tmp_path)
    _add_interface(tmp_path, "ipourma0")
    return tmp_path


@pytest.mark.parametrize("incomplete", ["net/eth2", "infiniband/mlx5_0"])
def test_mpi_init_keeps_ucx_discovery_for_incomplete_sysfs(a5_sys_class, incomplete):
    _add_interface(a5_sys_class, "lo", "unknown")
    (a5_sys_class / incomplete).mkdir(parents=True)
    _check_mpi_init_devices(None)


def test_mpi_init_ignores_net_class_attributes_for_ucx(a5_sys_class):
    _add_interface(a5_sys_class, "lo", "unknown")
    _add_interface(a5_sys_class / "devices", "bond0")
    net = a5_sys_class / "net"
    (net / "bond0").symlink_to(a5_sys_class / "devices/net/bond0", target_is_directory=True)
    (net / "bonding_masters").write_text("bond0\n")
    _check_mpi_init_devices("bond0,lo")


def test_mpi_init_keeps_ucx_discovery_for_dangling_interface(a5_sys_class):
    _add_interface(a5_sys_class, "lo", "unknown")
    (a5_sys_class / "net/eth2").symlink_to(a5_sys_class / "devices/net/eth2", target_is_directory=True)
    _check_mpi_init_devices(None)


@pytest.mark.parametrize("name", ["eth,backup", "all"])
def test_mpi_init_keeps_ucx_discovery_for_special_names(a5_sys_class, name):
    _add_interface(a5_sys_class, name)
    _check_mpi_init_devices(None)


def test_mpi_init_keeps_ucx_discovery_without_remaining_devices(a5_sys_class):
    _add_interface(a5_sys_class, "eth0", "down")
    _check_mpi_init_devices(None)


@pytest.mark.parametrize("ports", [1, 2])
def test_mpi_init_counts_rdma_ports_towards_ucx_device_limit(a5_sys_class, ports):
    names = [f"eth{i:02}" for i in range(63)]
    for name in names:
        _add_interface(a5_sys_class, name)
    for port in range(1, ports + 1):
        (a5_sys_class / f"infiniband/mlx5_0/ports/{port}").mkdir(parents=True)
    _check_mpi_init_devices(",".join([*names, "mlx5_0:1"]) if ports == 1 else None)


def test_mpi_init_discovers_ucx_devices_per_host(a5_sys_class, monkeypatch):
    _add_interface(a5_sys_class, "eth0")
    _check_mpi_init_devices("eth0")

    remote = a5_sys_class / "remote"
    _add_interface(remote, "ipourma0")
    _add_interface(remote, "eth2")
    monkeypatch.setattr(runtime_mod, "_SYS_CLASS", remote)
    _check_mpi_init_devices("eth2")


def test_failed_mpi_init_does_not_export_controller_devices(a5_sys_class, monkeypatch):
    _add_interface(a5_sys_class, "eth1")

    def init_thread(*, required):
        assert os.environ.get("UCX_NET_DEVICES") == "eth1"
        raise RuntimeError("MPI init failed")

    mpi = Mock(Init_thread=init_thread)
    mpi.Is_initialized.return_value = False
    monkeypatch.setattr(worker_launch_mod, "_mpi", None)
    with pytest.raises(RuntimeError, match="MPI init failed"):
        worker_launch_mod._init_singleton_mpi(mpi, "a5")
    assert "UCX_NET_DEVICES" not in os.environ


def test_topology_requires_dense_rank_and_worker_mapping():
    data = _topology_dict()
    data["executor_ranks"][1]["worker_id"] = 4
    with pytest.raises(ValueError, match="worker_ids must be dense"):
        MpiDirectTopology.from_dict(data)

    data = _topology_dict()
    data["executor_ranks"] = list(reversed(data["executor_ranks"]))
    with pytest.raises(ValueError, match="ranks must be dense and ordered"):
        MpiDirectTopology.from_dict(data)


def test_topology_requires_next_level_ids_before_subworkers():
    data = _topology_dict()
    data.update(controller_level=3, controller_platform="a2a3sim")
    local, _ = data["executor_ranks"]
    data["executor_ranks"] = [
        {**local, "level": 0, "worker_id": 1, "device_ids": [], "platform": "cpu", "runtime": "python"},
        {**local, "rank": 2, "level": 2, "worker_id": 0},
    ]
    topology = MpiDirectTopology.from_dict(data)
    assert [(spec.rank, spec.worker_id, spec.level) for spec in topology.children_of(0)] == [(2, 0, 2), (1, 1, 0)]

    data["executor_ranks"][0]["worker_id"] = 0
    data["executor_ranks"][1]["worker_id"] = 1
    with pytest.raises(ValueError, match="NEXT_LEVEL worker_ids must precede CPU SubWorkers"):
        MpiDirectTopology.from_dict(data)


@pytest.mark.parametrize("controller_subworkers", [None, 0, 1])
def test_l4_expansion_keeps_cpu_only_child_workers_in_mpi(controller_subworkers):
    data = _topology_dict()
    data["controller_host"] = "host-a"
    child = data["executor_ranks"][0]
    child.update(device_ids=[], num_sub_workers=1)
    data["executor_ranks"] = [child]
    if controller_subworkers is not None:
        data["num_sub_workers"] = controller_subworkers

    expanded, rank_map = expand_l4_mpi_topology(data)
    topology = MpiDirectTopology.from_dict(expanded)
    parent = topology.executor_for_rank(rank_map[child["rank"]])
    assert parent.num_sub_workers == 0
    assert [(spec.worker_id, spec.role, spec.host) for spec in topology.children_of(parent.rank)] == [
        (0, "SUB", "host-a")
    ]
    assert [spec.role for spec in topology.children_of(0)] == ["L3"] + ["SUB"] * (controller_subworkers or 0)


def test_cpu_only_l3_rejects_subworker_count_alongside_expanded_subworker_ranks():
    data = _topology_dict()
    parent = data["executor_ranks"][0]
    parent.update(device_ids=[], subworker_ids=[0], subworker_ips=["192.0.2.20"])
    data["executor_ranks"] = [parent]
    expanded, _ = expand_l4_mpi_topology(data)
    topology = MpiDirectTopology.from_dict(expanded)
    assert [child.subworker_id for child in topology.children_of(1)] == [0]

    expanded["executor_ranks"][0]["num_sub_workers"] = 2
    with pytest.raises(ValueError, match="num_sub_workers"):
        MpiDirectTopology.from_dict(expanded)


def test_standalone_l3_keeps_all_l2_placements_in_mpi():
    from simpler.mpi_direct_topology import build_l3_mpi_topology  # noqa: PLC0415

    for local, remote, hosts in (
        ((4, 5), [], ("127.0.0.1", "127.0.0.1")),
        ((), [("192.0.2.2", (4, 5))], ("192.0.2.2", "192.0.2.2")),
        ((4,), [("192.0.2.2", (4,))], ("192.0.2.1", "192.0.2.2")),
        ((), [("192.0.2.2", (4,)), ("192.0.2.3", (4,))], ("192.0.2.2", "192.0.2.3")),
    ):
        l3_host = "192.0.2.1" if remote else "127.0.0.1"
        placement = [(l3_host, device) for device in local]
        placement.extend((host, device) for host, devices in remote for device in devices)
        data = build_l3_mpi_topology(l3_host, placement, platform="a2a3sim", comm_profile="sim")
        topology = MpiDirectTopology.from_dict(data)
        assert [(spec.rank, spec.worker_id, spec.level) for spec in topology.executors] == [(1, 0, 2), (2, 1, 2)]
        assert tuple(spec.host for spec in topology.executors) == hosts
        assert load_runtime_manifest_data(topology.runtime_manifest(27)) == (topology, 27)


@pytest.mark.parametrize("platform", ["a2a3", "a5", "a5sim"])
def test_subworker_rank_follows_its_parent_without_renumbering_devices(platform):
    topology = build_l4_mpi_topology(
        {
            "controller_host": "192.0.2.1",
            "children": [
                {
                    "host": "192.0.2.2",
                    "platform": platform,
                    "device_ids": [5, 4],
                    "device_ips": [None, "192.0.2.1"],
                    "num_sub_workers": 1,
                }
            ],
        },
        num_sub_workers=1,
    )
    parsed = MpiDirectTopology.from_dict(topology)
    child, root_cpu = parsed.children_of(0)
    assert parsed.controller_platform == root_cpu.platform == platform
    assert (root_cpu.role, root_cpu.host) == ("SUB", "192.0.2.1")
    assert parsed.device_members(child) == ((5, "192.0.2.2", 0), (4, "192.0.2.1", 1))
    # Locality is relative to the nested L3, even when the second L2 is on the L4 host.
    assert [parsed.supports_host_map(spec) for spec in parsed.children_of(child.rank)] == [
        platform in ("a2a3", "a5"),
        False,
        False,
    ]
    assert not parsed.supports_host_map(replace(parsed.children_of(child.rank)[0], runtime="host_build_graph"))
    nested_cpu = parsed.children_of(child.rank)[2]
    assert nested_cpu.platform == platform
    assert (nested_cpu.role, nested_cpu.host) == ("SUB", child.host)


def test_nested_subworker_placement_is_relative_to_l3_and_preserves_child_ids():
    root, peer = "192.0.2.1", "192.0.2.2"
    data = build_l4_mpi_topology(
        {
            "controller_host": root,
            "children": [
                {
                    "host": peer,
                    "device_ids": [4],
                    "subworker_ids": [15, 0, 8],
                    "subworker_ips": [None, root, "127.0.0.1"],
                },
                {"subworker_ids": [15], "subworker_ips": [peer]},
            ],
        },
        platform="a2a3sim",
    )
    topology = MpiDirectTopology.from_dict(data)
    first, second = topology.children_of(0)
    assert [s.subworker_id for s in topology.children_of(first.rank)] == [None, 15, 0, 8]
    assert [s.subworker_id for s in topology.children_of(second.rank)] == [15]
    assert [(s.worker_id, s.role, s.host) for s in topology.children_of(first.rank)] == [
        (0, "L2", peer),
        (1, "SUB", peer),
        (2, "SUB", root),
        (3, "SUB", peer),
    ]
    assert [(s.worker_id, s.host) for s in topology.children_of(second.rank)] == [(0, peer)]
    assert topology.hosts == (root,) * 3 + (peer,) * 5
    assert load_runtime_manifest_data(topology.runtime_manifest(27)) == (topology, 27)


def test_l4_topology_resolves_nested_l2_by_parent_instead_of_host():
    data = _topology_dict(second_host="host-b")
    local, peer = data["executor_ranks"]
    data["executor_ranks"] = [
        {**local, "device_ids": []},
        {**local, "rank": 2, "level": 2, "parent_rank": 3, "device_ids": [0]},
        {**peer, "rank": 3, "device_ids": []},
        {**peer, "rank": 4, "worker_id": 0, "level": 2, "parent_rank": 1, "device_ids": [0]},
    ]
    topology = MpiDirectTopology.from_dict(data)
    assert [spec.rank for spec in topology.children_of(0)] == [1, 3]
    assert [(spec.rank, spec.worker_id) for spec in topology.children_of(1)] == [(4, 0)]
    assert [(spec.rank, spec.worker_id) for spec in topology.children_of(3)] == [(2, 0)]
    data["executor_ranks"][2]["device_ids"] = [1]
    with pytest.raises(ValueError, match="declare all devices as L2 ranks"):
        MpiDirectTopology.from_dict(data)


def test_l4_expansion_preserves_ordered_device_placements_and_bootstrap_rank_mapping():
    data = _topology_dict(second_host="192.0.2.20")
    data["controller_host"] = data["executor_ranks"][0]["host"] = "192.0.2.10"
    data["executor_ranks"][0].update(
        device_ids=[0, 0, 1], device_ips=[None, "192.0.2.20", None], global_device_ranks=[4, 6, 5]
    )
    expanded, rank_map = expand_l4_mpi_topology(data)
    topology = MpiDirectTopology.from_dict(expanded)
    assert rank_map == {0: 0, 1: 1, 2: 5}
    assert [(s.rank, s.worker_id) for s in topology.children_of(0)] == [(1, 0), (5, 1)]
    assert [(s.host, s.device_ids, s.global_device_ranks) for s in topology.children_of(1)] == [
        ("192.0.2.10", (0,), (4,)),
        ("192.0.2.20", (0,), (6,)),
        ("192.0.2.10", (1,), (5,)),
    ]
    assert expand_l4_mpi_topology(expanded)[0] == expanded


@pytest.mark.parametrize("field", ["device_ips", "subworker_ips", "subworker_ids"])
@pytest.mark.parametrize("ips", [None, ["192.0.2.20"]])
def test_explicit_l2_rank_rejects_placement_lists(field, ips):
    expanded, _ = expand_l4_mpi_topology(_topology_dict())
    l2 = next(spec for spec in expanded["executor_ranks"] if spec["level"] == 2)
    l2[field] = ips

    with pytest.raises(ValueError, match=rf"rank {l2['rank']}.*{field}.*Use host"):
        MpiDirectTopology.from_dict(expanded)


def test_fabric_ranks_distinguish_same_device_id_on_two_hosts():
    topology = MpiDirectTopology.from_dict(
        {
            "controller_level": 3,
            "controller_host": "host-a",
            "controller_platform": "a2a3",
            "controller_comm_profile": "a3-fabric-v1",
            "executor_ranks": [
                {
                    "rank": 1,
                    "worker_id": 0,
                    "host": "host-a",
                    "level": 2,
                    "platform": "a2a3",
                    "comm_profile": "a3-fabric-v1",
                    "device_ids": [4],
                },
                {
                    "rank": 2,
                    "worker_id": 1,
                    "host": "host-b",
                    "level": 2,
                    "platform": "a2a3",
                    "comm_profile": "a3-fabric-v1",
                    "device_ids": [4],
                },
            ],
        }
    )
    assert [spec.global_device_ranks for spec in topology.executors] == [(0,), (1,)]
    worker = runtime_mod._create_rank_worker(topology, None)
    worker._configure_mpi_direct(topology, 27, Mock(), start_progress=Mock())
    config = worker._domain_config((0, 1), 4096, (), True)
    assert config.members == (0, 1)
    assert [(device, rank) for _, _, device, rank, _, _ in config.topology[1]] == [(4, 0), (4, 1)]


@pytest.mark.parametrize("controller_host", ["localhost", "127.0.0.1", "::1"])
def test_topology_rejects_loopback_controller_on_multiple_hosts(controller_host):
    data = _topology_dict(second_host="host-b")
    data["controller_host"] = controller_host
    with pytest.raises(ValueError, match="controller_host=.*loopback.*topology spans multiple hosts"):
        MpiDirectTopology.from_dict(data)


def test_topology_rejects_default_loopback_controller_on_multiple_hosts():
    data = _topology_dict(second_host="host-b")
    data.pop("controller_host")
    with pytest.raises(ValueError, match="controller_host=.*loopback.*topology spans multiple hosts"):
        MpiDirectTopology.from_dict(data)


def test_topology_allows_loopback_controller_on_one_host():
    data = _topology_dict(second_host="localhost")
    data["controller_host"] = "localhost"
    data["executor_ranks"][0]["host"] = "localhost"
    MpiDirectTopology.from_dict(data)


def test_topology_rejects_noncontiguous_host_order():
    data = _topology_dict(second_host="host-a")
    data["executor_ranks"][0]["host"] = "host-b"
    with pytest.raises(ValueError, match="hosts must be contiguous"):
        MpiDirectTopology.from_dict(data)


@pytest.mark.parametrize("health_timeout", [None, 2.0])
def test_runtime_manifest_round_trip_binds_one_session(health_timeout):
    data = _topology_dict()
    data["health_timeout_s"] = health_timeout
    topology = MpiDirectTopology.from_dict(data)
    manifest = json.loads(json.dumps(topology.runtime_manifest(91)))
    loaded, session_id = load_runtime_manifest_data(manifest)
    assert loaded == topology
    assert loaded.health_timeout_s == health_timeout
    assert loaded.effective_health_timeout_s == (5.0 if health_timeout is None else health_timeout)
    assert session_id == 91
    assert loaded.executor_for_rank(2).worker_id == 1
    assert loaded.executor_for_rank(1).global_device_ranks == (0,)
    assert loaded.executor_for_rank(2).global_device_ranks == (1,)


def test_owned_launch_snapshots_capacities_in_device_ranks_only():
    launch = worker_launch_mod._WorkerMpiLaunch({"device_ids": [0, 1]}, "127.0.0.1", subworkers=[(0, None)])
    try:
        env = RuntimeEnv(ring_task_window=64, ring_heap=[1024, 2048, 4096, 8192])
        launch.set_runtime_env(env)
        env.ring_task_window = 128
        topology = MpiDirectTopology.from_dict(launch._deployment)
        assert topology == launch.topology
        loaded, _ = load_runtime_manifest_data(json.loads(json.dumps(topology.runtime_manifest(27))))
        owners = [spec for spec in loaded.executors if spec.device_ids]
        assert len(owners) == 2
        for owner in owners:
            assert owner.runtime_env is not None
            assert owner.runtime_env.ring_task_window == (64,) * 4
            assert owner.runtime_env.ring_heap == (1024, 2048, 4096, 8192)
        assert [spec.runtime_env for spec in loaded.executors if spec.level == 0] == [None]
    finally:
        launch.close(startup_abort=True)


def test_direct_controller_cannot_override_launched_chip_capacities():
    deployment, _ = expand_l4_mpi_topology(_topology_dict())
    worker = Worker(level=4)
    worker._configure_mpi_direct(MpiDirectTopology.from_dict(deployment), 1, Mock())
    with pytest.raises(ValueError, match="set runtime_env in executor_ranks"):
        worker.init(runtime_env=RuntimeEnv(ring_task_window=64))
    assert worker._lifecycle is _Lifecycle.NEW


def test_direct_manifest_rejects_invalid_runtime_capacities():
    data = _topology_dict()
    data["executor_ranks"][0]["runtime_env"] = {"ring_task_window": 3}
    with pytest.raises(ValueError, match="ring_task_window"):
        MpiDirectTopology.from_dict(data)


def test_runtime_manifest_can_be_consumed_without_a_shared_file():
    topology = MpiDirectTopology.from_dict(_topology_dict())
    loaded, session_id = load_runtime_manifest_data(topology.runtime_manifest(92))
    assert loaded == topology
    assert session_id == 92


def test_topology_rejects_duplicate_explicit_global_device_ranks():
    data = _topology_dict()
    data["executor_ranks"][0]["global_device_ranks"] = [7]
    data["executor_ranks"][1]["global_device_ranks"] = [7]
    with pytest.raises(ValueError, match="global_device_ranks must be unique"):
        MpiDirectTopology.from_dict(data)


def test_topology_automatic_ranks_skip_explicit_ranks_on_later_executors():
    data = _topology_dict()
    data["executor_ranks"][0]["device_ids"] = [0, 1, 2]
    data["executor_ranks"][1].update(device_ids=[3, 4], global_device_ranks=[0, 2])
    topology = MpiDirectTopology.from_dict(data)
    assert topology.executors[0].global_device_ranks == (1, 3, 4)
    assert topology.executors[1].global_device_ranks == (0, 2)


@pytest.mark.parametrize("count", [runtime_mod.FRAME_HEADER_BYTES - 1, runtime_mod.MAX_FRAME_BYTES + 1])
def test_mpi_receive_rejects_invalid_size_before_receiving(count):
    status = SimpleNamespace(Get_count=lambda _datatype: count)
    mpi = SimpleNamespace(Status=lambda: status, ANY_TAG=-1, BYTE=object())
    message = Mock()
    world = SimpleNamespace(improbe=lambda **_kwargs: message)
    with pytest.raises(RuntimeError, match="frame length.*outside the SLR3 bounds"):
        runtime_mod._receive_frame(mpi, world, 0)
    message.Recv.assert_not_called()


def test_supervisor_openmpi_command_uses_one_static_world_without_shell():
    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="host-b"))
    command = _build_command(
        topology,
        mpirun_path="/opt/mpi/bin/mpirun",
        manifest_json="encoded-manifest",
        startup_port=4567,
        controller="case.py",
        launcher_family="openmpi",
    )
    assert command[:4] == ["/opt/mpi/bin/mpirun", "--host", "host-a:2,host-b:1", "--map-by"]
    assert command[command.index("-np") : command.index("-np") + 2] == ["-np", "3"]
    assert command[-8:] == [
        "--manifest-json",
        "encoded-manifest",
        "--controller",
        "case.py",
        "--startup-host",
        "host-a",
        "--startup-port",
        "4567",
    ]


def test_supervisor_mpich_command_uses_local_hostfile_without_openmpi_flags(monkeypatch):
    for name in _EXPORTED_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTHONPATH", "/work/simpler")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/opt/ascend")
    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="host-b"))
    assert _host_slots(topology) == (("host-a", 2), ("host-b", 1))
    assert _family_launcher_args(topology, "mpich", "/tmp/hosts") == [
        "-f",
        "/tmp/hosts",
        "-genv",
        "PYTHONPATH",
        "/work/simpler",
        "-genv",
        "ASCEND_HOME_PATH",
        "/opt/ascend",
        "-genvlist",
        MPI_DIRECT_STARTUP_TOKEN_ENV,
    ]
    command = _build_command(
        topology,
        mpirun_path="/opt/mpi/bin/mpiexec",
        manifest_json="encoded-manifest",
        startup_port=4567,
        controller="case.py",
        launcher_family="mpich",
        hostfile_path="/tmp/hosts",
    )
    assert command[:3] == ["/opt/mpi/bin/mpiexec", "-f", "/tmp/hosts"]
    assert command[command.index("-np") : command.index("-np") + 2] == ["-np", "3"]
    assert "-x" not in command
    assert "--map-by" not in command


@pytest.fixture
def supervisor_setup(tmp_path, monkeypatch):
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(_topology_dict(second_host="host-b")), encoding="utf-8")
    listener = Mock(getsockname=Mock(return_value=("host-a", 4567)))
    process = Mock(wait=Mock(return_value=0), poll=Mock(return_value=None))
    monkeypatch.setattr(supervisor_mod, "_detect_mpi4py_family", lambda _python: ("mpich", "MPICH"))
    monkeypatch.setattr(supervisor_mod.socket, "socket", lambda *_args: listener)
    monkeypatch.setattr(supervisor_mod.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(supervisor_mod, "_startup_gate", Mock())
    monkeypatch.setattr(supervisor_mod, "_CleanupReceiver", lambda *_args: nullcontext(SimpleNamespace(port=4568)))
    monkeypatch.setattr(supervisor_mod, "_wait_for_runtime_failure", lambda proc, *_args: proc.wait())
    return str(topology_path), process


def test_run_supervisor_keeps_mpich_hostfile_until_job_finishes(supervisor_setup, monkeypatch):
    topology_path, process = supervisor_setup
    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "parent-secret")
    observed = []

    def check_hostfile(*_args):
        command = supervisor_mod.subprocess.Popen.call_args.args[0]
        hostfile = Path(command[command.index("-f") + 1])
        assert hostfile.is_file()
        assert hostfile.read_text() == "host-a:3\nhost-b:2\n"
        observed.append(hostfile)
        return 0

    supervisor_mod._startup_gate.side_effect = check_hostfile
    process.wait.side_effect = check_hostfile
    assert supervisor_mod.run_supervisor(topology_path, "controller.py", launcher_family="mpich") == 0
    launched = supervisor_mod.subprocess.Popen.call_args
    token = launched.kwargs["env"][MPI_DIRECT_STARTUP_TOKEN_ENV]
    assert token and token != "parent-secret"
    assert token not in launched.args[0]
    assert os.environ[MPI_DIRECT_STARTUP_TOKEN_ENV] == "parent-secret"
    assert len(observed) == 2
    assert all(not hostfile.exists() for hostfile in observed)


def test_supervisor_inline_manifest_command_adds_pre_mpi_gate():
    topology = MpiDirectTopology.from_dict(_topology_dict())
    command = _build_command(
        topology,
        mpirun_path="mpiexec",
        controller="case.py",
        launcher_family="mpich",
        hostfile_path="/tmp/hosts",
        manifest_json="encoded-manifest",
        python_executable="/opt/simpler-python",
        startup_port=4567,
    )
    assert "/opt/simpler-python" in command
    assert "--manifest-json" in command
    assert "--topology" not in command
    assert command[-4:] == ["--startup-host", "host-a", "--startup-port", "4567"]
    assert "token" not in command


@pytest.mark.parametrize("python_executable", [None, "/opt/simpler-rank-python"])
@pytest.mark.parametrize("first_rank", [0, 1])
def test_multi_host_rank_wrapper_starts_in_a_common_directory(python_executable, first_rank, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    controller = "" if first_rank else "case.py"
    if controller:
        Path(controller).touch()
    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="host-b"))
    command = _build_command(
        topology,
        mpirun_path="mpiexec",
        controller=controller,
        launcher_family="mpich",
        hostfile_path="/tmp/hosts",
        manifest_json="encoded-manifest",
        python_executable=python_executable,
        startup_port=4567,
        first_rank=first_rank,
    )
    if python_executable is None:
        assert "-wdir" not in command
    else:
        assert command[command.index("-wdir") + 1] == "/"
        assert command[command.index("-np") + 2] == python_executable
    expected_controller = str(tmp_path / controller) if controller and python_executable else controller
    assert command[command.index("--controller") + 1] == expected_controller


@pytest.mark.parametrize("directory", [["-wdir", "/tmp"], ["--wdir", "/tmp"], ["-wdir=/tmp"], ["--wdir=/tmp"]])
def test_mpich_rank_wrapper_preserves_explicit_working_directory(directory, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("case.py").touch()
    config = _topology_dict(second_host="host-b")
    config["launcher_args"] = directory
    command = _build_command(
        MpiDirectTopology.from_dict(config),
        mpirun_path="mpiexec",
        controller="case.py",
        launcher_family="mpich",
        hostfile_path="/tmp/hosts",
        manifest_json="encoded-manifest",
        python_executable="/opt/simpler-rank-python",
        startup_port=4567,
    )
    options = command[: command.index("-np")]
    assert sum(arg.partition("=")[0] in ("-wdir", "--wdir") for arg in options) == 1
    assert options[-len(directory) :] == directory
    assert command[command.index("--controller") + 1] == str(tmp_path / "case.py")


def test_startup_token_is_exported_without_appearing_in_launcher_args(monkeypatch):
    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "secret-token")
    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="host-b"))

    mpich_args = _family_launcher_args(topology, "mpich", "/tmp/hosts")
    assert ["-genvlist", MPI_DIRECT_STARTUP_TOKEN_ENV] == mpich_args[-2:]
    assert "secret-token" not in mpich_args

    openmpi_args = _family_launcher_args(topology, "openmpi", None)
    assert ["-x", MPI_DIRECT_STARTUP_TOKEN_ENV] == openmpi_args[-2:]
    assert "secret-token" not in openmpi_args


@pytest.mark.parametrize("invalid_peer", [False, True])
def test_pre_mpi_gate_releases_all_ready_ranks(invalid_peer):
    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="host-b"))
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(topology.world_size)
    port = int(listener.getsockname()[1])
    errors = []
    if invalid_peer:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as peer:
            _gate_send(peer, {"token": "wrong", "rank": 0, "state": "ready"})

    def enter(rank):
        try:
            _pre_mpi_gate("127.0.0.1", port, "token", rank, 3.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=enter, args=(rank,)) for rank in range(topology.world_size)]
    for thread in threads:
        thread.start()
    _startup_gate(topology, "token", listener, SimpleNamespace(poll=lambda: None))  # type: ignore[arg-type]
    for thread in threads:
        thread.join(3.0)
    assert not errors
    assert all(not thread.is_alive() for thread in threads)


@pytest.mark.parametrize("external_controller", [False, True])
def test_standalone_startup_timeout_drains_ready_rank(external_controller, monkeypatch):
    data = _topology_dict()
    data.update(
        controller_level=3,
        controller_platform="a2a3sim",
        startup_timeout_s=30.0,
        session_timeout_s=1.0,
        heartbeat_interval_s=0.1,
    )
    for executor in data["executor_ranks"]:
        executor["level"] = 2
    topology = MpiDirectTopology.from_dict(data)
    ready_rank = int(external_controller)
    rolled_back = threading.Event()
    rollback_acknowledged = threading.Event()
    rejected: list[str] = []
    ready_received = False
    expired = False

    def receive(peer, deadline):
        nonlocal ready_received
        message = protocol_mod._gate_recv(peer, deadline)
        if message.get("state") == "ready" and message.get("rank") == ready_rank:
            ready_received = True
        return message

    def send(peer, message):
        protocol_mod._gate_send(peer, message)
        if message.get("state") == "cleaned":
            rollback_acknowledged.set()

    def monotonic():
        nonlocal expired
        now = time.monotonic()
        if ready_received:
            expired = True
            return now + topology.startup_timeout_s
        return now

    monkeypatch.setattr(supervisor_mod, "_gate_recv", receive)
    monkeypatch.setattr(supervisor_mod, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(runtime_mod, "_gate_send", send)

    def cleanup() -> bool:
        rolled_back.set()
        return True

    def rank(port: int) -> None:
        try:
            _pre_mpi_gate("127.0.0.1", port, "token", ready_rank, 30.0, cleanup=cleanup)
        except RuntimeError as exc:
            rejected.append(str(exc))

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(topology.world_size)
        peer = threading.Thread(target=rank, args=(int(listener.getsockname()[1]),))
        peer.start()
        process = Mock(poll=Mock(return_value=None))
        control, application = socket.socketpair()
        external = (control, {}) if external_controller else None
        with control, application, pytest.raises(TimeoutError):
            _startup_gate(topology, "token", listener, process, external=external)
        peer.join(3.0)

    assert ready_received and expired
    assert rolled_back.is_set() and rollback_acknowledged.is_set()
    missing = [2] if external_controller else [1, 2]
    assert rejected == [f"MPI startup gate timed out waiting for all ranks: ready=[{ready_rank}], missing={missing}"]


@pytest.mark.parametrize("outcome", ["committed", "uncommitted", "partial_admission"])
def test_external_controller_gate_admits_l2_only_after_join_confirmation(outcome, monkeypatch):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    # Rank clocks differ from the application's. READY spends 0.1s in transit,
    # and the join and admission reply consume another 0.4s.
    origin = time.monotonic()
    rank_now = origin + 1000
    supervisor_now = origin + 0.1
    monkeypatch.setattr(runtime_mod, "time", SimpleNamespace(monotonic=lambda: rank_now))
    monkeypatch.setattr(supervisor_mod, "time", SimpleNamespace(monotonic=lambda: supervisor_now))
    deadlines = {}
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(topology.world_size)
        port = int(listener.getsockname()[1])
        control, application = socket.socketpair()
        ports = {}
        join_entered = [threading.Event() for _ in range(topology.world_size)]
        admitted: list[int] = []
        rejected: list[int] = []
        published = 0

        def send(peer, message):
            nonlocal published
            if message.get("state") == "initialize_l2":
                published += 1
                if outcome == "partial_admission" and published == 2:
                    raise BrokenPipeError("rank disconnected during admission")
            _gate_send(peer, message)

        monkeypatch.setattr(supervisor_mod, "_gate_send", send)

        def enter(rank: int) -> None:
            def join(mpi_port: str) -> None:
                ports[rank] = mpi_port
                join_entered[rank].set()

            try:
                deadlines[rank] = _pre_mpi_gate("127.0.0.1", port, "token", rank, 30.0, join=join)
            except (OSError, RuntimeError):
                rejected.append(rank)
            else:
                admitted.append(rank)

        def launch() -> None:
            nonlocal rank_now, supervisor_now
            with application:
                assert protocol_mod._gate_recv(application, time.monotonic() + 3.0)["state"] == "prepared"
                _gate_send(application, {"mpi_port": "join-port"})
                assert all(entered.wait(2.0) for entered in join_entered[1:])
                assert not admitted
                if outcome != "uncommitted":
                    rank_now = origin + 1000.5
                    supervisor_now = origin + 0.5
                    _gate_send(application, {"state": "joined", "startup_deadline": origin + 10})

        threads = [threading.Thread(target=enter, args=(rank,)) for rank in range(1, topology.world_size)]
        threads.append(threading.Thread(target=launch))
        for thread in threads:
            thread.start()
        error = {"uncommitted": ConnectionError, "partial_admission": supervisor_mod._DeviceAdmissionFailure}.get(
            outcome
        )
        with control, nullcontext() if error is None else pytest.raises(error):
            _startup_gate(topology, "token", listener, Mock(poll=Mock(return_value=None)), external=(control, {}))
        for thread in threads:
            thread.join(3.0)
        assert ports == {1: "join-port", 2: "join-port"}
        assert sorted(admitted) == {"committed": [1, 2], "uncommitted": [], "partial_admission": [1]}[outcome]
        assert sorted(rejected + admitted) == [1, 2]
        for rank in admitted:
            assert deadlines[rank] == pytest.approx(origin + 1009.9, abs=1e-6)


def test_worker_registers_external_targets_without_starting_mpi(monkeypatch):
    launch = Mock(side_effect=AssertionError("Worker construction started a job"))
    monkeypatch.setattr(subprocess, "Popen", launch)
    worker = Worker(
        level=3,
        controller_host="192.0.2.10",
        device_ids=[4, 4, 5],
        device_ips=[None, "192.0.2.20", "192.0.2.10"],
        global_device_ranks=[7, 9, 11],
    )
    try:
        specs = worker._mpi_direct_worker_specs
        route = [(spec.worker_id, spec.rank, spec.host, spec.device_ids, spec.global_device_ranks) for spec in specs]
        assert route == [
            (0, 1, "192.0.2.10", (4,), (7,)),
            (1, 3, "192.0.2.20", (4,), (9,)),
            (2, 2, "192.0.2.10", (5,), (11,)),
        ]
        domain = worker._domain_config((0, 1, 2), 4096, (), True)
        assert [(device, rank) for _, _, device, rank, _, _ in domain.topology[1]] == [(4, 7), (4, 9), (5, 11)]
        assert not worker._domain_config((1, 0), 4096, (), False).retain_after_run
        assert worker._native_comm_workers() == {0: 4, 2: 5}
        for options in (
            {"memory_source": AddressSpace.HOST},
            {"workspace_engines": ("rdma",)},
            {"workspace_engines": ("sdma",)},
            {"memory_source": AddressSpace.HOST, "workspace_engines": ("sdma",)},
        ):
            assert worker._domain_config((2, 0), 4096, (), True, **options).members == (2, 0)
            with pytest.raises(ValueError, match="on the L3 host"):
                worker._domain_config((0, 1), 4096, (), True, **options)
    finally:
        worker.close()
    launch.assert_not_called()


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_a5_native_mpi_domains_use_l3_local_communicator_order(runtime):
    with Worker(
        level=3,
        platform="a5",
        runtime=runtime,
        controller_host="192.0.2.10",
        device_ids=[4, 4, 5],
        device_ips=[None, "192.0.2.20", None],
        global_device_ranks=[7, 9, 11],
    ) as worker:
        assert worker._native_comm_workers() == {0: 4, 2: 5}
        # Device domains without workspaces can include remote Fabric ranks.
        assert worker._domain_config((0, 1), 4096, (), True).members == (0, 1)
        local_domains = [
            {"workspace_engines": ("sdma",)},
            {"workspace_engines": ("urma",)},
            {"memory_source": AddressSpace.HOST},
        ]
        if runtime == "tensormap_and_ringbuffer":
            local_domains.append({"workspace_engines": ("rdma",)})
        for options in local_domains:
            domain = worker._domain_config((2, 0), 4096, (), True, **options)
            assert domain.members == (2, 0)
            with pytest.raises(ValueError, match="on the L3 host"):
                worker._domain_config((0, 1), 4096, (), True, **options)

        # The first two native communicator ranks have logical IDs 0 and 2.
        host = {"memory_source": AddressSpace.HOST, "workspace_engines": ("urma",)}
        assert worker._domain_config((0, 2), 4096, (), False, **host).members == (0, 2)
        with pytest.raises(ValueError, match="dense prefix"):
            worker._domain_config((2, 0), 4096, (), False, **host)
        with pytest.raises(ValueError, match="CCU"):
            worker._domain_config((0, 2), 4096, (), False, ("ccu",))
        with pytest.raises(ValueError, match="only the URMA"):
            worker._domain_config((0, 2), 4096, (), False, ("sdma",), AddressSpace.HOST)


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
def test_a5_native_rdma_requires_tmr(transport):
    def domain(worker, engine):
        return worker._domain_config((0, 1), 4096, (), True, workspace_engines=(engine,))

    with Worker(level=3, platform="a5", runtime="host_build_graph", device_ids=[0, 1], l2_transport=transport) as hbg:
        with pytest.raises(ValueError, match="A5 RDMA.*tensormap_and_ringbuffer"):
            domain(hbg, "rdma")
        for engine in ("sdma", "urma"):
            assert domain(hbg, engine).workspace_engines == (engine,)

    with Worker(
        level=3, platform="a5", runtime="tensormap_and_ringbuffer", device_ids=[0, 1], l2_transport=transport
    ) as tmr:
        assert domain(tmr, "rdma").workspace_engines == ("rdma",)


@pytest.mark.parametrize("capabilities, skip", [([1, 1], False), ([0, 1], True), ([1, 0], True), ([0, 0], True)])
def test_host_sdma_mapping_is_independent_of_fabric(monkeypatch, capabilities, skip):
    from simpler_setup import hardware  # noqa: PLC0415

    probe = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(capabilities)))
    monkeypatch.setattr(hardware.subprocess, "run", probe)
    assert hardware.unsupported_reason("host_sdma_mapping", "a2a3sim", [4, 7]) is None
    probe.assert_not_called()
    reason = hardware.unsupported_reason("host_sdma_mapping", "a2a3", [4, 7])
    assert reason == ("Host SDMA unsupported on the allocated devices" if skip else None)
    probe.assert_called_once()
    assert probe.call_args.args[0] == [
        sys.executable,
        str(Path(hardware.__file__).with_name("probe_host_sdma.py")),
        "4",
        "7",
    ]


@pytest.mark.parametrize("rc, output", [(1, "[0, 1]"), (0, ""), (0, "[0]"), (0, "[0, 2]"), (0, "[0, false]")])
def test_host_sdma_mapping_rejects_failed_or_invalid_probe(monkeypatch, rc, output):
    from simpler_setup import hardware  # noqa: PLC0415

    monkeypatch.setattr(hardware.subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], rc, output)))
    with pytest.raises(RuntimeError, match="Host SDMA"):
        hardware.unsupported_reason("host_sdma_mapping", "a2a3", [4, 7])


@pytest.mark.parametrize("rc, value", [(37, 1), (0, -1)])
def test_host_sdma_unsupported_does_not_mask_later_query_error(monkeypatch, rc, value):
    from simpler_setup import probe_host_sdma  # noqa: PLC0415

    acl = Mock()
    acl.aclInit.return_value = acl.aclFinalize.return_value = 0
    acl.aclrtSetDevice.return_value = acl.aclrtResetDevice.return_value = 0

    def query(device, kind, result):
        assert kind == 6
        ctypes.cast(result, ctypes.POINTER(ctypes.c_int))[0] = 0 if device == 4 else value
        return 0 if device == 4 else rc

    acl.aclrtHostMemMapCapabilities.side_effect = query
    monkeypatch.setattr(ctypes, "CDLL", lambda _: acl)
    with pytest.raises(RuntimeError, match=rf"device=7, rc={rc}, value={value}"):
        probe_host_sdma.host_sdma_capabilities([4, 7])
    assert acl.aclrtSetDevice.call_args_list == acl.aclrtResetDevice.call_args_list == [call(4), call(7)]
    acl.aclFinalize.assert_called_once_with()


def test_a2_does_not_mask_second_fabric_probe_failure(monkeypatch):
    from simpler_setup import a3_fabric, hardware  # noqa: PLC0415

    probe = Mock(side_effect=[False, RuntimeError("device 5 failed")])
    monkeypatch.setattr(a3_fabric, "supports_a3_fabric", probe)
    with pytest.raises(RuntimeError, match="device 5 failed"):
        hardware.fabric_transport("a2a3", [4, 5])
    assert probe.call_args_list == [call(4), call(5)]


def test_native_domain_context_checks_target_and_revokes_on_release(monkeypatch):
    from simpler import worker as worker_mod  # noqa: PLC0415

    def release(_chip, _name, _base, *, revoke):
        revoke(7)
        return None, None

    monkeypatch.setattr(worker_mod, "_allocate_native_windows", lambda *_: (7, 1, 1234, ()))
    monkeypatch.setattr(worker_mod, "_release_native_windows", release)
    with Worker(level=2, device_id=0) as chip, monkeypatch.context() as patch:
        patch.setattr(chip, "_chip_worker", Mock())
        binding = SimpleNamespace(owner_instance_id=b"owner-id", domain_id=7, generation=1, domain_rank=1)
        payload = worker_mod._MPI_DOMAIN_REQUEST.pack(binding.owner_instance_id, b"request", b"reply")
        revoke = Mock()
        chip._mpi_native_domain_control(wire.ControlName.ALLOC_CHIP_DOMAIN, payload, Mock(), revoke)
        assert chip._resolve_domain_context_scalar(binding, 0) == 1234
        binding.domain_rank = 0
        with pytest.raises(ValueError, match="rank does not belong"):
            chip._resolve_domain_context_scalar(binding, 0)
        chip._mpi_native_domain_control(wire.ControlName.RELEASE_CHIP_DOMAIN, b"release", Mock(), revoke)
        revoke.assert_called_once_with(7, 1)
        binding.domain_rank = 1
        with pytest.raises(ValueError, match="no committed grant"):
            chip._resolve_domain_context_scalar(binding, 0)


def test_peer_tload_golden_detects_finite_and_nonfinite_errors():
    from examples.workers.l4.global_tload_mixed_l3.main import _max_diff  # noqa: PLC0415

    assert _max_diff((1.0, 2.0), (1.0, 2.0)) == 0
    for invalid in (3.0, float("nan"), float("inf"), -float("inf")):
        assert _max_diff((1.0, invalid), (1.0, 2.0)) > 1e-3


def test_allreduce_golden_rejects_one_nan():
    import torch  # noqa: PLC0415

    from examples.workers.l3.allreduce import main as demo  # noqa: PLC0415

    outputs = [torch.tensor(demo.expected_output(2)) for _ in range(2)]
    assert demo.check_outputs(outputs)
    outputs[1][0] = torch.nan
    assert not demo.check_outputs(outputs)


def test_native_mpi_domain_checks_per_rank_reply_capacity_before_allocation():
    buffers = [CommBufferSpec(f"b{i}", "uint8", 64, 64) for i in range(4097)]
    size = len(buffers) * 64
    with Worker(level=3, device_ids=[0, 1], l2_transport="mpi") as worker:
        config = worker._domain_config((1, 0), size, buffers[:-1], True, memory_source=AddressSpace.HOST)
        assert len(config.buffers) == 4096
        with pytest.raises(ValueError, match="4096"):
            worker._domain_config((1, 0), size, buffers, True, memory_source=AddressSpace.HOST)


@pytest.mark.parametrize("platform", ["a2a3", "a5", "a5sim"])
def test_standalone_subworker_placement_preserves_ids_across_host_groups(platform):
    local, peer = "192.0.2.10", "192.0.2.20"
    with Worker(
        level=3,
        platform=platform,
        controller_host=local,
        device_ids=[4, 4],
        device_ips=[peer, None],
        subworker_ids=[15, 0, 8],
        subworker_ips=[peer, None, "127.0.0.1"],
    ) as worker:
        assert worker._mpi_direct_session is not None
        topology = worker._mpi_direct_session.topology
        assert [(s.worker_id, s.role, s.host) for s in topology.children_of(0)] == [
            (0, "L2", peer),
            (1, "L2", local),
            (2, "SUB", peer),
            (3, "SUB", local),
            (4, "SUB", local),
        ]
        assert topology.hosts == (local,) * 4 + (peer,) * 2
        assert [s.subworker_id for s in topology.children_of(0) if s.level == 0] == [15, 0, 8]
        assert all(s.platform == platform for s in topology.executors)


@pytest.mark.parametrize("platform", ["a2a3", "a5", "a5sim"])
def test_l4_explicit_subworker_ids_can_overlap_compute_and_nested_ids(platform):
    root, peer = "192.0.2.10", "192.0.2.20"
    child = {"host": peer, "device_ids": [4], "subworker_ids": [0], "subworker_ips": [root]}
    with Worker(
        level=4,
        platform=platform,
        deployment={"controller_host": root, "children": [child]},
        subworker_ids=[15, 0],
        subworker_ips=[peer, None],
    ) as worker:
        assert worker._mpi_direct_session is not None
        topology = worker._mpi_direct_session.topology
        l3, remote, local = topology.children_of(0)
        assert (l3.worker_id, remote.subworker_id, local.subworker_id) == (0, 15, 0)
        assert (remote.host, local.host) == (peer, root)
        assert topology.children_of(l3.rank)[1].subworker_id == 0
        assert load_runtime_manifest_data(topology.runtime_manifest(27)) == (topology, 27)
        ledger = MpiDirectCleanupLedger(topology, "job", 27).snapshot()
        assert ledger[local.rank].worker_id == ledger[l3.rank].worker_id == 0
        assert ledger[remote.rank].worker_id == 15


@pytest.mark.parametrize("bad_id", [None, 15, -1, False])
def test_manifest_rejects_incomplete_duplicate_or_invalid_subworker_ids(bad_id):
    with Worker(level=3, subworker_ids=[15, 8], subworker_ips=[None, None]) as worker:
        assert worker._mpi_direct_session is not None
        manifest = worker._mpi_direct_session.topology.runtime_manifest(27)
    manifest["executor_ranks"][1]["subworker_id"] = bad_id
    with pytest.raises(ValueError, match="subworker_id"):
        load_runtime_manifest_data(manifest)


def test_worker_resolves_controller_and_validates_normalized_placement(monkeypatch):
    peer = "192.0.2.20"
    local = "192.0.2.10"
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [local])
    probe = Mock()
    probe.getsockname.return_value = (local, 0)
    monkeypatch.setattr(socket, "socket", lambda *_: nullcontext(probe))
    with Worker(level=3, device_ids=[4], device_ips=[peer]) as worker:
        assert worker._mpi_direct_session is not None
        assert worker._mpi_direct_session.topology.hosts == (local, peer)
    with Worker(level=3, subworker_ids=[8, 3], subworker_ips=[peer, local]) as worker:
        assert worker._mpi_direct_session is not None
        assert worker._mpi_direct_session.topology.hosts == (local, local, peer)
    with pytest.raises(ValueError, match="same length"):
        Worker(level=3, device_ids=[4], device_ips=[None, peer])
    with pytest.raises(ValueError, match="host/device pair"):
        Worker(level=3, device_ids=[4, 4], device_ips=[None, local])
    with pytest.raises(ValueError, match="global_device_ranks must match device_ids length"):
        Worker(level=3, controller_host=local, device_ids=[4, 5], global_device_ranks=[7])
    with pytest.raises(ValueError, match="global_device_ranks must contain unique non-negative integers"):
        Worker(level=3, controller_host=local, device_ids=[4, 5], global_device_ranks=[7, 7])


@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim"])
@pytest.mark.parametrize("transport", [None, "mailbox"])
def test_standalone_hbg_defaults_to_mpi_unless_mailbox_is_requested(platform, transport):
    options = {} if transport is None else {"l2_transport": transport}
    with Worker(level=3, platform=platform, runtime="host_build_graph", device_ids=[0], **options) as worker:
        assert worker._use_default_l3_mpi is (sys.platform == "linux" and transport is None)
        assert worker._owned_mpi_launch is None


@pytest.mark.parametrize("platform", [None, "a2a3", "a2a3sim", "a5sim"])
@pytest.mark.parametrize("transport", [None, "mailbox"])
def test_explicit_cpu_ids_default_to_mpi(platform, transport):
    options = {} if platform is None else {"platform": platform}
    if transport is not None:
        options["l2_transport"] = transport
    with Worker(level=3, subworker_ids=[7, 2], **options) as worker:
        assert worker._use_default_l3_mpi is (
            sys.platform == "linux" and platform in ("a2a3", "a2a3sim") and transport is None
        )
        assert tuple(worker._subworker_ids()) == (7, 2)


@pytest.mark.parametrize("platform", [None, "a2a3", "a2a3sim", "a5sim"])
@pytest.mark.parametrize("transport", [None, "mailbox"])
def test_automatic_cpu_pool_defaults_to_mpi_on_declared_a2a3(platform, transport):
    options = {} if platform is None else {"platform": platform}
    if transport is not None:
        options["l2_transport"] = transport
    with Worker(level=3, num_sub_workers=2, **options) as worker:
        assert worker._use_default_l3_mpi is (
            sys.platform == "linux" and platform in ("a2a3", "a2a3sim") and transport is None
        )


@pytest.mark.parametrize("options", [{"device_ids": [0]}, {"subworker_ids": [7]}, {"num_sub_workers": 1}])
def test_default_a2a3_transport_remains_mailbox_on_non_linux(monkeypatch, options):
    monkeypatch.setattr(sys, "platform", "darwin")
    with Worker(level=3, platform="a2a3sim", **options) as worker:
        assert not worker._use_default_l3_mpi
        assert worker._owned_mpi_launch is None


def test_cpu_only_mpi_import_release_does_not_send_mailbox_control(monkeypatch):
    from simpler.buffer import CanonicalIdentity, mint_owner_instance_id  # noqa: PLC0415

    with Worker(level=3, platform="a2a3sim", num_sub_workers=1, l2_transport="mpi") as worker:
        assert worker._mpi_direct_session is not None and not worker._mpi_direct_worker_ids
        native = Mock()
        with monkeypatch.context() as patch:
            patch.setattr(worker, "_worker", native)
            worker._broadcast_import_release(CanonicalIdentity(mint_owner_instance_id(), 1, 1))
        native.broadcast_control_all.assert_not_called()


@pytest.mark.parametrize(
    ("entry", "mount", "limit", "usage"),
    [
        ("0::", "", "memory.max", "memory.current"),
        ("7:cpu,memory:", "memory/", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ],
)
def test_mpi_staging_respects_nested_memory_controller(monkeypatch, entry, mount, limit, usage):
    from simpler import remote_l3_limits as limits  # noqa: PLC0415

    mib = 1024 * 1024
    root = f"/sys/fs/cgroup/{mount}"
    files = {
        "/proc/meminfo": "MemAvailable: 67108864 kB",
        "/proc/self/cgroup": f"4:pids:/other\n{entry}/job/rank",
        root + limit: "max",
        root + "job/" + limit: str(200 * mib),
        root + "job/" + usage: str(100 * mib),
        root + "job/rank/" + limit: str(160 * mib),
        root + "job/rank/" + usage: str(20 * mib),
    }

    def read(path):
        try:
            return files[path.as_posix()]
        except KeyError as exc:
            raise FileNotFoundError from exc

    with monkeypatch.context() as patch:
        patch.setattr(limits.Path, "read_text", read)
        assert limits.mpi_staging_limit(1, limits.MAX_FRAME_BYTES) == 6
        files[root + "job/rank/" + usage] = str(110 * mib)
        assert limits.mpi_staging_limit(1, limits.MAX_FRAME_BYTES) == 3


def test_mpi_staging_grant_accounts_for_local_ranks_shared_memory_and_receipts(monkeypatch):
    from simpler import remote_l3_limits as limits  # noqa: PLC0415

    budget = limits.MAX_FRAME_BYTES
    monkeypatch.setattr(limits, "_available_host_bytes", lambda: 16 * budget)
    shm = SimpleNamespace(f_bavail=7, f_frsize=budget)
    monkeypatch.setattr(limits.os, "statvfs", lambda _path: shm, raising=False)
    assert limits.mpi_staging_limit(2, budget) == 8
    assert limits.mpi_staging_limit(2, budget, host_routes=4) == 4
    assert limits.mpi_staging_limit(2, budget, executor=True) == 3
    assert limits.mpi_staging_limit(2, 2 * (limits.FRAME_HEADER_BYTES + 1)) == 2
    shm.f_bavail = 1
    assert limits.mpi_staging_limit(2, budget, executor=True) == 1


@pytest.mark.parametrize("ips", ["192.0.2.1", [], [None, None], [1], ["invalid"], ["::1"]])
@pytest.mark.parametrize("nested", [False, True])
def test_l3_subworker_placement_requires_one_ipv4_or_none_per_worker(ips, nested):
    placement = {"subworker_ids": [8], "subworker_ips": ips}
    with pytest.raises(ValueError, match="subworker_ips"):
        if nested:
            Worker(level=4, deployment={"children": [placement]})
        else:
            Worker(level=3, **placement)


@pytest.mark.parametrize("ids", [[], [-1], [True], [1.5], [0, 0], "1", 1])
@pytest.mark.parametrize("nested", [False, True])
def test_invalid_explicit_subworker_ids_are_rejected_before_launch(ids, nested):
    with pytest.raises(ValueError, match="subworker_ids"):
        if nested:
            Worker(level=4, deployment={"children": [{"device_ids": [0], "subworker_ids": ids}]})
        else:
            Worker(level=3, subworker_ids=ids)


def test_subworker_placement_requires_one_declaration_per_parent():
    with pytest.raises(ValueError, match="mutually exclusive"):
        Worker(level=3, num_sub_workers=0, subworker_ids=[7])
    with pytest.raises(ValueError, match="mutually exclusive"):
        Worker(level=4, deployment={"children": [{"num_sub_workers": 1, "subworker_ids": [7]}]})
    with pytest.raises(ValueError, match="subworker_ids"):
        Worker(level=3, num_sub_workers=1, subworker_ips=[None])
    with pytest.raises(ValueError, match="subworker_ids"):
        Worker(level=4, deployment={"children": [{"device_ids": [0]}, {"role": "subworker"}]}, subworker_ids=[7])
    with pytest.raises(ValueError, match="deployment"):
        Worker(level=4, subworker_ids=[7], subworker_ips=[None])
    with pytest.raises(ValueError, match="mailbox"):
        Worker(level=3, subworker_ids=[7], subworker_ips=[None], l2_transport="mailbox")
    with pytest.raises(ValueError, match="L3 or L4"):
        Worker(level=2, subworker_ids=[0])


def test_subworker_and_device_routes_must_agree_on_controller(monkeypatch):
    probe = Mock()
    probe.getsockname.side_effect = [("192.0.2.1", 1000), ("192.0.2.2", 1001)]
    monkeypatch.setattr(socket, "socket", lambda *_: nullcontext(probe))
    with pytest.raises(ValueError, match="different local addresses"):
        Worker(level=3, device_ids=[1], device_ips=["192.0.2.10"], subworker_ids=[3], subworker_ips=["192.0.2.20"])
    probe.connect.side_effect = OSError("no route to host")
    with pytest.raises(ValueError, match="cannot select a route"):
        Worker(level=3, subworker_ids=[3], subworker_ips=["192.0.2.30"])


def test_default_l3_rejects_unsupported_mpi_pipeline_depth_before_startup(monkeypatch):
    launch = Mock(side_effect=AssertionError("MPI launch should not be constructed"))
    monkeypatch.setattr("simpler.worker._WorkerMpiLaunch", launch)
    with pytest.raises(TypeError, match=r"Worker.pipeline_depth was removed"):
        Worker(level=3, device_ids=[0], pipeline_depth=3)
    launch.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="automatic MPI launch requires Linux")
@pytest.mark.parametrize("cpu_only", [False, True])
def test_worker_init_rejects_open_mpi_before_starting_executors(monkeypatch, cpu_only):
    mpi = SimpleNamespace(get_vendor=lambda: ("Open MPI", (5, 0, 0)))
    monkeypatch.setattr(worker_launch_mod, "_mpi", None)
    monkeypatch.setattr(worker_launch_mod, "_import_mpi", lambda: mpi)

    def reject_spawn(*args, **kwargs):
        pytest.fail("automatic MPI launch started a supervisor for Open MPI")

    monkeypatch.setattr(subprocess, "Popen", reject_spawn)
    worker = Worker(level=3, num_sub_workers=2, l2_transport="mpi") if cpu_only else Worker(level=3, device_ids=[0])
    try:
        with pytest.raises(RuntimeError, match="requires MPICH"):
            worker.init()
        if cpu_only:
            assert [(spec.role, spec.host) for spec in worker._mpi_subworker_specs] == [
                ("SUB", "127.0.0.1"),
                ("SUB", "127.0.0.1"),
            ]
        else:
            assert worker._mpi_direct_worker_specs[0].host == "127.0.0.1"
    finally:
        worker.close()


@pytest.mark.parametrize(
    ("scheduler_ms", "op_us", "sync_ms", "session_s", "expected"),
    [
        (None, "45000000", "50000", 30, 80),
        (None, "75000001", "80000", 30, 110),
        ("2000", "3000000", "6000", 30, 36),
        ("2000", "3000000", "6000", 200, 200),
        (None, "invalid", "2147483648", 30, 80),
        # Invalid ordering discards all overrides on the device.
        (None, "3000000", "6000", 30, 80),
        ("3000", "3000000", "6000", 30, 80),
        ("2000", "6000000", "6000", 30, 80),
        ("2000", "3000000", "3500", 30, 80),
        ("2000", "3000000", "3501", 30, 33.501),
        ("2000", str(2**64 - 1), "6000", 30, 80),
        ("invalid", "3000000", "6000", 30, 80),
        ("2000", "\u00a03000000", "6000", 30, 80),
    ],
)
def test_supervisor_reserves_device_cleanup_time(
    supervisor_setup, monkeypatch, scheduler_ms, op_us, sync_ms, session_s, expected
):
    path, _ = supervisor_setup
    data = _topology_dict()
    data["session_timeout_s"] = session_s
    for spec in data["executor_ranks"]:
        spec.update(platform="a2a3", comm_profile="a3-fabric-v1")
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    if scheduler_ms is None:
        monkeypatch.delenv("SIMPLER_SCHEDULER_TIMEOUT_MS", raising=False)
    else:
        monkeypatch.setenv("SIMPLER_SCHEDULER_TIMEOUT_MS", scheduler_ms)
    monkeypatch.setenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", op_us)
    monkeypatch.setenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", sync_ms)
    wait = Mock(return_value=1)
    monkeypatch.setattr(supervisor_mod, "_wait_for_runtime_failure", wait)
    assert supervisor_mod.run_supervisor(path, "controller.py", launcher_family="mpich") == 1
    command = supervisor_mod.subprocess.Popen.call_args.args[0]
    manifest = json.loads(base64.urlsafe_b64decode(command[command.index("--manifest-json") + 1]))
    if scheduler_ms is not None:
        assert command[command.index("SIMPLER_SCHEDULER_TIMEOUT_MS") + 1] == scheduler_ms
    assert command[command.index("SIMPLER_OP_EXECUTE_TIMEOUT_US") + 1] == op_us
    assert command[command.index("SIMPLER_STREAM_SYNC_TIMEOUT_MS") + 1] == sync_ms
    assert manifest["session_timeout_s"] == session_s
    assert manifest["cleanup_report"]["failure_timeout_s"] == pytest.approx(expected)
    assert wait.call_args.args[3:] == (session_s, None, pytest.approx(expected))


@pytest.mark.parametrize("admitted", [False, True])
@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a5"])
def test_worker_waits_for_supervisor_cleanup_after_admitting_devices(admitted, platform, monkeypatch):
    monkeypatch.delenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", raising=False)
    monkeypatch.delenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", raising=False)
    launch = worker_launch_mod._WorkerMpiLaunch({"device_ids": [0], "platform": platform}, "127.0.0.1")
    reaped = threading.Event()
    control_closed = threading.Event()
    waits: list[float | None] = []

    def wait(timeout=None):
        assert control_closed.is_set()
        waits.append(timeout)
        reaped.set()
        return 1

    launch._admission_started = admitted
    launch._failure_timeout_s = launch.topology.failure_cleanup_timeout_s
    launch._proc = Mock(poll=lambda: 1 if reaped.is_set() else None, wait=wait)
    launch._control = Mock(close=control_closed.set)
    launch.close(startup_abort=True)

    assert reaped.wait(2.0)
    assert len(waits) == 1
    timeout = waits[0]
    if admitted:
        assert timeout is not None
        if platform == "a2a3":
            assert 80 < timeout <= 80 + worker_launch_mod.SUPERVISOR_EXIT_GRACE_S
        else:
            assert 0 < timeout <= launch.topology.session_timeout_s
    else:
        assert timeout is None


def test_worker_supervisor_failure_after_disconnect_requires_restart(monkeypatch):
    monkeypatch.setattr(worker_launch_mod, "_restart_required", False)
    monkeypatch.setattr(worker_launch_mod, "_retained_progress", [])
    monkeypatch.setattr(worker_launch_mod.sys, "platform", "linux")
    launch = worker_launch_mod._WorkerMpiLaunch({"device_ids": [0]}, "127.0.0.1")
    launch.hub = Mock(all_routes_shutdown=True, terminal_error=None)
    launch._progress = Mock(draining_failure=False)
    launch._world = Mock()
    launch._intercomm = Mock()
    launch._control = Mock()
    launch._reporter = Mock()
    launch._proc = Mock(returncode=1)
    launch._proc.wait.return_value = launch._proc.poll.return_value = 1

    with pytest.raises(RuntimeError, match="supervisor exited with status 1.*restart the application"):
        launch.close(startup_abort=False)
    launch._intercomm.Disconnect.assert_called_once()
    with pytest.raises(RuntimeError, match="restart the application"):
        worker_launch_mod._check_mpi_launch()


def test_worker_close_retries_wait_for_supervisor_exit():
    launch = worker_launch_mod._WorkerMpiLaunch({"device_ids": [0]}, "127.0.0.1")
    launch._closed = True
    launch._proc = Mock()
    launch._proc.poll.side_effect = [None, 1]
    with pytest.raises(RuntimeError, match="still draining"):
        launch.close(startup_abort=False)
    launch.close(startup_abort=False)


def test_standalone_worker_forwards_rank_python_to_supervisor(monkeypatch):
    rank_python = "/opt/simpler-rank-python"
    worker = Worker(level=3, controller_host="127.0.0.1", device_ids=[0], mpi_python_executable=rank_python)
    launch = worker._owned_mpi_launch
    assert launch is not None
    launched = Mock()
    monkeypatch.setattr(worker_launch_mod.subprocess, "Popen", launched)
    try:
        with launch._spawn():
            argv = launched.call_args.args[0]
            assert argv[0] == sys.executable
            assert argv[-1] == rank_python
    finally:
        launch._proc = None
        worker.close()


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_a5_keeps_mailbox_by_default(platform, runtime):
    with Worker(level=3, platform=platform, device_ids=[0], runtime=runtime) as worker:
        assert not worker._use_default_l3_mpi
        assert worker._owned_mpi_launch is None


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_l4_runtime_defaults_preserve_per_child_overrides(platform):
    tmr = "tensormap_and_ringbuffer"
    deployment = {"children": [{"device_ids": [0], "runtime": tmr}, {"device_ids": [1]}]}
    with Worker(level=4, platform=platform, runtime="host_build_graph", deployment=deployment) as worker:
        assert worker._owned_mpi_launch is not None
        topology = worker._owned_mpi_launch.topology
        first, second = topology.children_of(0)
        assert first.runtime == tmr
        assert second.runtime == ("host_build_graph" if platform == "a5sim" else tmr)
        for child in (first, second):
            (chip,) = topology.children_of(child.rank)
            assert chip.runtime == child.runtime
        if platform == "a5sim":
            chip_fn = ChipCallable.build(signature=[], func_name="dispatch", binary=b"\0", children=[])
            with pytest.raises(RuntimeError, match="heterogeneous chip child contexts"):
                worker.register(chip_fn)


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
def test_a5_direct_hbg_tree(platform):
    local, peer = "192.0.2.1", "192.0.2.2"
    with Worker(
        level=4,
        platform=platform,
        runtime="host_build_graph",
        deployment={
            "controller_host": local,
            "children": [
                {"host": peer, "device_ids": [3, 1]},
                {"device_ids": [3]},
                {"role": "subworker", "host": peer},
            ],
        },
        num_sub_workers=1,
    ) as worker:
        assert worker._owned_mpi_launch is not None
        topology = worker._owned_mpi_launch.topology
        assert load_runtime_manifest_data(topology.runtime_manifest(7)) == (topology, 7)
        profile = "a5-fabric-v1" if platform == "a5" else "sim"
        assert (topology.controller_runtime, topology.controller_comm_profile) == ("host_build_graph", profile)
        remote, here, host, extra = topology.children_of(0)
        assert not topology.controller_disable_pgo
        manifest = topology.runtime_manifest(7)
        manifest["executor_ranks"][topology.children_of(remote.rank)[0].rank - 1]["disable_pgo"] = True
        with pytest.raises(ValueError, match="disable_pgo"):
            load_runtime_manifest_data(manifest)
        assert remote.rank > here.rank
        assert topology.device_members(remote) == ((3, peer, 0), (1, peer, 1))
        assert topology.device_members(here) == ((3, local, 2),)
        assert [(s.worker_id, s.host) for s in (host, extra)] == [(2, peer), (3, local)]
        assert all(s.platform == platform for s in topology.executors)
        for spec in topology.executors:
            if spec.level:
                assert (spec.runtime, spec.comm_profile) == ("host_build_graph", profile)
            else:
                assert spec.runtime == "python" and not spec.device_ids


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
def test_a5_hbg_mpi_forwards_pgo_only_to_chips(platform):
    with Worker(
        level=3,
        platform=platform,
        runtime="host_build_graph",
        device_ids=[4, 0],
        disable_pgo=True,
        l2_transport="mpi",
        subworker_ids=[17],
    ) as worker:
        assert worker._owned_mpi_launch is not None
        chips = worker._mpi_direct_worker_specs
        assert [(s.worker_id, s.device_ids) for s in chips] == [(0, (4,)), (1, (0,))]
        topology = worker._owned_mpi_launch.topology
        manifest = topology.runtime_manifest(7)
        parsed, _ = load_runtime_manifest_data(manifest)
        assert parsed.controller_disable_pgo
        for chip in chips:
            with runtime_mod._create_rank_worker(parsed, chip) as child:
                assert child._disable_pgo
        (host,) = worker._mpi_subworker_specs
        assert host.public_worker_id == 17
        manifest["executor_ranks"][0]["disable_pgo"] = False
        with pytest.raises(ValueError, match="disable_pgo"):
            load_runtime_manifest_data(manifest)


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
def test_a5_mpi_subworkers_keep_parent_platform_and_placement(platform):
    local, peer = "192.0.2.10", "192.0.2.20"
    deployment = {
        "controller_host": local,
        "children": [
            {"host": peer, "device_ids": [0], "subworker_ids": [0, 1], "subworker_ips": [None, local]},
            {"role": "subworker", "host": peer},
        ],
    }
    with Worker(level=4, platform=platform, deployment=deployment, num_sub_workers=1) as worker:
        assert worker._mpi_direct_session is not None
        topology = worker._mpi_direct_session.topology

    l3, remote, automatic = topology.children_of(0)
    device, first, second = topology.children_of(l3.rank)
    assert (l3.worker_id, device.worker_id) == (0, 0)
    assert [(s.public_worker_id, s.host) for s in (remote, automatic)] == [(1, peer), (2, local)]
    assert [(s.public_worker_id, s.host) for s in (first, second)] == [(0, peer), (1, local)]
    for spec in (remote, automatic, first, second):
        assert (spec.role, spec.platform, spec.runtime) == ("SUB", platform, "python")
    assert load_runtime_manifest_data(topology.runtime_manifest(27)) == (topology, 27)


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
def test_a5_mpi_placement_keeps_device_identity_local_to_each_host(platform):
    with Worker(
        level=3,
        platform=platform,
        controller_host="192.0.2.10",
        num_sub_workers=2,
        device_ids=[4, 4, 5],
        device_ips=[None, "192.0.2.20", None],
    ) as worker:
        specs = worker._mpi_direct_worker_specs
        assert [(s.worker_id, s.host, s.device_ids) for s in specs] == [
            (0, "192.0.2.10", (4,)),
            (1, "192.0.2.20", (4,)),
            (2, "192.0.2.10", (5,)),
        ]
        profile = "a5-fabric-v1" if platform == "a5" else "sim"
        assert all(s.platform == platform and s.comm_profile == profile for s in specs)
        assert [(s.worker_id, s.host, s.platform) for s in worker._mpi_subworker_specs] == [
            (3, "192.0.2.10", platform),
            (4, "192.0.2.10", platform),
        ]


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"runtime": "invalid"}, "runtime"),
        ({"runtime": "invalid", "num_sub_workers": 1}, "runtime"),
    ],
)
def test_a5_mpi_rejects_unsupported_options_before_launch(platform, options, message):
    with pytest.raises(ValueError, match=message):
        Worker(level=3, platform=platform, device_ids=[0], l2_transport="mpi", **options)


def test_l2_submission_requests_pending_cancel_before_launch(monkeypatch):
    import _task_interface  # noqa: PLC0415

    worker = Worker(level=2, platform="a2a3sim", device_id=0)
    flag = Mock()
    calls = Mock()
    calls.attach_mock(flag.request, "cancel")
    lease = Mock(return_value=nullcontext())
    monkeypatch.setattr(_task_interface, "_ChipRunCancelFlag", lambda: flag)
    monkeypatch.setattr(worker, "_operation_lease", lease)
    monkeypatch.setattr(worker, "_submit_locked", calls.submit)
    try:
        run, request_cancel = worker._submit_cancellable_l2("callable", None, None, cancel_requested=True)
        assert run is calls.submit.return_value
        assert request_cancel is flag.request
        lease.assert_called_once_with("submit")
        assert calls.mock_calls == [call.cancel(), call.submit("callable", None, None, peer_cancel=flag)]
    finally:
        worker.close()


def test_worker_mpi_native_wait_has_a_deadline():
    unblock = threading.Event()
    stopped = threading.Event()

    def native_call() -> None:
        unblock.wait()
        stopped.set()

    try:
        with pytest.raises(TimeoutError, match="restart the application"):
            _timed_mpi_call("MPI dynamic join", time.monotonic() + 0.2, native_call)
    finally:
        unblock.set()
    assert stopped.wait(2.0)


def test_pre_mpi_gate_sleeps_between_connection_retries(monkeypatch):
    now = [0.0]
    sleeps = []

    def monotonic():
        return now[0]

    def sleep(delay):
        sleeps.append(delay)
        now[0] = 1.0

    def refused_connection(*_args, **_kwargs):
        raise ConnectionRefusedError("gate is not listening")

    monkeypatch.setattr(runtime_mod.time, "monotonic", monotonic)
    monkeypatch.setattr(runtime_mod.time, "sleep", sleep)
    monkeypatch.setattr(runtime_mod.socket, "create_connection", refused_connection)

    with pytest.raises(TimeoutError, match="startup gate connection timed out"):
        _pre_mpi_gate("controller", 4567, "token", 0, 0.1)

    assert sleeps == [runtime_mod._MPI_GATE_RETRY_INTERVAL_S]


def test_startup_gate_rejects_silent_peer_without_consuming_startup_budget(monkeypatch):
    topology = MpiDirectTopology.from_dict({**_topology_dict(), "startup_timeout_s": 20})
    now = [0.0]
    responses = []

    class Peer:
        timeout = None
        closed = False

        def __init__(self, rank):
            self.rank = rank

        def settimeout(self, timeout):
            self.timeout = timeout

        def close(self):
            self.closed = True

    silent = Peer(None)
    ready = [Peer(rank) for rank in range(topology.world_size)]
    pending = iter([silent, *ready])
    listener = SimpleNamespace(
        settimeout=lambda _timeout: None, close=lambda: None, accept=lambda: (next(pending), None)
    )

    def receive(peer, deadline):
        peer.settimeout(deadline - now[0])
        if peer is silent:
            now[0] += peer.timeout
            raise socket.timeout("peer sent no data")
        return {"token": "token", "rank": peer.rank, "state": "ready"}

    monkeypatch.setattr(supervisor_mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(supervisor_mod, "_gate_recv", receive)
    monkeypatch.setattr(supervisor_mod, "_gate_send", lambda _peer, message: responses.append(message))
    _startup_gate(topology, "token", listener, SimpleNamespace(poll=lambda: None))  # type: ignore[arg-type]
    assert silent.closed
    assert silent.timeout is not None
    assert silent.timeout <= 5
    assert all(peer.closed for peer in ready)
    assert responses == [{"token": "token", "state": "go_mpi"}] * topology.world_size


@pytest.mark.parametrize("termination_signal", [signal.SIGTERM, signal.SIGHUP])
def test_supervisor_restores_signal_handlers_after_job_cleanup(supervisor_setup, monkeypatch, termination_signal):
    topology_path, process = supervisor_setup
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    cleanup = []

    def wait():
        handler = signal.getsignal(termination_signal)
        assert callable(handler), "supervisor must handle termination before launching MPI"
        handler(termination_signal, None)

    def terminate(proc):
        assert proc is process
        assert signal.getsignal(termination_signal) != previous[termination_signal]
        cleanup.append(proc)

    process.wait = wait
    monkeypatch.setattr(supervisor_mod, "_terminate_job", terminate)
    with pytest.raises(SystemExit) as stopped:
        supervisor_mod.run_supervisor(topology_path, "controller.py", launcher_family="mpich")
    assert stopped.value.code == 128 + termination_signal
    assert cleanup == [process]
    assert {sig: signal.getsignal(sig) for sig in previous} == previous


@pytest.mark.parametrize("budget,byte_delay", [(0.25, 0.12), (20.0, 1.2)])
def test_startup_gate_fragmented_read_has_one_absolute_budget(monkeypatch, budget, byte_delay):
    topology = MpiDirectTopology.from_dict({**_topology_dict(), "startup_timeout_s": budget})
    now = [0.0]

    class Peer:
        def __init__(self, message, delay):
            payload = json.dumps(message).encode()
            self.data = bytearray(len(payload).to_bytes(4, "big") + payload)
            self.delay = delay
            self.timeout = budget

        def settimeout(self, timeout):
            self.timeout = timeout

        def recv(self, size):
            if self.delay > self.timeout:
                now[0] += self.timeout
                raise socket.timeout("fragment missed deadline")
            now[0] += self.delay
            data = bytes(self.data[:1])
            del self.data[:1]
            return data

        def close(self):
            pass

        def sendall(self, _data):
            pass

    peers = iter(
        [Peer({}, byte_delay)]
        + [Peer({"token": "token", "rank": rank, "state": "ready"}, 0) for rank in range(topology.world_size)]
    )
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(protocol_mod, "time", clock, raising=False)
    monkeypatch.setattr(supervisor_mod, "time", clock)
    listener = Mock(accept=lambda: (next(peers), None))
    process = Mock(poll=Mock(return_value=None))
    if budget < 5:
        with pytest.raises(TimeoutError):
            _startup_gate(topology, "token", listener, process)
    else:
        _startup_gate(topology, "token", listener, process)
    assert now[0] <= min(budget, 5.0)


@pytest.mark.parametrize(
    "message,error",
    [
        ({"rank": -1}, "invalid.*rank"),
        ({"rank": 99}, "invalid.*rank"),
        ({"rank": "bad"}, "invalid.*rank"),
        ({"rank": None}, "invalid.*rank"),
        ({"rank": 0, "state": "duplicate"}, "duplicate.*rank"),
        ({"state": "bogus"}, "invalid startup state"),
        ({"state": "failed", "error": "startup failed"}, "failed before MPI"),
    ],
)
def test_startup_gate_rejects_authenticated_protocol_errors(monkeypatch, message, error):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    invalid = {"token": "token", "rank": 0, "state": "ready", **message}
    messages = (
        [{"token": "token", "rank": 0, "state": "ready"}, invalid] if message.get("state") == "duplicate" else [invalid]
    )
    if message.get("state") == "duplicate":
        invalid["state"] = "ready"
    peers = [Mock(message=item) for item in messages]
    pending = iter(peers)
    listener = Mock(accept=lambda: (next(pending), None))
    process = Mock(poll=Mock(side_effect=[None] * len(peers) + [0]))
    monkeypatch.setattr(supervisor_mod, "_gate_recv", lambda peer, *_args: peer.message)
    with pytest.raises(RuntimeError, match=error):
        _startup_gate(topology, "token", listener, process)
    assert all(peer.close.called for peer in peers)


@pytest.mark.parametrize("children", ["sub", "chip", "worker"])
def test_controller_attach_rejects_local_children(children):
    worker = Worker(level=4, num_sub_workers=int(children == "sub"), device_ids=[0] if children == "chip" else [])
    if children == "worker":
        worker.add_worker(Worker(level=3, num_sub_workers=0))
    context = runtime_mod.MpiDirectControllerContext.__new__(runtime_mod.MpiDirectControllerContext)
    context.topology = MpiDirectTopology.from_dict(_topology_dict())
    context.session_id, context.cluster_id = 1, "test"
    context._hub, context._workers, context._closed = Mock(), [], False
    context._progress = Mock()
    context._failure = None
    with pytest.raises(ValueError, match="local child workers"):
        context.attach(worker)
    assert not context._workers


@contextmanager
def _mpi_buffer_session(level=4, *, expanded=False):
    if level == 3:
        worker = Worker(level=3, platform="a2a3sim", controller_host="127.0.0.1", device_ids=[0])
    else:
        worker = Worker(level=4, platform="a2a3sim")
        topology = _topology_dict()
        if expanded:
            topology, _ = expand_l4_mpi_topology(topology)
        worker._configure_mpi_direct(MpiDirectTopology.from_dict(topology), 1, Mock())
    backing = ctypes.c_uint64()
    native = Mock(remote_malloc=Mock(return_value=(0, 1, 1, int(RemoteAddressSpace.REMOTE_DEVICE), 8, 0, 0, 0)))
    native.remote_copy_to.side_effect = lambda _worker, _buffer, _gen, _offset, source, size, _capacity: (
        ctypes.memmove(ctypes.addressof(backing), source, size)
    )
    native.remote_copy_from.side_effect = lambda target, _worker, _buffer, _gen, _offset, size, _capacity: (
        ctypes.memmove(target, ctypes.addressof(backing), size)
    )
    worker._lifecycle = _Lifecycle.READY
    worker._worker = native
    try:
        yield worker, native
    finally:
        worker._worker = None
        worker.close()


def _read_only_import(worker, native):
    window = int(RemoteAddressSpace.REMOTE_WINDOW)
    profile = wire.DIRECT_MPI_TRANSPORT_PROFILE
    native.remote_export.return_value = (0, 1, 1, window, 0, 8, 1, 0, 1, 0, 1, profile, b"mapping")
    native.remote_import.return_value = (1, 0, 1, 1, 7, window, 8, 0, 0, 7, 0, 1)
    owner = worker.remote_malloc(worker=0, nbytes=8)
    exported = worker.remote_export(owner, access="read")
    return owner, exported, worker.remote_import(exported, worker=1)


@pytest.mark.parametrize("grouped", [False, True], ids=["single", "group"])
def test_rejected_next_level_submission_releases_only_unused_host_buffers(grouped):
    with _mpi_buffer_session() as (other, peer), _mpi_buffer_session(expanded=True) as (worker, native):
        owner, _, foreign = _read_only_import(other, peer)
        target = worker.register(RemoteCallable("app:dispatch"), workers=[0, 1])
        worker._orch = Orchestrator(native, worker=worker)
        native._begin_run.return_value = 1
        active = worker.create_buffer(8)
        unused = worker.create_buffer(8)

        def graph(orch, _args, cfg):
            accepted = TaskArgs()
            accepted.add_tensor(active.tensor((8,), DataType.UINT8))
            orch.submit_next_level(target, accepted, cfg, worker=0)

            first = TaskArgs()
            first.add_tensor(active.tensor((8,), DataType.UINT8))
            first.add_tensor(unused.tensor((8,), DataType.UINT8))
            last = TaskArgs() if grouped else first
            last.add_tensor(RemoteTensorRef(foreign, shape=(8,), dtype=DataType.UINT8))
            with pytest.raises(ValueError, match="different Worker"):
                if grouped:
                    orch.submit_next_level_group(target, [first, last], cfg, workers=[0, 1])
                else:
                    orch.submit_next_level(target, first, cfg, worker=1)

        run = worker.submit(worker.register(graph, kind="orch"))
        try:
            native.submit_next_level.assert_called_once()
            native.submit_next_level_group.assert_not_called()
            worker.release_buffer(unused)
            with pytest.raises(BufferError, match="live CPU exports"):
                active.close()
        finally:
            run.result()
        worker.release_buffer(active)
        other.remote_release_import(foreign)
        other.remote_free(owner)


@pytest.mark.parametrize("level", [3, 4])
def test_mpi_buffer_from_previous_session_cannot_access_reused_id(level):
    with _mpi_buffer_session(level) as (first, _):
        stale = first.remote_malloc(worker=0, nbytes=8)

    with _mpi_buffer_session(level) as (second, native):
        current = second.remote_malloc(worker=0, nbytes=8)
        assert (stale._buffer_id, stale._generation) == (current._buffer_id, current._generation) == (1, 1)
        expected = ctypes.c_uint64(42)
        result = ctypes.c_uint64()
        second.remote_copy_to(current, expected, 8)
        with pytest.raises(ValueError, match="different.*session"):
            second.remote_copy_to(stale, ctypes.c_uint64(99), 8)
        with pytest.raises(ValueError, match="different.*session"):
            second.remote_copy_from(stale, result, 8)
        with pytest.raises(ValueError, match="different.*session"):
            second.remote_free(stale)
        native.remote_free.assert_not_called()
        second.remote_copy_from(current, result, 8)
        assert result.value == 42
        second.remote_free(current)


def test_mpi_buffer_rejects_forged_or_retargeted_allocation(monkeypatch):
    with _mpi_buffer_session() as (worker, native):
        buf = worker.remote_malloc(worker=0, nbytes=8)
        with pytest.raises(ValueError):
            worker.remote_free(copy.copy(buf))
        for field in ("_worker_slot", "_owner_slot", "_worker_id", "_owner_worker_id", "_buffer_id", "_generation"):
            with monkeypatch.context() as patch:
                patch.setattr(buf, field, getattr(buf, field) + 1)
                with pytest.raises(ValueError):
                    worker.remote_export(buf)
        native.remote_free.assert_not_called()
        native.remote_export.assert_not_called()
        worker.remote_free(buf)
        native.remote_free.assert_called_once_with(0, 1, 1)


def test_mpi_export_rejects_a_broader_grant():
    with _mpi_buffer_session() as (worker, native):
        owner = worker.remote_malloc(worker=0, nbytes=8)
        window = int(RemoteAddressSpace.REMOTE_WINDOW)
        profile = wire.DIRECT_MPI_TRANSPORT_PROFILE
        native.remote_export.return_value = (0, 1, 1, window, 2, 4, 1, 0, 1, 0, 3, profile, b"mapping")
        with pytest.raises(RuntimeError, match="export.*request"):
            worker.remote_export(owner, offset=2, nbytes=4, access="read")
        worker.remote_free(owner)


def test_mpi_unconfirmed_import_keeps_owner_until_teardown():
    with _mpi_buffer_session() as (worker, native):
        owner, exported, live = _read_only_import(worker, native)
        # A reply granting write access cannot confirm the requested read-only mapping.
        window = int(RemoteAddressSpace.REMOTE_WINDOW)
        native.remote_import.return_value = (1, 0, 1, 1, 8, window, 8, 0, 0, 8, 0, 3)
        with pytest.raises(RuntimeError, match="import.*request"):
            worker.remote_import(exported, worker=1)
        native.remote_release_import.assert_not_called()
        assert not live.released
        assert owner._live_import_refs == 2
        with pytest.raises(RuntimeError, match="no further work"):
            worker.remote_import(exported, worker=1)


def test_mpi_import_checks_owner_session_and_consumer_before_dispatch(monkeypatch):
    with _mpi_buffer_session() as (worker, native):
        handle = worker.register(RemoteCallable("app:dispatch"), workers=[0, 1])
        owner, exported, peer = _read_only_import(worker, native)
        assert (peer.worker_id, peer.owner_worker_id) == (1, 0)
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(peer, shape=(8,), dtype=DataType.UINT8))
        orch = Orchestrator(native, worker=worker)
        # A stale descriptor may outlive a change to the handle used to build it.
        wrong = TaskArgs()
        with monkeypatch.context() as patch:
            patch.setattr(peer, "_buffer_id", 2)
            wrong.add_tensor(RemoteTensorRef(peer, shape=(8,), dtype=DataType.UINT8))
        with pytest.raises(ValueError, match="descriptor"):
            orch.submit_next_level(handle, wrong, worker=1)
        with pytest.raises(ValueError, match="eligible remote worker"):
            orch.submit_next_level(handle, args, worker=0)
        with pytest.raises(ValueError, match="eligible remote worker"):
            orch.submit_next_level_group(handle, [args, TaskArgs()], workers=[0, 1])
        output = TaskArgs()
        output.add_tensor(RemoteTensorRef(peer, shape=(8,), dtype=DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        with pytest.raises(ValueError, match="requires write access"):
            orch.submit_next_level(handle, output, worker=1)
        native.submit_next_level.assert_not_called()
        native.submit_next_level_group.assert_not_called()

        with monkeypatch.context() as patch:
            patch.setattr(worker._mpi_direct_session, "session_id", 2)
            with pytest.raises(ValueError, match="different.*session"):
                worker.remote_import(exported, worker=1)
            with pytest.raises(ValueError, match="different.*session"):
                worker.remote_release_import(peer)
            with pytest.raises(ValueError, match="different.*session"):
                orch.submit_next_level_group(handle, [TaskArgs(), args], workers=[0, 1])
        native.remote_import.assert_called_once()
        native.remote_release_import.assert_not_called()
        worker.remote_free(owner)
        native.remote_free.assert_not_called()
        # Deferred release must use the allocation that originally entered the queue.
        with monkeypatch.context() as patch:
            patch.setattr(owner, "_buffer_id", 2)
            worker.remote_release_import(peer)
        native.remote_release_import.assert_called_once_with(1, 0, 1, 1, 7)
        native.remote_free.assert_called_once_with(0, 1, 1)


def test_mpi_controller_rejects_local_worker_added_after_attach():
    worker = Worker(level=4)
    worker._configure_mpi_direct(MpiDirectTopology.from_dict(_topology_dict()), 1, Mock())
    with pytest.raises(ValueError, match="local child workers"):
        worker.add_worker(Worker(level=3))


def test_controller_rechecks_local_children_before_starting_hierarchy(monkeypatch):
    worker = Worker(level=4)
    worker._configure_mpi_direct(MpiDirectTopology.from_dict(_topology_dict()), 1, Mock())
    worker._config["num_sub_workers"] = 1
    fork = Mock(side_effect=AssertionError("unsafe fork reached"))
    monkeypatch.setattr(os, "fork", fork)
    worker._startup_deadline = time.monotonic() + 5
    with pytest.raises(ValueError, match="local child workers"):
        worker._start_hierarchical()
    fork.assert_not_called()


def test_progress_failure_aborts_from_progress_owner_thread(monkeypatch):
    owner = threading.get_ident()
    world = Mock()
    world.Abort.side_effect = (
        lambda _code: pytest.fail("abort must run in the progress owner") if threading.get_ident() != owner else None
    )
    hub = Mock(poll_outbound=Mock(return_value=None), check_health=Mock(side_effect=RuntimeError("heartbeat lost")))
    monkeypatch.setattr(runtime_mod, "_receive_frame", lambda *_args: None)
    monkeypatch.setattr(runtime_mod.os, "_exit", Mock(side_effect=SystemExit(1)))
    progress = runtime_mod._ControllerProgress(SimpleNamespace(ANY_SOURCE=-1), world, hub)
    with pytest.raises(SystemExit):
        progress._run()
    hub.fail.assert_called_once()
    world.Abort.assert_called_once_with(1)


def test_l4_progress_leaves_coordinated_cleanup_to_supervisor(monkeypatch):
    reached_poll = threading.Event()
    failure_requested = threading.Event()
    cleanup_started = threading.Event()
    cleanup_finished = threading.Event()
    job_terminated = threading.Event()
    world = Mock()
    failure = Mock(spec=runtime_mod._RankFailureDrain, requested=failure_requested)
    receiver = Mock(wait_for_failure=failure_requested.wait, failure="nested L2 command failed")

    def snapshot():
        cleanup_started.set()
        return {
            rank: SimpleNamespace(rank=rank, sequence=2 if rank != 2 or cleanup_finished.is_set() else 1)
            for rank in range(4)
        }

    def poll(_timeout):
        reached_poll.set()
        assert failure_requested.wait(5)
        raise RuntimeError("supervisor requested coordinated cleanup")

    def terminate(_process):
        assert cleanup_finished.is_set()
        job_terminated.set()

    exit_rank = Mock()
    monkeypatch.setattr(runtime_mod.os, "_exit", exit_rank)
    monkeypatch.setattr(supervisor_mod, "_terminate_job", terminate)
    hub = Mock(poll_outbound=Mock(side_effect=poll))
    progress = runtime_mod._ControllerProgress(SimpleNamespace(ANY_SOURCE=-1), world, hub, failure=failure)
    supervisor = threading.Thread(
        target=supervisor_mod._wait_for_runtime_failure,
        args=(Mock(poll=Mock(return_value=None)), receiver, Mock(snapshot=snapshot), 5),
    )
    supervisor.start()
    progress.start()
    try:
        assert reached_poll.wait(5)
        failure_requested.set()
        assert cleanup_started.wait(5)
        progress.stop(5)
        assert not job_terminated.is_set()
        world.Abort.assert_not_called()
        exit_rank.assert_not_called()
    finally:
        failure_requested.set()
        cleanup_finished.set()
        supervisor.join(5)
    assert job_terminated.is_set()


def test_progress_drain_timeout_exits_without_concurrent_mpi_abort(monkeypatch):
    world = Mock()
    progress = runtime_mod._ControllerProgress(None, world, Mock())
    progress._thread = Mock(is_alive=Mock(return_value=True))
    monkeypatch.setattr(runtime_mod.os, "_exit", Mock(side_effect=SystemExit(1)))
    with pytest.raises(SystemExit):
        progress.stop(0.1)
    world.Abort.assert_not_called()


def test_subworker_rejects_callable_references_before_calling_python():
    args = wire.RemoteTaskArgsWire((), (), (), b"", callable_refs=(bytes(32),))
    with pytest.raises(ValueError, match="SubWorker.*callable references"):
        runtime_mod._execute_subworker_task(lambda _: pytest.fail("callable reference reached callback"), args)


def test_subworker_rejects_oversized_inline_input_before_calling_python():
    size = wire.MAX_INLINE_PAYLOAD_BYTES + 1
    args = wire.RemoteTaskArgsWire((), (), (), bytes(size))
    with pytest.raises(ValueError, match="SubWorker Host tensor staging"):
        runtime_mod._execute_subworker_task(lambda _: pytest.fail("oversized input reached callback"), args)


def _update_subworker_host_views(args):
    first, second, output, overlap = args
    assert overlap.buffer.readonly
    assert (struct.unpack_from("B", overlap.buffer)[0], struct.unpack_from("B", overlap.buffer, 4995)[0]) == (3, 42)
    assert first.byte_offset == 0
    assert second.byte_offset == 8
    assert struct.unpack_from("<qq", first.buffer) == (3, 5)
    struct.pack_into("<q", second.buffer, 0, 11)
    assert struct.unpack_from("<qq", first.buffer) == (3, 11)
    struct.pack_into("<q", output.buffer, 0, 17)
    struct.pack_into("<q", output.buffer, 16, 23)
    if args.scalar(0):
        raise ValueError("injected SUB error after changing a private Host copy " + "\u2603" * 5000)


def _forward_subworker_args(orch, args, _config):
    child = TaskArgs()
    child.add_tensor(args.tensor(0), TensorArgType.INOUT)
    orch.submit_sub(args.handle(0), child, worker=15)


def _increment_subworker_host_value(args):
    (value,) = struct.unpack_from("<q", args[0].buffer)
    struct.pack_into("<q", args[0].buffer, 0, value + 2)


def _cpu_subworker_transport_case(*, automatic, platform, transport, mpi):
    if platform is None:
        worker = Worker(level=3, num_sub_workers=1) if automatic else Worker(level=3, subworker_ids=[7])
    elif automatic:
        worker = Worker(level=3, platform=platform, l2_transport=transport, num_sub_workers=1)
    else:
        worker = Worker(level=3, platform=platform, l2_transport=transport, subworker_ids=[7])
    with worker:
        handle = worker.register(_increment_subworker_host_value)
        worker.init()
        assert (worker._mpi_direct_session is not None) is mpi
        assert bool(worker._sub_shms) is not mpi

        limit = wire.MAX_INLINE_PAYLOAD_BYTES
        large = worker.create_buffer(limit + 8)
        small = worker.create_buffer(8)
        try:
            with large.host_view() as view:
                struct.pack_into("<q", view, limit, 31)
            args = TaskArgs()
            args.add_tensor(large.tensor((1,), DataType.INT64, byte_offset=limit), TensorArgType.INOUT)

            def submit(orch, run_args, _cfg):
                orch.submit_sub(handle, run_args)

            submit_entry = worker.register(submit, kind="orch")
            if mpi:
                with pytest.raises(ValueError, match='1 MiB per-task.*l2_transport="mailbox"'):
                    worker.run(submit_entry, args=args)
            else:
                worker.run(submit_entry, args=args)
            with large.host_view() as view:
                assert struct.unpack_from("<q", view, limit) == (31 if mpi else 33,)

            with small.host_view() as view:
                struct.pack_into("<q", view, 0, 17)
            small_args = TaskArgs()
            small_args.add_tensor(small.tensor((1,), DataType.INT64), TensorArgType.INOUT)
            worker.run(submit_entry, args=small_args)
            with small.host_view() as view:
                assert struct.unpack_from("<q", view) == (19,)
        finally:
            worker.release_buffer(small)
            worker.release_buffer(large)


def _subworker_host_copy_case(*, nested, platform, automatic=False):
    level = 4 if nested else 3
    deployment = {"children": [{"subworker_ids": [15], "subworker_ips": [None]}]} if nested else None
    explicit_mpi = not nested and platform != "a2a3sim"
    transport = "mpi" if explicit_mpi else None
    subworker_ips = [None] if explicit_mpi else None
    if automatic:
        worker = Worker(
            level=level,
            platform=platform,
            deployment=deployment,
            l2_transport=transport,
            subworker_ips=subworker_ips,
            num_sub_workers=1,
        )
    else:
        worker = Worker(
            level=level,
            platform=platform,
            deployment=deployment,
            l2_transport=transport,
            subworker_ips=subworker_ips,
            subworker_ids=[0],
        )
    with worker:
        update = worker.register(_update_subworker_host_views, workers=[0])
        if nested:
            increment = worker.register(_increment_subworker_host_value)
            direct_only = worker.register(transfer, workers=[0])
            forward = worker.register(RemoteCallable("test_mpi_direct:_forward_subworker_args"), workers=[0])
        worker.init()
        assert worker._mpi_direct_session is not None
        assert not worker._sub_shms
        host = worker.create_buffer(40)
        oversize = worker.create_buffer(wire.MAX_INLINE_PAYLOAD_BYTES + 8)
        try:
            oversized_args = TaskArgs()
            oversized_args.add_tensor(oversize.tensor((1,), DataType.INT64, byte_offset=wire.MAX_INLINE_PAYLOAD_BYTES))
            with pytest.raises(ValueError, match="1 MiB per-task"):
                worker.run(
                    worker.register(lambda orch, _args, _cfg: orch.submit_sub(update, oversized_args), kind="orch")
                )
            with host.host_view() as data:
                struct.pack_into("<5q", data, 0, 3, 5, -7, 19, -11)

            overlap = bytearray([3]) * 4996
            overlap[-1] = 42

            def graph(orch, fail, cfg):
                args = TaskArgs()
                args.add_tensor(host.tensor((2,), DataType.INT64), TensorArgType.INPUT)
                args.add_tensor(host.tensor((1,), DataType.INT64, byte_offset=8), TensorArgType.INOUT)
                args.add_tensor(
                    host.tensor((2,), DataType.INT64, strides=(2,), byte_offset=16), TensorArgType.OUTPUT_EXISTING
                )
                view = worker.make_tensor_arg(overlap, shapes=(1000,) * 5, dtype=DataType.UINT8, strides=(1,) * 5)
                args.add_tensor(view, TensorArgType.NO_DEP)
                args.add_scalar(fail)
                orch.submit_sub(update, args)
                if nested and not fail:
                    child = TaskArgs()
                    child.add_tensor(host.tensor((1,), DataType.INT64, byte_offset=8), TensorArgType.INOUT)
                    child.add_handle(increment)
                    orch.submit_next_level(forward, child, cfg, worker=0)

            with pytest.raises(RuntimeError, match="injected SUB error"):
                worker.run(worker.register(lambda orch, _args, cfg: graph(orch, 1, cfg), kind="orch"))
            with host.host_view() as data:
                assert struct.unpack_from("<5q", data) == (3, 5, -7, 19, -11)
            run = worker.submit(worker.register(lambda orch, _args, cfg: graph(orch, 0, cfg), kind="orch"))
            try:
                if nested:
                    worker.unregister(direct_only)
                    with pytest.raises(RuntimeError, match="unretired run"):
                        worker.unregister(increment)
            finally:
                run.wait()
            if nested:
                worker.unregister(increment)
            with host.host_view() as data:
                assert struct.unpack_from("<5q", data) == (3, 13 if nested else 11, 17, 19, 23)
        finally:
            worker.release_buffer(oversize)
            worker.release_buffer(host)


def _a5_subworker_pool_case(directory):
    root = Path(directory)
    gate, entered = root / "gate", root / "entered"
    os.mkfifo(gate)
    os.mkfifo(entered)
    with (
        Worker(level=3, platform="a5sim", num_sub_workers=2, l2_transport="mpi") as worker,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
        os.fdopen(os.open(entered, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as started,
    ):
        handle = worker.register(transfer)
        worker.init()

        def graph(orch, _args, _config):
            blocked, fast = TaskCompletion(), TaskCompletion()
            slow_args = dict(result=str(root / "slow"), value=3, gate=str(gate), entered=str(entered))
            orch.submit_sub(handle, task_args(slow_args), completion=blocked)
            try:
                assert select.select([started], [], [], 5)[0] and started.read(1) == b"x"
                orch.submit_sub(handle, task_args(dict(result=str(root / "fast"), value=7)), completion=fast)
                assert fast.wait(5)
                assert not blocked.done
            finally:
                release.write(b"x")
            assert blocked.wait(5)

        worker.run(worker.register(graph, kind="orch"))
        assert (root / "fast").read_text() == "7"
        assert (root / "slow").read_text() == "3"


def _exit_after_subworker_update(args):
    struct.pack_into("<q", args[0].buffer, 0, 99)
    print("SubWorker exiting after private update", flush=True)
    os._exit(31)


def _subworker_disconnect_case():
    worker = Worker(
        level=3, platform="a2a3sim", subworker_ids=[8, 3], subworker_ips=[None, "127.0.0.1"], remote_session_timeout_s=5
    )
    disconnected = False
    try:
        target = worker.register(_exit_after_subworker_update, workers=[3])
        worker.init()
        host = worker.create_buffer(8)
        try:
            with host.host_view() as data:
                struct.pack_into("<q", data, 0, 41)
            args = TaskArgs()
            args.add_tensor(host.tensor((1,), DataType.INT64), TensorArgType.INOUT)
            with pytest.raises(RuntimeError):
                worker.run(
                    worker.register(lambda orch, _args, _cfg: orch.submit_sub(target, args, worker=3), kind="orch")
                )
            disconnected = True
            with host.host_view() as data:
                assert struct.unpack_from("<q", data) == (41,)
        finally:
            worker.release_buffer(host)
    finally:
        if disconnected:
            with pytest.raises(RuntimeError):
                worker.close()
        else:
            worker.close()


def _two_live_buffer_owners():
    def controller():
        return Worker(level=3, platform="a2a3sim", device_ids=[0], l2_transport="mpi")

    with controller() as left, controller() as right:
        left.init()
        right.init()
        first, second = left.create_buffer(4), right.create_buffer(4)
        a, b = left.device_memory(worker_id=0), right.device_memory(worker_id=0)
        x, y = a.malloc(6), b.malloc(6)
        assert first.identity.buffer_id == second.identity.buffer_id
        assert x._remote_ref == y._remote_ref
        assert x.identity.owner_instance_id != y.identity.owner_instance_id
        pairs = ((left, first, x, b"left"), (right, second, y, b"rght"))
        for worker, host, device, data in pairs:
            with host.host_view() as view:
                view[:] = data
            worker.copy_to(device, host, dst_offset=1)

        with pytest.raises(ValueError, match="created by this Worker"):
            right.copy_to(y, first, dst_offset=1)
        with pytest.raises(ValueError, match="created by this Worker"):
            right.copy_from(first, y, src_offset=1)
        with pytest.raises(ValueError, match="created by this Worker"):
            right.release_buffer(first)
        with pytest.raises(ValueError, match="not a live device allocation"):
            right.copy_to(x, second, dst_offset=1)
        with pytest.raises(ValueError, match="not a live device allocation"):
            right.copy_from(second, x, src_offset=1)
        with pytest.raises(ValueError, match="not a live device allocation"):
            b.free(x)

        for worker, host, device, data in pairs:
            with host.host_view() as view:
                assert bytes(view) == data
                view[:] = bytes(4)
            worker.copy_from(host, device, src_offset=1)
            with host.host_view() as view:
                assert bytes(view) == data
            worker.device_memory(worker_id=0).free(device)
            worker.release_buffer(host)


@pytest.mark.direct_mpi
def test_two_live_mpi_workers_isolate_colliding_buffer_ids(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_two_live_buffer_owners()")


def _run_mpi_subworker_case(expression):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).parent), env.get("PYTHONPATH", "")))
    result = subprocess.run(
        [sys.executable, "-c", f"import test_mpi_direct; test_mpi_direct.{expression}"],
        # MPICH can terminate the entire process group when a SubWorker disconnects.
        start_new_session=True,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


@pytest.mark.direct_mpi
@pytest.mark.parametrize(
    ("nested", "platform"),
    [(False, "a2a3sim"), (False, "a5sim"), (True, "a2a3"), (True, "a5sim")],
    ids=["l3", "l3-a5sim", "l4", "l4-a5sim"],
)
def test_mpi_subworker_copies_host_arguments_and_writes_back_only_on_success(nested, platform, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case(f"_subworker_host_copy_case(nested={nested!r}, platform={platform!r})")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU-only default transport policy")
@pytest.mark.parametrize("automatic", [False, True], ids=["explicit-ids", "automatic-count"])
@pytest.mark.parametrize(
    ("platform", "transport", "mpi"),
    [
        pytest.param(None, None, False, id="platform-omitted"),
        pytest.param("a2a3sim", None, True, marks=pytest.mark.direct_mpi, id="platform-declared"),
        pytest.param("a2a3sim", "mailbox", False, id="mailbox-override"),
    ],
)
def test_cpu_subworker_default_transport_and_host_limit(automatic, platform, transport, mpi, require_mpi):
    if mpi:
        require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case(
        f"_cpu_subworker_transport_case(automatic={automatic!r}, platform={platform!r}, "
        f"transport={transport!r}, mpi={mpi!r})"
    )


@pytest.mark.direct_mpi
def test_automatic_a3_mpi_cpu_pool_copies_host_arguments(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_subworker_host_copy_case(nested=False, platform='a2a3sim', automatic=True)")


@pytest.mark.direct_mpi
@pytest.mark.parametrize("grouped", [False, True], ids=["single", "group"])
def test_rejected_sub_submission_releases_only_unused_host_buffers(tmp_path, require_mpi, grouped):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case(f"_rejected_sub_submission_case({str(tmp_path)!r}, {grouped!r})")


def _rejected_sub_submission_case(directory, grouped):
    root = Path(directory)
    gate = root / "gate"
    os.mkfifo(gate)
    with (
        Worker(level=3, platform="a2a3sim", num_sub_workers=2, l2_transport="mpi") as worker,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
    ):
        handle = worker.register(transfer)
        worker.init()
        limit = wire.MAX_INLINE_PAYLOAD_BYTES
        active = worker.create_buffer(8)
        unused = worker.create_buffer(8)
        large = worker.create_buffer(limit + 8)

        def graph(orch, _args, _config):
            command = task_args(dict(result=str(root / "result"), value=3, gate=str(gate)))
            accepted = TaskArgs()
            accepted.add_tensor(active.tensor((1,), DataType.INT64), TensorArgType.INPUT)
            for index in range(command.scalar_count()):
                accepted.add_scalar(command.scalar(index))
            orch.submit_sub(handle, accepted)

            first = TaskArgs()
            first.add_tensor(active.tensor((1,), DataType.INT64), TensorArgType.INPUT)
            first.add_tensor(unused.tensor((1,), DataType.INT64), TensorArgType.INPUT)
            last = TaskArgs() if grouped else first
            last.add_tensor(large.tensor((1,), DataType.INT64, byte_offset=limit), TensorArgType.INPUT)
            with pytest.raises(ValueError, match="1 MiB per-task"):
                if grouped:
                    orch.submit_sub_group(handle, [first, last])
                else:
                    orch.submit_sub(handle, first)

        run = worker.submit(worker.register(graph, kind="orch"))
        try:
            worker.release_buffer(unused)
            worker.release_buffer(large)
            with pytest.raises(BufferError, match="live CPU exports"):
                active.close()
        finally:
            release.write(b"x")
            run.result()
        worker.release_buffer(active)


@pytest.mark.direct_mpi
def test_a5_mpi_subworker_pool_dispatches_to_the_idle_rank(tmp_path, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case(f"_a5_subworker_pool_case({str(tmp_path)!r})")


@pytest.mark.direct_mpi
def test_mpi_subworker_disconnect_preserves_host_data_and_reports_unknown_cleanup(require_mpi):
    require_mpi(native=True, default_mpich=True)
    output = _run_mpi_subworker_case("_subworker_disconnect_case()")
    assert "SubWorker exiting after private update" in output, output
    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in output.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    assert any(r["role"] == "SUB" and r["worker_id"] == 3 and r["cleanup"] == "unknown" for r in reports), output


def test_executor_cleanup_closes_worker_when_channel_close_fails(monkeypatch):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    channel = Mock(close=Mock(side_effect=RuntimeError("heartbeat failed")))
    worker = Mock()
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", Mock(return_value=channel))
    monkeypatch.setattr(remote_l3_session, "_run_command_loop", lambda *_args, **_kwargs: None)

    with pytest.raises(RuntimeError, match="heartbeat failed"):
        runtime_mod._run_executor(None, None, topology, 1, topology.executors[0], worker)

    channel.close.assert_called_once()
    worker.close.assert_called_once()


@pytest.mark.parametrize("loop_release_fails", [False, True])
def test_executor_reports_release_failures_before_returning_nonzero(monkeypatch, loop_release_fails):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    channel = Mock(shutdown_observed=True)
    reporter = Mock()
    worker = Mock(close=Mock(side_effect=RuntimeError("worker release failed")))
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", Mock(return_value=channel))

    def loop(*_args, cleanup_errors, cancellation):
        if loop_release_fails:
            cleanup_errors.append(RuntimeError("buffer release failed"))

    monkeypatch.setattr(remote_l3_session, "_run_command_loop", loop)
    assert runtime_mod._run_executor(None, None, topology, 1, topology.executors[0], worker, reporter) == 1
    failures = reporter.finish.call_args.args[0]
    assert any("worker release failed" in detail for detail in failures)
    assert any("buffer release failed" in detail for detail in failures) == loop_release_fails
    channel.close.assert_called_once()


def test_executor_preserves_fatal_loop_error_and_still_reports_close_result(monkeypatch):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    channel = Mock(shutdown_observed=False)
    reporter = Mock()
    worker = Mock(close=Mock(side_effect=RuntimeError("release failed")))
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", Mock(return_value=channel))
    monkeypatch.setattr(remote_l3_session, "_run_command_loop", Mock(side_effect=ValueError("bad frame")))
    with pytest.raises(ValueError, match="bad frame"):
        runtime_mod._run_executor(None, None, topology, 1, topology.executors[0], worker, reporter)
    assert len(reporter.finish.call_args.args[0]) == 1
    assert "release failed" in reporter.finish.call_args.args[0][0]


def test_executor_reports_unconfirmed_provider_cleanup_without_finalizing_device(monkeypatch):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    worker, reporter, channel = Mock(), Mock(), Mock()
    error = RuntimeError("MPI job is closing")
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", Mock(return_value=channel))

    def loop(*_args, cleanup_errors, **_kwargs):
        cleanup_errors.append(remote_l3_session.ProviderRegionDrainUnconfirmed("Host unmap not acknowledged"))
        raise error

    monkeypatch.setattr(remote_l3_session, "_run_command_loop", loop)
    with pytest.raises(RuntimeError, match="MPI job is closing"):
        runtime_mod._run_executor(None, None, topology, 1, topology.executors[0], worker, reporter)
    worker.close.assert_not_called()
    assert "Host unmap not acknowledged" in reporter.finish.call_args.args[0][0]
    channel.close.assert_called_once()


@pytest.mark.parametrize("external_controller", [False, True])
def test_nested_l3_reports_heartbeat_reader_failure_to_external_supervisor(monkeypatch, external_controller):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    error = RuntimeError("timed out waiting for HEALTH frame")
    channel = Mock(_health_error=error)
    worker, reporter = Mock(), Mock()
    failure = Mock(requested=threading.Event())
    progress = Mock(external_controller=external_controller)
    monkeypatch.setattr(runtime_mod, "_ExecutorChannel", lambda *_args, **_kwargs: channel)
    monkeypatch.setattr(remote_l3_session, "_run_command_loop", Mock(side_effect=error))

    with pytest.raises(RuntimeError, match="timed out waiting for HEALTH frame"):
        runtime_mod._run_executor(
            SimpleNamespace(Exception=OSError),
            None,
            topology,
            1,
            topology.executors[0],
            worker,
            reporter,
            failure=failure,
            parent_progress=progress,
        )

    if external_controller:
        failure.request.assert_called_once_with(error)
    else:
        failure.request.assert_not_called()
    worker.close.assert_called_once()
    reporter.finish.assert_called_once_with([])


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("queued", [False, True])
def test_l2_checks_queued_cancel_before_first_wait(monkeypatch, staged, queued):
    from simpler.remote_l3_protocol import FrameHeader, FrameType, encode_frame  # noqa: PLC0415

    spec = MpiDirectTopology.from_dict(_topology_dict()).executors[0]
    channel = runtime_mod._ExecutorChannel(None, None, spec, 1, 1.0)
    status = SimpleNamespace(Get_tag=lambda: runtime_mod.COMMAND_REQUEST_TAG)
    future = encode_frame(FrameHeader(FrameType.TASK_STAGE, 1, 0, 19), b"future")
    cancel = encode_frame(FrameHeader(FrameType.PEER_CANCEL, 1, 0, 7), b"")
    incoming = iter([(status, future)] * int(queued) + [(status, cancel)])
    monkeypatch.setattr(runtime_mod, "_receive_frame", lambda *_args: next(incoming, None))
    worker, run, signal = Mock(), Mock(), Mock()
    worker._submit_cancellable_l2.return_value = run, signal
    events = []
    signal.side_effect = lambda: events.append("cancel")
    run.wait.side_effect = lambda **_kwargs: events.append("wait")
    options = {"staged_run": (run, signal), "activate": lambda: events.append("activate")} if staged else {}
    channel.run_l2_task(worker, None, None, None, 7, stage_command=Mock(), **options)
    if staged:
        assert events == ["cancel", "activate", "wait"]
    else:
        assert worker._submit_cancellable_l2.call_args.kwargs == {"cancel_requested": True}
        assert events == ["wait"]
    if queued:
        assert channel.receive_frame() == wire.decode_frame(future)


def test_heartbeat_failure_requests_cancellation_before_propagating():
    topology = MpiDirectTopology.from_dict(_topology_dict())
    channel = runtime_mod._ExecutorChannel(None, None, topology.executors[0], 1, 1.0)
    run, request_cancel = Mock(), Mock()
    worker = Mock()
    worker._submit_cancellable_l2.return_value = (run, request_cancel)

    def timeout(**_kwargs):
        channel._health_error = OSError("heartbeat lost")
        raise TimeoutError

    run.wait.side_effect = timeout
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime_mod, "_receive_frame", lambda *_args: None)
        with pytest.raises(RuntimeError, match="executor heartbeat failed"):
            channel.run_l2_task(worker, None, None, None, 7)
    request_cancel.assert_called_once_with()
    assert worker._submit_cancellable_l2.call_args.kwargs == {"cancel_requested": False}


@pytest.mark.parametrize("message", [runtime_mod._RUNTIME_FAILURE, "real progress failure"])
def test_nested_heartbeat_distinguishes_coordinated_stop_from_transport_failure(message):
    spec = MpiDirectTopology.from_dict(_topology_dict()).executors[0]
    progress = Mock(draining_failure=True)
    progress.receive_from_parent.side_effect = RuntimeError(message)
    channel = runtime_mod._ExecutorChannel(None, None, spec, 1, 0.1, cancellation=Mock(), parent_progress=progress)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(channel._health_activity, "wait", Mock())
        channel._health_loop()
    if message == runtime_mod._RUNTIME_FAILURE:
        channel.close()
    else:
        with pytest.raises(RuntimeError, match="executor heartbeat failed"):
            channel.close()


def test_executor_discards_late_peer_cancel_before_domain_cleanup(monkeypatch):
    from simpler.remote_l3_protocol import ControlName, FrameHeader, FrameType, encode_frame  # noqa: PLC0415

    topology = MpiDirectTopology.from_dict(_topology_dict())
    channel = runtime_mod._ExecutorChannel(None, None, topology.executors[0], 1, 1.0)
    status = SimpleNamespace(Get_tag=lambda: runtime_mod.COMMAND_REQUEST_TAG)
    task = encode_frame(FrameHeader(FrameType.TASK, 1, 0, 7), b"")
    cancel = encode_frame(FrameHeader(FrameType.PEER_CANCEL, 1, 0, 7), b"")
    control = encode_frame(FrameHeader(FrameType.CONTROL, 1, 0, 8), struct.pack("<III", ControlName.UNMAP_DOMAIN, 1, 0))
    received = iter((task, cancel, control))
    monkeypatch.setattr(runtime_mod, "_receive_frame", lambda *_args: (status, next(received)))

    assert channel.receive_frame() == wire.decode_frame(task)
    assert channel.receive_frame() == wire.decode_frame(control)


def test_executor_drains_queued_cancels_during_task_before_first_heartbeat(monkeypatch):
    from simpler.remote_l3_protocol import FrameHeader, FrameType, encode_frame  # noqa: PLC0415

    topology = MpiDirectTopology.from_dict(_topology_dict())
    cancel, done = Mock(), threading.Event()
    channel = runtime_mod._ExecutorChannel(None, None, topology.executors[0], 1, 60.0, cancellation=cancel)
    task = encode_frame(FrameHeader(FrameType.TASK, 1, 0, 7), b"")
    pending = [encode_frame(FrameHeader(FrameType.CANCEL_TASK, 1, 0, n), b"") for n in (6, 7)]
    received = []
    waits = Mock(wraps=channel._health_activity.wait)
    monkeypatch.setattr(channel._health_activity, "wait", waits)

    def receive(_mpi, _world, _source, tag=None):
        if tag is None:
            return SimpleNamespace(Get_tag=lambda: runtime_mod.COMMAND_REQUEST_TAG), task
        return (None, pending.pop(0)) if pending else None

    def accept(frame, session, worker):
        received.append((frame.header.sequence, waits.call_count))
        if frame.header.sequence == 7:
            done.set()

    monkeypatch.setattr(runtime_mod, "_receive_frame", receive)
    cancel.accept_frame.side_effect = accept
    send = Mock()
    monkeypatch.setattr(channel, "_send", send)
    channel._start_health()
    try:
        assert channel.receive_frame() == wire.decode_frame(task)
        assert done.wait(2)
        assert [n for n, _ in received] == [6, 7]
        assert received[0][1] == received[1][1]
        send.assert_not_called()
    finally:
        channel.close()


@pytest.mark.parametrize("bad_identity", [False, True])
def test_executor_acknowledges_shutdown_only_after_frame_identity_validation(monkeypatch, bad_identity):
    from simpler.remote_l3_protocol import FrameHeader, FrameType, encode_frame  # noqa: PLC0415

    topology = MpiDirectTopology.from_dict(_topology_dict())
    reporter = Mock()
    channel = runtime_mod._ExecutorChannel(None, None, topology.executors[0], 1, 1.0, reporter)
    frame = encode_frame(FrameHeader(FrameType.SHUTDOWN, 2 if bad_identity else 1, 0, 0), b"")
    status = SimpleNamespace(Get_tag=lambda: runtime_mod.LIFECYCLE_TAG)
    monkeypatch.setattr(runtime_mod, "_receive_frame", lambda *_args: (status, frame))
    if bad_identity:
        with pytest.raises(RuntimeError, match="identity mismatch"):
            channel.receive_frame()
        reporter.begin.assert_not_called()
        assert not channel.shutdown_observed
    else:
        assert channel.receive_frame() == wire.decode_frame(frame)
        reporter.begin.assert_called_once_with(command="observed")
        assert channel.shutdown_observed


@pytest.mark.parametrize("transport_fails", [False, True])
def test_controller_reports_own_close_separately_from_executor_receipt(transport_fails):
    context = runtime_mod.MpiDirectControllerContext.__new__(runtime_mod.MpiDirectControllerContext)
    context._closed = False
    context.topology = MpiDirectTopology.from_dict(_topology_dict())
    context._cleanup_reporter = Mock()
    context._workers = [Mock(close=Mock(side_effect=RuntimeError("L4 release failed"))), Mock()]
    context._hub = Mock(all_routes_shutdown=True)
    context._progress = Mock()
    if transport_fails:
        context._progress.stop.side_effect = RuntimeError("progress failed")
    expected = RuntimeError if transport_fails else runtime_mod._MpiDirectCleanupError
    with pytest.raises(expected, match="L4 close encountered"):
        context.close()
    context._cleanup_reporter.begin.assert_called_once_with(command="not_observed")
    assert "L4 release failed" in context._cleanup_reporter.finish.call_args.args[0][0]
    assert len(context._cleanup_reporter.finish.call_args.args[0]) == (2 if transport_fails else 1)
    context._hub.close.assert_called_once()
    context._workers[1].close.assert_called_once()
    context.close()
    context._cleanup_reporter.finish.assert_called_once()


def test_executor_receive_does_not_sleep_on_dispatch_path(monkeypatch):
    topology = MpiDirectTopology.from_dict(_topology_dict())

    mpi = SimpleNamespace(ANY_TAG=-1, BYTE=object(), Status=SimpleNamespace)

    class EmptyWorld:
        def improbe(self, **_kwargs):
            channel._health_error = RuntimeError("stop probe")

    channel = runtime_mod._ExecutorChannel(mpi, EmptyWorld(), topology.executors[0], 1, 1.0)
    sleep = Mock()
    monkeypatch.setattr(runtime_mod.time, "sleep", sleep)
    with pytest.raises(RuntimeError, match="executor heartbeat failed"):
        channel.receive_frame()

    sleep.assert_not_called()


def test_controller_progress_does_not_sleep_on_dispatch_path(monkeypatch):
    mpi = SimpleNamespace(ANY_SOURCE=-1, ANY_TAG=-1, BYTE=object(), Status=SimpleNamespace)

    class EmptyWorld:
        probes = 0

        def improbe(self, **_kwargs):
            self.probes += 1
            if self.probes == 2:
                progress._stop.set()

    hub = SimpleNamespace(
        pending_frame_bytes=0, check_health=lambda _timeout: None, poll_outbound=lambda _timeout: None
    )
    progress = runtime_mod._ControllerProgress(mpi, EmptyWorld(), hub)
    sleep = Mock()
    monkeypatch.setattr(runtime_mod.time, "sleep", sleep)
    progress._run()

    sleep.assert_not_called()


def test_controller_drains_last_heartbeat_before_shutdown_echo(monkeypatch):
    from simpler.remote_l3_protocol import FrameHeader, FrameType, encode_frame  # noqa: PLC0415

    shutdown = encode_frame(FrameHeader(FrameType.SHUTDOWN, 1, 0, 0), b"")
    health = encode_frame(FrameHeader(FrameType.HEALTH, 1, 0, 17), b"")
    mpi = SimpleNamespace(ANY_SOURCE=-1, BYTE=object())
    world = Mock(Isend=Mock(return_value=Mock(Test=Mock(return_value=True))))
    hub = Mock(pending_frame_bytes=1)
    hub.poll_outbound.side_effect = [
        (1, 1, SimpleNamespace(value=runtime_mod.LIFECYCLE_TAG), shutdown),
        None,
        None,
        None,
    ]
    hub.complete_outbound.side_effect = lambda _ticket: setattr(hub, "pending_frame_bytes", 0)

    def status(tag):
        return SimpleNamespace(Get_source=lambda: 1, Get_tag=lambda: tag)

    receive = Mock(
        side_effect=[
            None,
            None,
            (status(runtime_mod.HEALTH_TAG), health),
            (status(runtime_mod.LIFECYCLE_TAG), shutdown),
        ]
    )
    monkeypatch.setattr(runtime_mod, "_receive_frame", receive)
    monkeypatch.setattr(runtime_mod.os, "_exit", Mock(side_effect=RuntimeError("unexpected progress abort")))
    progress = runtime_mod._ControllerProgress(mpi, world, hub)
    progress._stop.set()
    progress._run()
    assert receive.call_count == 4
    hub.deliver.assert_called_once_with(1, runtime_mod.HEALTH_TAG, health)


@pytest.mark.parametrize("pending_send", [False, True])
def test_controller_drains_all_rank_echoes_and_pending_sends(monkeypatch, pending_send):
    from simpler.remote_l3_protocol import FrameHeader, FrameType, encode_frame  # noqa: PLC0415

    frames = [encode_frame(FrameHeader(FrameType.SHUTDOWN, 1, worker, 0), b"") for worker in (0, 1)]
    mpi = SimpleNamespace(ANY_SOURCE=-1, BYTE=object())
    hub = Mock(pending_frame_bytes=2)
    hub.poll_outbound.side_effect = [
        (1, 1, SimpleNamespace(value=runtime_mod.LIFECYCLE_TAG), frames[0]),
        (2, 2, SimpleNamespace(value=runtime_mod.LIFECYCLE_TAG), frames[1]),
        None,
        None,
        None,
        None,
        None,
    ]
    hub.complete_outbound.side_effect = lambda _ticket: setattr(hub, "pending_frame_bytes", hub.pending_frame_bytes - 1)

    def inbound(rank, frame):
        status = SimpleNamespace(Get_source=lambda: rank, Get_tag=lambda: runtime_mod.LIFECYCLE_TAG)
        return status, frame

    received = Mock(
        side_effect=[
            None,
            None,
            inbound(3, frames[0]),
            inbound(1, frames[1]),
            inbound(2, frames[1]),
            inbound(1, frames[0]),
            None,
        ]
    )
    first = Mock(Test=Mock(return_value=True))
    second = Mock(Test=lambda: not pending_send or received.call_count >= 6)
    world = Mock(Isend=Mock(side_effect=[first, second]))
    monkeypatch.setattr(runtime_mod, "_receive_frame", received)
    monkeypatch.setattr(runtime_mod.os, "_exit", Mock(side_effect=RuntimeError("unexpected progress abort")))
    progress = runtime_mod._ControllerProgress(mpi, world, hub)
    progress._stop.set()
    progress._run()
    assert received.call_count == (7 if pending_send else 6)
    assert hub.complete_outbound.call_args_list == [call(1), call(2)]
    assert hub.deliver.call_args_list == [
        call(3, runtime_mod.LIFECYCLE_TAG, frames[0]),
        call(1, runtime_mod.LIFECYCLE_TAG, frames[1]),
    ]


@pytest.mark.parametrize("heartbeat", ["healthy", "stuck", "failed"])
def test_executor_shutdown_echo_follows_received_frame_and_heartbeat_join(monkeypatch, heartbeat):
    from simpler.remote_l3_protocol import FrameHeader, FrameType, encode_frame  # noqa: PLC0415

    topology = MpiDirectTopology.from_dict(_topology_dict())
    channel = runtime_mod._ExecutorChannel(None, None, topology.executors[0], 1, 1.0)
    frame = encode_frame(FrameHeader(FrameType.SHUTDOWN, 1, 0, 0), b"")
    status = SimpleNamespace(Get_tag=lambda: runtime_mod.LIFECYCLE_TAG)
    monkeypatch.setattr(runtime_mod, "_receive_frame", lambda *_args: (status, frame))
    assert channel.receive_frame() == wire.decode_frame(frame)
    events = []
    channel._health_thread = Mock(
        is_alive=Mock(return_value=heartbeat == "stuck"), join=lambda _timeout: events.append("joined")
    )
    if heartbeat == "failed":
        channel._health_error = RuntimeError("send failed")
    send = Mock(side_effect=lambda *_args: events.append("sent"))
    monkeypatch.setattr(channel, "_send", send)
    if heartbeat != "healthy":
        with pytest.raises(RuntimeError, match="heartbeat"):
            channel.close()
        assert events == ["joined"]
        send.assert_not_called()
        return
    channel.close()
    channel.close()
    assert events == ["joined", "sent", "joined"]
    send.assert_called_once_with(frame, runtime_mod.LIFECYCLE_TAG)


def test_mpi_vendor_family_matches_supported_launchers():
    assert _mpi_vendor_family("Open MPI") == "openmpi"
    assert _mpi_vendor_family("MPICH") == "mpich"
    assert _mpi_vendor_family("MVAPICH2") == "mpich"
    with pytest.raises(RuntimeError, match="unsupported mpi4py MPI vendor"):
        _mpi_vendor_family("unknown")


def test_direct_mpi_tags_are_small_fixed_lanes():
    assert tuple(int(tag) for tag in MpiDirectTag) == (1, 2, 3, 4)


def test_direct_mpi_wire_constants_match_native(monkeypatch):
    native = pytest.importorskip("_task_interface")
    from simpler.mpi_direct_protocol import _assert_native_wire_constants  # noqa: PLC0415

    _assert_native_wire_constants()
    monkeypatch.setattr(native, "_REMOTE_FRAME_HEADER_BYTES", 1)
    with pytest.raises(RuntimeError, match="frame limits mismatch"):
        _assert_native_wire_constants()


def test_controller_preserves_original_error_when_teardown_also_fails(monkeypatch):
    class Context:
        def close(self):
            raise RuntimeError("secondary close failure")

    def controller(_context):
        raise ValueError("original controller failure")

    monkeypatch.setattr(runtime_mod, "MpiDirectControllerContext", lambda *_args, **_kwargs: Context())
    monkeypatch.setattr(runtime_mod, "_load_controller", lambda _target: controller)
    with pytest.raises(ValueError, match="original controller failure"):
        runtime_mod._run_controller(None, None, MpiDirectTopology.from_dict(_topology_dict()), 1, "controller")


@pytest.mark.parametrize("health_timeout", [None, 1.0])
def test_topology_rejects_heartbeat_at_health_timeout(health_timeout):
    data = _topology_dict()
    data["heartbeat_interval_s"] = data["session_timeout_s"] if health_timeout is None else health_timeout
    data["health_timeout_s"] = health_timeout
    with pytest.raises(ValueError, match="heartbeat_interval_s must be shorter"):
        MpiDirectTopology.from_dict(data)


@pytest.mark.parametrize("health_timeout", [0.0, float("nan"), float("inf")])
def test_topology_rejects_invalid_health_timeout(health_timeout):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    with pytest.raises(ValueError, match="health_timeout_s must be a positive finite number"):
        replace(topology, health_timeout_s=health_timeout).validate()
    with pytest.raises(ValueError, match="health_timeout_s must be a positive finite number"):
        MpiDirectTopology.from_dict({**_topology_dict(), "health_timeout_s": health_timeout})


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan")])
def test_direct_mpi_rejects_invalid_remote_session_timeout_before_startup(timeout):
    with Worker(level=4, remote_session_timeout_s=timeout) as worker:
        worker._configure_mpi_direct(MpiDirectTopology.from_dict(_topology_dict()), 1, Mock())
        with pytest.raises(ValueError, match="remote_session_timeout_s must be a positive finite number"):
            worker.init()
        assert worker._worker is None


@pytest.mark.parametrize("session_timeout, health_timeout, command_timeout", [(5.0, 2.0, 3.0), (0.5, 5.0, 0.5)])
def test_health_timeout_is_independent_of_native_command_timeout(
    monkeypatch, session_timeout, health_timeout, command_timeout
):
    topology = MpiDirectTopology.from_dict(
        {**_topology_dict(), "session_timeout_s": session_timeout, "health_timeout_s": health_timeout}
    )
    progress = Mock()
    monkeypatch.setattr(runtime_mod, "_ControllerProgress", progress)
    mpi, world = Mock(), Mock()
    context = runtime_mod.MpiDirectControllerContext(mpi, world, topology, 91)
    worker = Worker(level=4, remote_session_timeout_s=3.0)
    native = Mock()
    try:
        context.attach(worker)
        worker._worker = native
        worker._activate_mpi_direct_workers(time.monotonic() + 5)
        progress.assert_called_once_with(mpi, world, context._hub, health_timeout, failure=None)
        assert native.add_remote_l3_mpi.call_count == len(topology.executors)
        assert all(call.args[-2:] == (command_timeout, 3) for call in native.add_remote_l3_mpi.call_args_list)
        assert all(
            call.kwargs == {"local_host": True, "stage_l3_host_buffers": False, "stage_l2_host_none": False}
            for call in native.add_remote_l3_mpi.call_args_list
        )
    finally:
        worker._worker = None
        worker.close()
        context._hub.close()


def test_fork_fd_snapshot_does_not_close_a_reused_descriptor(tmp_path):
    from simpler.worker import _close_fork_child_fds  # noqa: PLC0415

    first = os.open(tmp_path / "launcher", os.O_CREAT | os.O_RDWR, 0o600)
    replacement = os.open(tmp_path / "worker", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        snapshot = dict(runtime_mod._open_fds())
        os.dup2(replacement, first)
        _close_fork_child_fds(((first, snapshot[first]),))
        assert os.fstat(first).st_ino == os.fstat(replacement).st_ino
        _close_fork_child_fds(((replacement, snapshot[replacement]),))
        with pytest.raises(OSError):
            os.fstat(replacement)
    finally:
        for fd in (first, replacement):
            try:
                os.close(fd)
            except OSError:
                pass


def _copy_window_bytes(args):
    source, *owner_views, target = args
    assert source.buffer.readonly
    assert source.byte_offset == target.byte_offset == 1
    assert struct.unpack_from("BB", source.buffer) == (2, 3)
    struct.pack_into("<H", target.buffer, 0, struct.unpack_from("<H", source.buffer)[0])
    expected = (2, 2) if args.scalar(0) == 2 else (2, 3)
    assert struct.unpack_from("BB", source.buffer) == expected
    for view in owner_views:
        assert struct.unpack_from("BB", view.buffer) == expected


def _forward_peer_windows(orch, args, _config):
    from simpler.buffer import AccessMode, ImportContext, ImportRegistry  # noqa: PLC0415
    from simpler.comm_endpoints import HOST_CPU  # noqa: PLC0415
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    source, target = args.tensor(0), args.tensor(args.tensor_count() - 1)
    assert source.buffer.access == AccessMode.READ and target.buffer.access == AccessMode.WRITE
    assert args.tag(args.tensor_count() - 1) == TensorArgType.OUTPUT_EXISTING
    assert source.buffer.nbytes == target.buffer.nbytes == 4
    assert source.byte_offset == target.byte_offset == 1
    windows = orch._worker._mpi_host_windows
    origin = windows[source.buffer.identity].origin
    assert (source.buffer.window_origin, target.buffer.window_origin) == (1, args.scalar(4))
    assert origin[2:] == (0, 10)
    assert windows[target.buffer.identity].origin == origin
    if args.tensor_count() == 3:
        # On the owner, child dependencies must match ordinary views of the allocation.
        assert origin[0] == args.tensor(1).buffer.identity
    with closing(ImportRegistry(ImportContext(deployment=HOST_CPU))) as imports:
        assert imports.materialize(source.buffer).base != imports.materialize(target.buffer).base
    with pytest.raises(ValueError, match="access"):
        TaskArgs().add_tensor(target, TensorArgType.INPUT)

    digest = b"".join(args.scalar(i).to_bytes(8, "little") for i in range(4)).hex()
    copy = get_inner_handle(digest)
    with pytest.raises(ValueError, match="access"):
        invalid = TaskArgs()
        invalid.add_tensor(source, TensorArgType.NO_DEP)
        orch.submit_sub(copy, invalid, worker=15)
    child = TaskArgs()
    child.add_tensor(source, TensorArgType.INPUT)
    if args.tensor_count() == 3:
        child.add_tensor(args.tensor(1), TensorArgType.INPUT)
    child.add_tensor(target, TensorArgType.OUTPUT_EXISTING)
    child.add_scalar(target.buffer.window_origin)
    orch.submit_sub(copy, child, worker=15)


@pytest.mark.direct_mpi
@pytest.mark.parametrize("owner_id", [0, 1])
@pytest.mark.parametrize("dst_start", [5, 2], ids=["disjoint", "overlap"])
def test_forward_windows_of_one_allocation_to_subworker(require_mpi, owner_id, dst_start):
    require_mpi(native=True, default_mpich=True)
    deployment = {"children": [{"num_sub_workers": 1}, {"subworker_ids": [15], "subworker_ips": [None]}]}
    with Worker(level=4, platform="a2a3sim", deployment=deployment) as worker:
        copy = worker.register(_copy_window_bytes)
        forward = worker.register(RemoteCallable("tests.ut.py.test_mpi_direct:_forward_peer_windows"), workers=[1])
        worker.init()
        owner = worker.remote_malloc(worker=owner_id, nbytes=10)
        data = (ctypes.c_ubyte * 10)(*range(10))
        worker.remote_copy_to(owner, data, 10)
        src = worker.remote_import(worker.remote_export(owner, offset=1, nbytes=4), worker=1, access="read")
        dst = worker.remote_import(worker.remote_export(owner, offset=dst_start, nbytes=4), worker=1, access="write")

        def dispatch(orch, _args, config):
            task = TaskArgs()
            task.add_tensor(RemoteTensorRef(src, offset=1, shape=(2,), dtype=DataType.UINT8))
            if owner_id == 1:
                task.add_tensor(RemoteTensorRef(owner, offset=2, shape=(2,), dtype=DataType.UINT8))
            task.add_tensor(
                RemoteTensorRef(dst, offset=1, shape=(2,), dtype=DataType.UINT8), TensorArgType.OUTPUT_EXISTING
            )
            for offset in range(0, len(copy.digest), 8):
                task.add_scalar(int.from_bytes(copy.digest[offset : offset + 8], "little"))
            task.add_scalar(dst_start)
            orch.submit_next_level(forward, task, config, worker=1)

        worker.run(worker.register(dispatch, kind="orch"))
        worker.remote_release_import(src)
        worker.remote_release_import(dst)
        worker.remote_copy_from(owner, data, 10)
        expected = list(range(10))
        expected[dst_start + 1 : dst_start + 3] = [2, 3]
        assert list(data) == expected
        worker.remote_free(owner)


def _check_read_only_window(_orch, args, _config):
    from simpler.buffer import AccessMode, ImportContext, ImportRegistry, MappedArg  # noqa: PLC0415
    from simpler.comm_endpoints import HOST_CPU  # noqa: PLC0415
    from simpler.task_interface import ArgDirection, TensorTransfer, _validate_host_control_access  # noqa: PLC0415

    tensor = args.tensor(0)
    assert tensor.buffer.access == AccessMode.READ
    assert tensor.buffer.nbytes == 4 and tensor.byte_offset == 1
    for tag in (TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.OUTPUT, TensorArgType.NO_DEP):
        with pytest.raises(ValueError, match="access"):
            TaskArgs().add_tensor(tensor, tag)
    with pytest.raises(ValueError, match="extends past"):
        tensor.buffer.tensor((1,), DataType.UINT8, byte_offset=4)
    window = tensor.buffer.tensor((4,), DataType.UINT8)
    child = TaskArgs()
    child.add_tensor(window, TensorArgType.INPUT, transfer=TensorTransfer.H2D)
    # An INPUT tag must not let a CHIP callable write the read-only window.
    writer = ChipCallable.build(signature=[ArgDirection.OUT], func_name="write", binary=b"x", children=[])
    with pytest.raises(ValueError, match="HOST/H2D.*grant"):
        _validate_host_control_access(writer, child)
    with closing(ImportRegistry(ImportContext(deployment=HOST_CPU))) as imports:
        imported = imports.materialize(tensor.buffer)
        assert ctypes.string_at(imported.base + tensor.byte_offset, 2) == bytes((args.scalar(0), 44))
        mapped = MappedArg(imported, window.byte_offset, window.shapes, window.strides, window.dtype)
        with mapped.buffer as data:
            assert data.readonly
            assert bytes(data) == bytes((42, args.scalar(0), 44, 45))


@pytest.mark.direct_mpi
def test_two_live_mpi_trees_reject_foreign_allocations_and_imports(require_mpi):
    require_mpi(native=True, default_mpich=True)

    sub = WorkerSpec(kind="sub")
    tree = WorkerSpec(
        4,
        children=[
            WorkerSpec(3, name="prefill", worker_id=25, children=[sub]),
            WorkerSpec(3, name="decode", worker_id=7, children=[sub]),
        ],
    )

    def controller():
        return Worker(tree, platform="a2a3sim", transport="mpi")

    with controller() as left, controller() as right:
        target = right.register(_check_read_only_window, kind="orch", children=right.topology.workers)
        left.init()
        right.init()
        with pytest.raises(ValueError, match="direct"):
            right.remote_malloc(worker=left.topology["prefill"], nbytes=8)
        with pytest.raises(ValueError, match="unknown"):
            right.remote_malloc(worker=0, nbytes=8)
        first = left.remote_malloc(worker=25, nbytes=8)
        second = right.remote_malloc(worker=right.topology["prefill"], nbytes=8)
        assert first.owner_worker_id == second.worker_id == second.owner_worker_id == 25
        assert (first._buffer_id, first._generation) == (second._buffer_id, second._generation)
        pairs = ((left, first, 41), (right, second, 42))
        for worker, buf, value in pairs:
            worker.remote_copy_to(buf, (ctypes.c_ubyte * 8)(0, 1, 42, value, 44, 45, 6, 7), 8)
        exports = [w.remote_export(buf, offset=2, nbytes=4, access="read") for w, buf, _ in pairs]
        assert exports[0].owner_worker_id == exports[1].owner_worker_id == 25
        with pytest.raises(ValueError, match="direct"):
            right.remote_import(exports[1], worker=left.topology["decode"])
        a = left.remote_import(exports[0], worker=7)
        b = right.remote_import(exports[1], worker=right.topology["decode"])
        assert (b.worker_id, b.owner_worker_id) == (7, 25)
        same_node = right.remote_import(exports[1], worker=b.owner_worker_id)
        assert a.import_id == b.import_id
        with pytest.raises(ValueError, match="different Worker"):
            right.remote_import(exports[0], worker=7)
        with pytest.raises(ValueError, match="different Worker"):
            right.remote_release_import(a)
        for worker, foreign in ((left, second), (right, first)):
            with pytest.raises(ValueError, match="different Worker"):
                worker.remote_copy_to(foreign, ctypes.c_uint64(0), 8)
            with pytest.raises(ValueError, match="different Worker"):
                worker.remote_copy_from(foreign, ctypes.c_uint64(), 8)
            with pytest.raises(ValueError, match="different Worker"):
                worker.remote_export(foreign)
            with pytest.raises(ValueError, match="different Worker"):
                worker.remote_free(foreign)

        def arguments(peer):
            args = TaskArgs()
            args.add_tensor(RemoteTensorRef(peer, offset=1, shape=(2,), dtype=DataType.UINT8))
            args.add_scalar(42)
            return args

        def dispatch(orch, _args, cfg):
            with pytest.raises(ValueError, match="different Worker"):
                orch.submit_next_level(target, arguments(a), cfg, worker=7)
            with pytest.raises(ValueError, match="different Worker"):
                orch.submit_next_level_group(target, [TaskArgs(), arguments(a)], cfg, workers=[25, 7])
            with pytest.raises(ValueError, match="no eligible remote worker for target 25"):
                orch.submit_next_level(target, arguments(b), cfg, worker=b.owner_worker_id)
            orch.submit_next_level(target, arguments(b), cfg, worker=b.worker_id)
            orch.submit_next_level_group(target, [arguments(same_node), arguments(b)], cfg, workers=[25, 7])

        right.run(right.register(dispatch, kind="orch"))
        assert not a.released and not b.released
        left.remote_release_import(a)
        right.remote_release_import(b)
        right.remote_release_import(same_node)
        for worker, buf, value in pairs:
            result = (ctypes.c_ubyte * 8)()
            worker.remote_copy_from(buf, result, 8)
            assert list(result) == [0, 1, 42, value, 44, 45, 6, 7]
            worker.remote_free(buf)
            assert buf.released


@pytest.mark.direct_mpi
def test_direct_mpi_read_only_window_survives_owner_free_until_last_run(require_mpi):
    require_mpi(native=True, default_mpich=True)
    deployment = {"children": [{"num_sub_workers": 1}, {"num_sub_workers": 1}]}
    with Worker(level=4, platform="a2a3sim", deployment=deployment) as worker:
        check = worker.register(RemoteCallable("tests.ut.py.test_mpi_direct:_check_read_only_window"), workers=[1])
        worker.init()
        owner = worker.remote_malloc(worker=0, nbytes=8)
        worker.remote_copy_to(owner, (ctypes.c_ubyte * 8)(*range(40, 48)), 8)
        exported = worker.remote_export(owner, offset=2, nbytes=4, access="readwrite")
        peer = worker.remote_import(exported, worker=1, access="read")
        with pytest.raises(ValueError, match="range exceeds"):
            RemoteTensorRef(peer, offset=3, shape=(2,), dtype=DataType.UINT8)

        # Byte 1 of the imported window names byte 3 of the owner allocation.
        view = RemoteTensorRef(peer, offset=1, shape=(2,), dtype=DataType.UINT8)

        def dispatch(orch, args, config):
            task = TaskArgs()
            task.add_tensor(view)
            task.add_scalar(args.scalar(0))
            orch.submit_next_level(check, task, config, worker=1)

        first = TaskArgs()
        first.add_scalar(43)
        dispatch_entry = worker.register(dispatch, kind="orch")
        worker.run(dispatch_entry, args=first)
        worker.remote_copy_to(owner, ctypes.c_ubyte(71), 1, offset=3)
        worker.remote_free(owner)
        assert owner.released and worker._pending_remote_buffer_frees == [owner]

        second = TaskArgs()
        second.add_scalar(71)
        run = worker.submit(dispatch_entry, args=second)
        worker.remote_release_import(peer)
        assert peer.released and worker._pending_remote_import_releases == [peer]
        assert worker._pending_remote_buffer_frees == [owner]
        run.wait()
        assert not worker._pending_remote_import_releases
        assert not worker._pending_remote_buffer_frees
        assert peer._live_slot_refs == owner._live_import_refs == 0


def _write_window(args):
    struct.pack_into("BB", args[0].buffer, 0, 71, 72)


def _forward_window_output(orch, args, _config):
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    tensor = args.tensor(0)
    with pytest.raises(ValueError, match="access"):
        TaskArgs().add_tensor(tensor, TensorArgType.INPUT)
    with pytest.raises(ValueError, match="extends past"):
        tensor.buffer.tensor((2,), DataType.UINT8, byte_offset=3)
    child = TaskArgs()
    child.add_tensor(tensor, TensorArgType.OUTPUT_EXISTING)
    digest = b"".join(args.scalar(i).to_bytes(8, "little") for i in range(4)).hex()
    orch.submit_sub(get_inner_handle(digest), child, worker=15)


@pytest.mark.direct_mpi
def test_direct_mpi_forwarded_window_honors_narrower_import_access(require_mpi):
    require_mpi(native=True, default_mpich=True)
    deployment = {"children": [{"num_sub_workers": 1}, {"subworker_ids": [15], "subworker_ips": [None]}]}
    with Worker(level=4, platform="a2a3sim", deployment=deployment) as worker:
        write = worker.register(_write_window)
        forward = worker.register(RemoteCallable("tests.ut.py.test_mpi_direct:_forward_window_output"), workers=[1])
        worker.init()
        owner = worker.remote_malloc(worker=0, nbytes=8)
        worker.remote_copy_to(owner, (ctypes.c_ubyte * 8)(*range(40, 48)), 8)
        exported = worker.remote_export(owner, offset=2, nbytes=4, access="readwrite")
        peer = worker.remote_import(exported, worker=1, access="write")

        def dispatch(orch, _args, config):
            task = TaskArgs()
            view = RemoteTensorRef(peer, offset=1, shape=(2,), dtype=DataType.UINT8)
            task.add_tensor(view, TensorArgType.OUTPUT_EXISTING)
            for offset in range(0, len(write.digest), 8):
                task.add_scalar(int.from_bytes(write.digest[offset : offset + 8], "little"))
            orch.submit_next_level(forward, task, config, worker=1)

        worker.run(worker.register(dispatch, kind="orch"))
        worker.remote_release_import(peer)
        result = (ctypes.c_ubyte * 8)()
        worker.remote_copy_from(owner, result, 8)
        assert tuple(result) == (40, 41, 42, 71, 72, 45, 46, 47)
        worker.remote_free(owner)


def mpi_direct_cpu_orch(_orch, args, _config):
    assert args.scalar(0) == 42
    delay = args.scalar(1)
    if delay:
        threading.Event().wait(delay)


def mpi_direct_cpu_controller(context, *, task_delay=0):
    worker = context.create_worker(num_sub_workers=0)
    handle = worker.register(
        RemoteCallable("test_mpi_direct:mpi_direct_cpu_orch"),
        workers=[spec.worker_id for spec in context.topology.executors],
    )
    worker.init()
    for spec in context.topology.executors:
        buffer = worker.remote_malloc(worker=spec.worker_id, nbytes=8)
        try:
            source = ctypes.c_uint64(42)
            result = ctypes.c_uint64()
            worker.remote_copy_to(buffer, source, 8)
            worker.remote_copy_from(buffer, result, 8)
            assert result.value == 42
        finally:
            worker.remote_free(buffer)

    def parent(orch, _args, config):
        for spec in context.topology.executors:
            args = TaskArgs()
            args.add_scalar(42)
            args.add_scalar(task_delay)
            orch.submit_next_level(handle, args, config, worker=spec.worker_id)

    worker.run(worker.register(parent, kind="orch"))


def _interrupt_idle_mpi_job(proc, mode, controller_path, supervisor_ready):
    deadline = time.monotonic() + 30
    while not supervisor_ready.exists() and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert supervisor_ready.exists(), "controller did not finish its MPI roundtrip before termination"
    if mode == "idle-executor-stop":
        processes = subprocess.check_output(["ps", "-ww", "-eo", "pid=,ppid=,args="], text=True)
        ranks = []
        for line in processes.splitlines():
            pid, ppid, command = line.strip().split(None, 2)
            if str(controller_path) in command and command.split(None, 3)[1:3] == ["-m", "simpler.mpi_direct_runtime"]:
                ranks.append((int(pid), int(ppid)))
        all_pids = {pid for pid, _ppid in ranks}
        executors = [pid for pid, ppid in ranks if ppid not in all_pids and pid != int(supervisor_ready.read_text())]
        assert len(executors) == 2, processes
        os.kill(executors[0], signal.SIGSTOP)
    else:
        signum = signal.SIGTERM if mode in ("supervisor-term", "executor-close-stall") else signal.SIGHUP
        proc.send_signal(signum)


@pytest.mark.parametrize(
    "changes",
    [
        {"worker_id": 99},
        {"rank": 1},
        {"role": "L4"},
        {"job_id": "old-job"},
        {"session_id": 92},
        {"sequence": 0},
        {"command": "not_observed"},
        {"cleanup": "failed", "failures": ("release failed",)},
    ],
)
def test_two_host_example_checks_each_rank_cleanup_identity_and_outcome(changes):
    from examples.workers.l4.vector_add_mpi_direct_l3.main import _check_cleanup_reports  # noqa: PLC0415

    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="host-b"))
    reports = {
        rank: replace(report, sequence=2, command="not_observed" if rank == 0 else "observed", cleanup="succeeded")
        for rank, report in MpiDirectCleanupLedger(topology, "job", 91).snapshot().items()
    }
    _check_cleanup_reports(topology, reports)
    reports[2] = replace(reports[2], **changes)
    with pytest.raises(AssertionError, match="rank 2"):
        _check_cleanup_reports(topology, reports)


@pytest.mark.parametrize("missing", [False, True])
def test_two_host_example_requires_received_reports_after_successful_launcher(monkeypatch, missing):
    from examples.workers.l4.vector_add_mpi_direct_l3 import main as example_mod  # noqa: PLC0415

    def supervise(topology_path, _controller, *, cleanup_reports, expand_l2, **_kwargs):
        topology, _ = supervisor_mod._load_launch_topology(topology_path, expand_l2)
        for rank, report in MpiDirectCleanupLedger(topology, "job", 91).snapshot().items():
            cleanup_reports[rank] = (
                report
                if missing and rank == 2
                else replace(
                    report, sequence=2, command="not_observed" if rank == 0 else "observed", cleanup="succeeded"
                )
            )
        return 0

    monkeypatch.setattr(example_mod, "run_supervisor", supervise)

    def run():
        return example_mod.run(
            local_host="192.0.2.1",
            remote_host="192.0.2.2",
            python_executable="python",
            local_devices="0",
            remote_devices="0",
        )

    if missing:
        with pytest.raises(AssertionError, match="rank 2 incomplete cleanup report"):
            run()
    else:
        assert run() == 0


def _check_rank_cleanup_output(output, mode, topology):
    from examples.workers.l4.vector_add_mpi_direct_l3.main import _check_cleanup_reports  # noqa: PLC0415

    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in output.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    assert {report["rank"] for report in reports} == {0, 1, 2}, output
    assert all("process_exit" not in report for report in reports)
    decoded = {
        report["rank"]: MpiDirectCleanupReport(**{key: value for key, value in report.items() if key != "schema"})
        for report in reports
    }
    if mode in ("roundtrip", "slurm-allocation", "slow-command"):
        _check_cleanup_reports(MpiDirectTopology.from_dict(topology), decoded)
    elif mode == "missing-executor-report":
        assert decoded[2].sequence == 0, output
        assert all(decoded[rank].cleanup == "succeeded" for rank in (0, 1)), output
        with pytest.raises(AssertionError, match="rank 2 incomplete cleanup report"):
            _check_cleanup_reports(MpiDirectTopology.from_dict(topology), decoded)
    elif mode == "executor-command-error":
        assert "controller SLR3 frame identity mismatch" in output, output
        assert decoded[2].sequence == 2, output
        assert decoded[2].command == "not_observed", output
        assert decoded[2].cleanup == "succeeded", output
        assert not decoded[2].failures, output
    if mode in ("roundtrip", "slurm-allocation", "slow-command", "executor-close-error", "controller-close-error"):
        assert all(report["sequence"] == 2 for report in reports), output
        failed_rank = 2 if mode == "executor-close-error" else 0 if mode == "controller-close-error" else None
        for report in reports:
            assert report["command"] == ("not_observed" if report["rank"] == 0 else "observed"), output
            assert report["cleanup"] == ("failed" if report["rank"] == failed_rank else "succeeded"), output
            if report["rank"] == failed_rank:
                assert "injected rank close failure" in " ".join(report["failures"]), output
    elif mode == "rank0-crash":
        assert reports[0]["cleanup"] == "unknown", output
    elif mode == "executor-close-stall":
        assert reports[2]["sequence"] == 1, output
        assert reports[2]["command"] == "observed", output
        assert reports[2]["cleanup"] == "unknown", output


def _inject_rank_cleanup_fault(tmp_path, mode, supervisor_ready, env):
    if mode == "missing-executor-report":
        (tmp_path / "sitecustomize.py").write_text(
            "import os\n"
            "rank = os.environ.get('PMI_RANK', os.environ.get('OMPI_COMM_WORLD_RANK'))\n"
            "if rank == '2':\n"
            "    from simpler.mpi_direct_cleanup import _RankCleanupReporter\n"
            "    _RankCleanupReporter._send = lambda self, report: False\n",
            encoding="utf-8",
        )
    elif mode == "executor-command-error":
        # The shared decoder also reaches the independent runtime instance launched with -m.
        (tmp_path / "sitecustomize.py").write_text(
            "import os\n"
            "rank = os.environ.get('PMI_RANK', os.environ.get('OMPI_COMM_WORLD_RANK'))\n"
            "if rank == '2':\n"
            "    from dataclasses import replace\n"
            "    from simpler import remote_l3_protocol as wire\n"
            "    decode_frame = wire.decode_frame\n"
            "    def corrupt_command(data):\n"
            "        frame = decode_frame(data)\n"
            "        if frame.header.frame_type in (wire.FrameType.CONTROL, wire.FrameType.TASK):\n"
            "            frame = replace(frame, header=replace(frame.header, session_id=frame.header.session_id ^ 1))\n"
            "        return frame\n"
            "    wire.decode_frame = corrupt_command\n",
            encoding="utf-8",
        )
    elif mode in ("executor-close-error", "controller-close-error", "executor-close-stall"):
        inject_rank = "0" if mode == "controller-close-error" else "2"
        inject_level = 4 if mode == "controller-close-error" else 3
        (tmp_path / "sitecustomize.py").write_text(
            "import os\n"
            "rank = os.environ.get('PMI_RANK', os.environ.get('OMPI_COMM_WORLD_RANK'))\n"
            f"if rank == {inject_rank!r}:\n"
            "    from simpler.worker import Worker\n"
            "    close = Worker.close\n"
            "    def fail_close(self):\n"
            f"        if self.level == {inject_level}:\n"
            + (
                f"            open({str(supervisor_ready)!r}, 'w').write(str(os.getpid()))\n"
                "            import threading\n"
                "            threading.Event().wait()\n"
                if mode == "executor-close-stall"
                else "            close(self)\n            raise RuntimeError('injected rank close failure')\n"
            )
            + "        close(self)\n"
            "    Worker.close = fail_close\n",
            encoding="utf-8",
        )
    elif mode in ("unused-executors", "idle-executor-stop"):
        (tmp_path / "sitecustomize.py").write_text("", encoding="utf-8")
    else:
        return
    if mode in ("executor-command-error", "unused-executors", "idle-executor-stop"):
        # MPI Abort can discard launcher-forwarded stderr after the rank has flushed it.
        with (tmp_path / "sitecustomize.py").open("a", encoding="utf-8") as customization:
            customization.write(
                "import os, sys\n"
                "rank = os.environ.get('PMI_RANK', os.environ.get('OMPI_COMM_WORLD_RANK'))\n"
                "if rank is not None:\n"
                f"    sys.stderr = open({str(tmp_path)!r} + '/rank-' + rank + '.stderr', 'w', "
                "encoding='utf-8', buffering=1)\n"
            )
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env["PYTHONPATH"]


@pytest.mark.parametrize(
    "mode",
    [
        "roundtrip",
        "slow-command",
        "rank0-crash",
        "unused-executors",
        "slurm-allocation",
        "supervisor-term",
        "supervisor-hup",
        "idle-executor-stop",
        "executor-close-error",
        "controller-close-error",
        "executor-close-stall",
        "missing-executor-report",
        "executor-command-error",
    ],
)
@pytest.mark.direct_mpi
def test_real_mpi_cpu_world_and_launcher_cleanup(tmp_path, mode, require_mpi):
    launcher = require_mpi()
    topology = _topology_dict()
    topology["controller_host"] = "127.0.0.1"
    for spec in topology["executor_ranks"]:
        spec.update(host="127.0.0.1", device_ids=[], num_sub_workers=1)
    if mode in ("idle-executor-stop", "slow-command"):
        topology.update(
            session_timeout_s=15.0,
            health_timeout_s=1.5 if mode == "idle-executor-stop" else 2.0,
            heartbeat_interval_s=0.1,
        )
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology), encoding="utf-8")
    controller_path = tmp_path / "controller.py"
    crash_marker = tmp_path / "crash-reached"
    supervisor_ready = tmp_path / "supervisor-ready"
    controller_path.write_text(
        "import os, signal\n"
        "from test_mpi_direct import mpi_direct_cpu_controller\n"
        "def main(context):\n"
        + (
            "    pass\n"
            if mode == "unused-executors"
            else f"    mpi_direct_cpu_controller(context, task_delay={4 if mode == 'slow-command' else 0})\n"
        )
        + (
            f"    open({str(crash_marker)!r}, 'w').close()\n    os.kill(os.getpid(), signal.SIGKILL)\n"
            if mode == "rank0-crash"
            else ""
        )
        + (
            f"    open({str(supervisor_ready)!r}, 'w').write(str(os.getpid()))\n"
            "    import threading\n    threading.Event().wait()\n"
            if mode.startswith("supervisor-") or mode == "idle-executor-stop"
            else ""
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).parent), str(Path.cwd()), env.get("PYTHONPATH", "")))
    _inject_rank_cleanup_fault(tmp_path, mode, supervisor_ready, env)
    if mode == "slurm-allocation":
        env["SLURM_PROCID"] = "0"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "simpler.mpi_direct_supervisor",
            "--topology",
            str(topology_path),
            "--controller",
            str(controller_path),
            "--keep-local-l2",
            "--mpirun",
            launcher,
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        if mode.startswith("supervisor-") or mode in ("idle-executor-stop", "executor-close-stall"):
            _interrupt_idle_mpi_job(proc, mode, controller_path, supervisor_ready)
        output, _ = proc.communicate(timeout=8 if mode == "idle-executor-stop" else 45)
        output += "".join(
            "\n" + rank_log.read_text(encoding="utf-8") for rank_log in sorted(tmp_path.glob("rank-*.stderr"))
        )
        if mode == "idle-executor-stop":
            assert "timed out waiting for HEALTH frame" in output, output
        successful = mode in ("roundtrip", "slurm-allocation", "slow-command", "missing-executor-report")
        assert (proc.returncode == 0) if successful else (proc.returncode != 0), output
        if mode.startswith("supervisor-"):
            assert proc.returncode == 128 + (signal.SIGTERM if mode == "supervisor-term" else signal.SIGHUP), output
        if mode == "executor-close-stall":
            assert proc.returncode == 128 + signal.SIGTERM, output
        if mode == "rank0-crash":
            assert crash_marker.exists(), output
        _check_rank_cleanup_output(output, mode, topology)
        if mode == "unused-executors":
            assert "lifecycle shutdown" in output, output
        processes = subprocess.check_output(["ps", "-ww", "-eo", "pid,args"], text=True)
        assert str(controller_path) not in processes, processes
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        processes = subprocess.check_output(["ps", "-ww", "-eo", "pid=,args="], text=True)
        for line in processes.splitlines():
            if str(controller_path) in line:
                try:
                    os.kill(int(line.split(None, 1)[0]), signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.parametrize(
    "changes, message",
    [({"role": "subworker", "device_ids": [0]}, "cannot own devices"), ({"role": "unknown"}, "role")],
)
def test_direct_mpi_rejects_invalid_host_subworker_placements(changes, message):
    with pytest.raises(ValueError, match=message):
        Worker(level=4, deployment={"children": [{"device_ids": [0]}, changes]})


def test_cross_host_subworker_ids_follow_compute_and_ignore_mpi_rank_order():
    with Worker(
        level=4,
        platform="a2a3sim",
        num_sub_workers=1,
        deployment={
            "controller_host": "192.0.2.1",
            "children": [{"host": "192.0.2.2", "device_ids": [0]}, {"role": "subworker", "host": "192.0.2.3"}],
        },
    ) as worker:
        assert worker._mpi_direct_session is not None
        compute, remote, local = worker._mpi_direct_session.topology.children_of(0)
        assert [spec.worker_id for spec in (compute, remote, local)] == [0, 1, 2]
        assert remote.rank > local.rank and remote.host == "192.0.2.3"
        assert local.platform == remote.platform == compute.platform == "a2a3sim"


def test_controller_keeps_transport_available_when_exports_block_close():
    context = runtime_mod.MpiDirectControllerContext.__new__(runtime_mod.MpiDirectControllerContext)
    context._closed = False
    context.topology = MpiDirectTopology.from_dict(_topology_dict())
    context._cleanup_reporter = None
    close = Mock(side_effect=[runtime_mod._ExternalExportsActive("exports must retire"), None])
    context._workers = [Mock(close=close)]
    context._hub = Mock(all_routes_shutdown=True)
    context._progress = Mock()

    with pytest.raises(RuntimeError, match="exports must retire"):
        context.close()
    context._hub.close.assert_not_called()
    context._progress.stop.assert_not_called()
    context.close()
    context._hub.close.assert_called_once()
    context._progress.stop.assert_called_once()
