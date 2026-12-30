# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import copy
import ctypes
import json
import os
import select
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
from unittest.mock import Mock, call

import pytest
import simpler.mpi_direct_runtime as runtime_mod
import simpler.mpi_direct_supervisor as supervisor_mod
from simpler import WorkerSpec, remote_l3_session
from simpler import mpi_direct_protocol as protocol_mod
from simpler import mpi_direct_worker_launch as worker_launch_mod
from simpler import remote_l3_protocol as wire
from simpler.buffer import BackendKind
from simpler.mpi_direct_cleanup import MpiDirectCleanupLedger
from simpler.mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV, MpiDirectTag
from simpler.mpi_direct_runtime import _pre_mpi_gate
from simpler.mpi_direct_supervisor import (
    _build_command,
    _gate_send,
    _host_slots,
    _mpi_vendor_family,
    _startup_gate,
)
from simpler.mpi_direct_topology import (
    MpiDirectTopology,
    load_runtime_manifest_data,
)
from simpler.mpi_direct_worker_launch import _timed_mpi_call
from simpler.orchestrator import Orchestrator, _callback_frame_for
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
from simpler.worker import Worker, _Lifecycle

from examples.workers.l4.direct_mpi_tasks.main import task_args, transfer


def _topology_dict(*, second_host: str = "192.0.2.10") -> dict:
    return {
        "controller_host": "192.0.2.10",
        "controller_level": 3,
        "controller_platform": "a2a3sim",
        "startup_timeout_s": 10,
        "session_timeout_s": 5,
        "heartbeat_interval_s": 1,
        "executor_ranks": [
            {
                "rank": i + 1,
                "worker_id": i,
                "level": 2,
                "host": host,
                "platform": "a2a3sim",
                "device_ids": [i],
                "global_device_ranks": [i],
                "comm_profile": "sim",
            }
            for i, host in enumerate(("192.0.2.10", second_host))
        ],
    }


def _chips(*devices):
    return WorkerSpec(3, children=[WorkerSpec(2, device_id=d) for d in devices])


def _cpu_stage(worker_id=0):
    return WorkerSpec(3, children=[WorkerSpec(kind="sub", worker_id=worker_id)])


def _launch(platform="a2a3"):
    tree = _chips(0)
    launch = Worker(tree, platform=platform, transport="mpi")._owned_mpi_launch
    assert launch is not None
    return launch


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
@pytest.mark.parametrize("level", [3, 4])
def test_a5_direct_mpi_comm_profile_before_init(platform, profile, level):
    spec = _chips(0) if level == 3 else WorkerSpec(4, children=[_chips(0)])
    for explicit in ({}, {"comm_profile": profile}):
        with Worker(spec, platform=platform, transport="mpi", **explicit) as worker:
            (child_spec,) = worker._mpi_direct_worker_specs
            assert child_spec.comm_profile == profile
    for invalid in ("sim" if platform == "a5" else "a5-fabric-v1", "a3-fabric-v1", "unknown"):
        with pytest.raises(ValueError, match="comm_profile"):
            Worker(spec, platform=platform, transport="mpi", comm_profile=invalid)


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
        {
            **local,
            "level": 0,
            "worker_id": 1,
            "device_ids": [],
            "global_device_ranks": [],
            "platform": "cpu",
            "runtime": "python",
        },
        {**local, "rank": 2, "level": 2, "worker_id": 0},
    ]
    topology = MpiDirectTopology.from_dict(data)
    assert [(spec.rank, spec.worker_id, spec.level) for spec in topology.children_of(0)] == [(2, 0, 2), (1, 1, 0)]

    data["executor_ranks"][0]["worker_id"] = 0
    data["executor_ranks"][1]["worker_id"] = 1
    with pytest.raises(ValueError, match="NEXT_LEVEL worker_ids must precede CPU SubWorkers"):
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
    tree = WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(2, device_id=1), WorkerSpec(kind="sub")])
    launch = Worker(tree, transport="mpi")._owned_mpi_launch
    assert launch is not None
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


@pytest.mark.parametrize("count", [runtime_mod.FRAME_HEADER_BYTES - 1, runtime_mod.MAX_FRAME_BYTES + 1])
def test_mpi_receive_rejects_invalid_size_before_receiving(count):
    status = SimpleNamespace(Get_count=lambda _datatype: count)
    mpi = SimpleNamespace(Status=lambda: status, ANY_TAG=-1, BYTE=object())
    message = Mock()
    world = SimpleNamespace(improbe=lambda **_kwargs: message)
    with pytest.raises(RuntimeError, match="frame length.*outside the SLR3 bounds"):
        runtime_mod._receive_frame(mpi, world, 0)
    message.Recv.assert_not_called()


def test_mpich_command_uses_only_executor_ranks(tmp_path, monkeypatch):
    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="192.0.2.20"))
    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "secret")
    assert _host_slots(topology) == (("192.0.2.10", 1), ("192.0.2.20", 1))
    with supervisor_mod._launcher_hostfile(topology) as path:
        assert Path(path).read_text().splitlines() == ["192.0.2.10:1", "192.0.2.20:1"]
        command = _build_command(
            topology, hostfile_path=path, manifest_json="manifest", python_executable="/opt/worker", startup_port=42
        )
        assert command[:3] == ["mpirun", "-f", path]
        assert command[command.index("-np") + 1] == "2"
        assert command[command.index("-wdir") + 1] == "/"
        assert command[command.index("-m") - 1] == "/opt/worker"
        assert MPI_DIRECT_STARTUP_TOKEN_ENV in command and "secret" not in command
    assert not Path(path).exists()


def test_startup_timeout_drains_ready_rank(monkeypatch):
    topology = MpiDirectTopology.from_dict({**_topology_dict(), "session_timeout_s": 1, "heartbeat_interval_s": 0.1})
    ready_rank = 1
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
            _pre_mpi_gate("127.0.0.1", port, "token", ready_rank, 30.0, cleanup=cleanup, join=Mock())
        except RuntimeError as exc:
            rejected.append(str(exc))

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(topology.world_size)
        peer = threading.Thread(target=rank, args=(int(listener.getsockname()[1]),))
        peer.start()
        process = Mock(poll=Mock(return_value=None))
        control, application = socket.socketpair()
        with control, application, pytest.raises(TimeoutError):
            _startup_gate(topology, "token", listener, process, control=control, identity={})
        peer.join(3.0)

    assert ready_received and expired
    assert rolled_back.is_set() and rollback_acknowledged.is_set()
    missing = [2]
    assert rejected == [f"MPI startup gate timed out waiting for all ranks: ready=[{ready_rank}], missing={missing}"]


@pytest.mark.parametrize("outcome", ["committed", "uncommitted", "partial_admission"])
def test_gate_admits_l2_only_after_join_confirmation(outcome, monkeypatch):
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
            _startup_gate(topology, "token", listener, Mock(poll=Mock(return_value=None)), control=control, identity={})
        for thread in threads:
            thread.join(3.0)
        assert ports == {1: "join-port", 2: "join-port"}
        assert sorted(admitted) == {"committed": [1, 2], "uncommitted": [], "partial_admission": [1]}[outcome]
        assert sorted(rejected + admitted) == [1, 2]
        for rank in admitted:
            assert deadlines[rank] == pytest.approx(origin + 1009.9, abs=1e-6)


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_a5_native_mpi_domains_use_l3_local_communicator_order(runtime, monkeypatch):
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: ["192.0.2.10"])
    tree = WorkerSpec(
        3,
        host="192.0.2.10",
        children=[
            WorkerSpec(2, device_id=4),
            WorkerSpec(2, device_id=4, host="192.0.2.20"),
            WorkerSpec(2, device_id=5),
        ],
    )
    with Worker(tree, platform="a5", runtime=runtime) as worker:
        assert worker._native_comm_workers() == {0: 4, 2: 5}
        # Device domains without workspaces can include remote Fabric ranks.
        assert worker._domain_config((0, 1), 4096, (), True).members == (0, 1)
        local_domains = [
            {"workspace_engines": ("sdma",)},
            {"workspace_engines": ("urma",)},
            {"workspace_engines": ("ccu",)},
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
            worker._domain_config((0, 2), 4096, (), False, ("sdma", "ccu"))
        with pytest.raises(ValueError, match="only the URMA"):
            worker._domain_config((0, 2), 4096, (), False, ("sdma",), AddressSpace.HOST)


@pytest.mark.parametrize("transport", ["mpi", "mailbox"])
def test_a5_native_rdma_requires_tmr(transport):
    def domain(worker, engine):
        return worker._domain_config((0, 1), 4096, (), True, workspace_engines=(engine,))

    with Worker(_chips(0, 1), platform="a5", runtime="host_build_graph", transport=transport) as hbg:
        with pytest.raises(ValueError, match="A5 RDMA.*tensormap_and_ringbuffer"):
            domain(hbg, "rdma")
        for engine in ("sdma", "urma"):
            assert domain(hbg, engine).workspace_engines == (engine,)

    with Worker(_chips(0, 1), platform="a5", runtime="tensormap_and_ringbuffer", transport=transport) as tmr:
        assert domain(tmr, "rdma").workspace_engines == ("rdma",)


@pytest.mark.parametrize(
    "pods, skip",
    [([0, 0], False), ([2, 2], False), ([2, 3], True), ([-1, -1], True), ([0xFFFFFFFF, 0xFFFFFFFF], True)],
)
def test_a5_fabric_requires_one_valid_superpod(monkeypatch, pods, skip):
    from simpler_setup import hardware  # noqa: PLC0415

    probe = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(pods)))
    monkeypatch.setattr(subprocess, "run", probe)
    assert hardware.unsupported_reason("a5_fabric", "a5sim", [4, 7]) is None
    probe.assert_not_called()
    properties = []
    with hardware.record_hardware(properties):
        reason = hardware.unsupported_reason("a5_fabric", "a5", [4, 7])
    assert reason == (hardware.REQUIREMENTS["a5_fabric"].reason if skip else None)
    assert properties == [("hardware_probe", "superpod_id=" + json.dumps({"4": pods[0], "7": pods[1]}))]
    assert probe.call_args.args[0][-3:] == ["--superpod", "4", "7"]


@pytest.mark.parametrize(
    "rc, output", [(1, "[-1, -1]"), (0, "[2]"), (0, "[0, false]"), (0, "[-2, -2]"), (0, "[2, 4294967296]")]
)
def test_a5_fabric_rejects_failed_or_malformed_probe(monkeypatch, rc, output):
    from simpler_setup import hardware  # noqa: PLC0415

    monkeypatch.setattr(subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], rc, output)))
    with pytest.raises(RuntimeError, match="A5 SuperPoD"):
        hardware.unsupported_reason("a5_fabric", "a5", [4, 7])


@pytest.mark.parametrize("rc", [0, 37])
def test_a5_fabric_checks_each_allocated_device(monkeypatch, capsys, rc):
    import runpy  # noqa: PLC0415

    probe = Path(__file__).resolve().parents[3] / "simpler_setup/probe_host_link.py"
    acl = Mock()
    acl.aclInit.return_value = acl.aclFinalize.return_value = 0

    def query(device, attr, result):
        assert attr == 405
        ctypes.cast(result, ctypes.POINTER(ctypes.c_int64))[0] = 0xFFFFFFFF if device == 4 else 0
        return 0 if device == 4 else rc

    acl.aclrtGetDeviceInfo.side_effect = query
    monkeypatch.setattr(ctypes, "CDLL", lambda _: acl)
    monkeypatch.setattr(sys, "argv", [str(probe), "--superpod", "4", "7"])
    if rc:
        with pytest.raises(RuntimeError, match="device=7, rc=37"):
            runpy.run_path(str(probe), run_name="__main__")
    else:
        runpy.run_path(str(probe), run_name="__main__")
        assert json.loads(capsys.readouterr().out) == [0xFFFFFFFF, 0]
    acl.aclFinalize.assert_called_once_with()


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


def test_domain_import_release_retries_transient_failure():
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        control = Mock(side_effect=[RuntimeError("lost reply"), None])
        args = (1, int(wire.ControlName.RELEASE_HOST_FD), b"key")
        worker._release_window_import(control, *args)
        assert control.call_args_list == [call(*args), call(*args)]
        control.side_effect = RuntimeError("transport failed")
        with pytest.raises(RuntimeError, match="transport failed"):
            worker._release_window_import(control, *args)
        with pytest.raises(RuntimeError, match="admission stopped"):
            worker._check_domain_allocation_admission()


def test_native_domain_context_checks_target_and_revokes_on_release(monkeypatch):
    from simpler import worker as worker_mod  # noqa: PLC0415

    def release(_chip, _name, _base, *, revoke, domain_imports):
        revoke(7)
        return None, None

    monkeypatch.setattr(worker_mod, "_allocate_native_windows", lambda *_, imports, domain_imports: (7, 1, 1234, ()))
    monkeypatch.setattr(worker_mod, "_release_native_windows", release)
    with Worker(WorkerSpec(2, device_id=0)) as chip, monkeypatch.context() as patch:
        patch.setattr(chip, "_chip_worker", Mock())
        binding = SimpleNamespace(owner_instance_id=b"owner-id", domain_id=7, generation=1, domain_rank=1)
        payload = worker_mod._MPI_DOMAIN_REQUEST.pack(binding.owner_instance_id, b"request", b"reply")
        revoke = Mock()
        chip._mpi_native_domain_control(wire.ControlName.ALLOC_CHIP_DOMAIN, payload, Mock(), revoke, {})
        assert chip._resolve_domain_context_scalar(binding, 0) == 1234
        binding.domain_rank = 0
        with pytest.raises(ValueError, match="rank does not belong"):
            chip._resolve_domain_context_scalar(binding, 0)
        chip._mpi_native_domain_control(wire.ControlName.RELEASE_CHIP_DOMAIN, b"release", Mock(), revoke, {})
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
    with Worker(_chips(0, 1), transport="mpi") as worker:
        config = worker._domain_config((1, 0), size, buffers[:-1], True, memory_source=AddressSpace.HOST)
        assert len(config.buffers) == 4096
        with pytest.raises(ValueError, match="4096"):
            worker._domain_config((1, 0), size, buffers, True, memory_source=AddressSpace.HOST)


@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim"])
@pytest.mark.parametrize("transport", [None, "mailbox"])
def test_standalone_hbg_defaults_to_mpi_unless_mailbox_is_requested(platform, transport):
    options = {} if transport is None else {"transport": transport}
    with Worker(_chips(0), platform=platform, runtime="host_build_graph", **options) as worker:
        assert worker._use_default_l3_mpi is (sys.platform == "linux" and transport is None)
        assert worker._owned_mpi_launch is None


def test_subworker_slots_follow_logical_ids_without_reordering_the_declaration():
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub", worker_id=i) for i in (7, 2)])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        assert [sub.worker_id for sub in worker.topology.subworkers] == [7, 2]
        assert [sub.subworker_id for sub in worker._mpi_subworker_specs] == [2, 7]


@pytest.mark.parametrize("spec", [_chips(0), _cpu_stage()])
def test_default_a2a3_transport_remains_mailbox_on_non_linux(monkeypatch, spec):
    monkeypatch.setattr(sys, "platform", "darwin")
    with Worker(spec, platform="a2a3sim") as worker:
        assert not worker._use_default_l3_mpi
        assert worker._owned_mpi_launch is None


def test_cpu_only_mpi_import_release_does_not_send_mailbox_control(monkeypatch):
    from simpler.buffer import CanonicalIdentity, mint_owner_instance_id  # noqa: PLC0415

    with Worker(_cpu_stage(), platform="a2a3sim", transport="mpi") as worker:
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


def test_default_l3_rejects_unsupported_mpi_pipeline_depth_before_startup(monkeypatch):
    launch = Mock(side_effect=AssertionError("MPI launch should not be constructed"))
    monkeypatch.setattr("simpler.worker._WorkerMpiLaunch", launch)
    with pytest.raises(TypeError, match=r"Worker.pipeline_depth was removed"):
        Worker(_chips(0), pipeline_depth=3)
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
    worker = (
        Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]), transport="mpi")
        if cpu_only
        else Worker(_chips(0))
    )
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
def test_supervisor_reserves_device_cleanup_time(monkeypatch, scheduler_ms, op_us, sync_ms, session_s, expected):
    data = _topology_dict()
    data["session_timeout_s"] = session_s
    for spec in data["executor_ranks"]:
        spec.update(platform="a2a3", comm_profile="a3-fabric-v1")
    if scheduler_ms is None:
        monkeypatch.delenv("SIMPLER_SCHEDULER_TIMEOUT_MS", raising=False)
    else:
        monkeypatch.setenv("SIMPLER_SCHEDULER_TIMEOUT_MS", scheduler_ms)
    monkeypatch.setenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", op_us)
    monkeypatch.setenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", sync_ms)
    assert MpiDirectTopology.from_dict(data).failure_cleanup_timeout_s == pytest.approx(expected)


@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a5"])
@pytest.mark.parametrize("admitted", [True, False])
def test_worker_waits_for_supervisor_cleanup_after_admitting_devices(admitted, platform, monkeypatch):
    monkeypatch.delenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", raising=False)
    monkeypatch.delenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", raising=False)
    launch = _launch(platform)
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
    launch = _launch()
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
    launch = _launch()
    launch._closed = True
    launch._proc = Mock()
    launch._proc.poll.side_effect = [None, 1]
    with pytest.raises(RuntimeError, match="still draining"):
        launch.close(startup_abort=False)
    launch.close(startup_abort=False)


def test_standalone_worker_forwards_rank_python_to_supervisor(monkeypatch):
    rank_python = "/opt/simpler-rank-python"
    worker = Worker(_chips(0), mpi_python_executable=rank_python)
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
    with Worker(_chips(0), platform=platform, runtime=runtime) as worker:
        assert not worker._use_default_l3_mpi
        assert worker._owned_mpi_launch is None


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize("nested", [False, True])
def test_a5_staging_budget_follows_l2_placement(monkeypatch, runtime, nested):
    from simpler import remote_l3_limits as limits  # noqa: PLC0415

    # One local L2 and two remote L2s sharing their host's staging budget.
    monkeypatch.setattr(limits, "_available_host_bytes", lambda: 8 * limits.MAX_FRAME_BYTES)
    shm = SimpleNamespace(f_bavail=6, f_frsize=limits.MAX_FRAME_BYTES)
    monkeypatch.setattr(limits.os, "statvfs", lambda _path: shm, raising=False)
    local, peer = "192.0.2.10", "192.0.2.20"
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [local])
    stage = WorkerSpec(
        3,
        host=local,
        children=[
            WorkerSpec(2, device_id=0),
            WorkerSpec(2, host=peer, device_id=0),
            WorkerSpec(2, host=peer, device_id=1),
            WorkerSpec(kind="sub"),
        ],
    )
    tree = WorkerSpec(4, host=local, children=[stage]) if nested else stage
    with Worker(tree, platform="a5", runtime=runtime, transport="mpi") as worker:
        launch = worker._owned_mpi_launch
        assert launch is not None
        topology = launch.topology
        parent_rank = 0
        if nested:
            (parent,) = topology.children_of(0)
            assert runtime_mod._supports_l3_staging(topology, parent)
            parent_rank = parent.rank
        local_chip, peer_a, peer_b, sub = topology.children_of(parent_rank)
        assert not runtime_mod._supports_l2_staging(topology, sub)
        for chip, grant in ((local_chip, 6), (peer_a, 3), (peer_b, 3)):
            with runtime_mod._create_rank_worker(topology, chip) as child:
                assert child._mpi_staging_grant == grant
        shm.f_bavail = 1
        with runtime_mod._create_rank_worker(topology, peer_a) as child:
            assert child._mpi_staging_grant == 1


@pytest.mark.parametrize("platform", ["a5", "a5sim"])
def test_a5_hbg_mpi_forwards_pgo_only_to_chips(platform):
    tree = WorkerSpec(
        3, children=[WorkerSpec(2, device_id=4), WorkerSpec(2, device_id=0), WorkerSpec(kind="sub", worker_id=17)]
    )
    with Worker(tree, platform=platform, runtime="host_build_graph", disable_pgo=True, transport="mpi") as worker:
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


def test_l2_submission_requests_pending_cancel_before_launch(monkeypatch):
    import _task_interface  # noqa: PLC0415

    worker = Worker(WorkerSpec(2, device_id=0), platform="a2a3sim")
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
        _pre_mpi_gate("controller", 4567, "token", 1, 0.1, join=Mock())

    assert sleeps == [runtime_mod._MPI_GATE_RETRY_INTERVAL_S]


@pytest.mark.parametrize(
    "message,error",
    [
        ({"rank": -1}, "invalid.*rank"),
        ({"rank": 99}, "invalid.*rank"),
        ({"rank": "bad"}, "invalid.*rank"),
        ({"rank": None}, "invalid.*rank"),
        ({"rank": 1, "state": "duplicate"}, "duplicate.*rank"),
        ({"state": "bogus"}, "invalid startup state"),
        ({"state": "failed", "error": "startup failed"}, "failed before MPI"),
    ],
)
def test_startup_gate_rejects_authenticated_protocol_errors(monkeypatch, message, error):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    invalid = {"token": "token", "rank": 1, "state": "ready", **message}
    messages = (
        [{"token": "token", "rank": 1, "state": "ready"}, invalid] if message.get("state") == "duplicate" else [invalid]
    )
    if message.get("state") == "duplicate":
        invalid["state"] = "ready"
    peers = [Mock(message=item) for item in messages]
    pending = iter(peers)
    listener = Mock(accept=lambda: (next(pending), None))
    process = Mock(poll=Mock(side_effect=[None] * len(peers) + [0]))
    monkeypatch.setattr(supervisor_mod, "_gate_recv", lambda peer, *_args: peer.message)
    app, control = socket.socketpair()
    with app, control, pytest.raises(RuntimeError, match=error):
        _startup_gate(topology, "token", listener, process, control=control, identity={})
    assert all(peer.close.called for peer in peers)


@contextmanager
def _mpi_buffer_session(level=4):
    tree = _chips(0) if level == 3 else WorkerSpec(4, children=[_chips(0), _chips(1)])
    worker = Worker(tree, platform="a2a3sim", transport="mpi")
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
    with _mpi_buffer_session() as (other, peer), _mpi_buffer_session() as (worker, native):
        owner, _, foreign = _read_only_import(other, peer)
        target = worker.register("app:dispatch", kind="orch", level=3)
        worker._orch = Orchestrator(native, worker=worker)
        native._begin_run.return_value = SimpleNamespace(id=1)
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
        handle = worker.register("app:dispatch", kind="orch", level=3)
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


def test_subworker_rejects_callable_references_before_calling_python():
    args = wire.RemoteTaskArgsWire((), (), (), b"", callable_refs=(bytes(32),))
    with pytest.raises(ValueError, match="SubWorker.*callable references"):
        runtime_mod._execute_subworker_task(lambda _: pytest.fail("callable reference reached callback"), args)


def test_subworker_rejects_ccu_bindings_before_calling_python():
    payload = struct.pack("<IIIIQQII", 0, 0, 0, 0x80000001, 42, 99, 3, 0)
    args = wire.decode_remote_task_args(payload)
    assert args.ccu_bindings == ((42, 99, 3),)
    with pytest.raises(ValueError, match="SubWorker.*CCU bindings"):
        runtime_mod._execute_subworker_task(lambda _: pytest.fail("CCU binding reached callback"), args)


def test_subworker_rejects_oversized_inline_input_before_calling_python():
    size = wire.MAX_INLINE_PAYLOAD_BYTES + 1
    args = wire.RemoteTaskArgsWire((), (), (), bytes(size))
    with pytest.raises(ValueError, match="SubWorker Host tensor staging"):
        runtime_mod._execute_subworker_task(lambda _: pytest.fail("oversized input reached callback"), args)


@pytest.mark.parametrize(
    ("generation", "direction", "upload", "copies"),
    [(6, 3, True, 1), (7, 1, True, 1), (7, 3, False, 1), (7, 3, True, 2)],
    ids=["stale", "wrong-direction", "incomplete", "alias-writeback-over-limit"],
)
def test_subworker_rejects_invalid_stage_before_callback(monkeypatch, generation, direction, upload, copies):
    from simpler.buffer import remote_sidecar_tensor  # noqa: PLC0415

    monkeypatch.setattr(wire, "MAX_STAGE_BYTES", 4)
    stage = remote_l3_session._ChunkStage()
    cmd = wire.ControlName
    stage.control(cmd.OPEN_HOST_STAGE, struct.pack("<QIIQI", 7, 1, 0, 4, direction))
    chunk = struct.pack("<QIQI", 7, 0, 0, 4)
    if upload:
        stage.control(cmd.WRITE_HOST_STAGE, chunk + b"abcd")
    flags = wire.HOST_STAGED | wire.HOST_INLINE_WRITEBACK | wire.TENSOR_ARG_PRESENT | (TensorArgType.INOUT.value << 4)
    desc = wire.RemoteTensorDesc(wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 4, 0, 0, generation, 0, 0, flags)
    tensor = remote_sidecar_tensor((4,), DataType.UINT8.value, 4, 0, 1, 1, AddressSpace.HOST)
    args = wire.RemoteTaskArgsWire((tensor,) * copies, (wire.RemoteTensorSidecar(True, desc),) * copies, (), b"")
    with pytest.raises(ValueError, match="writeback" if copies > 1 else "SubWorker stage"):
        runtime_mod._execute_subworker_task(lambda _: pytest.fail("invalid stage reached callback"), args, stage)
    with pytest.raises(ValueError, match="readback"):
        stage.control(cmd.READ_HOST_STAGE, chunk)
    stage.control(cmd.CLOSE_HOST_STAGE, struct.pack("<Q", 7))
    assert not stage.views


@pytest.mark.parametrize("kind", ["before-open", "after-close", "shared", "short"])
def test_subworker_requires_matching_host_storage_before_callback(kind):
    from simpler.buffer import remote_sidecar_tensor  # noqa: PLC0415

    stage = remote_l3_session._SubHostStage(local=False)
    cmd = wire.ControlName
    if kind == "after-close":
        stage.control(cmd.OPEN_HOST_STAGE, struct.pack("<QIIQI", 7, 1, 0, 4, 1))
        stage.control(cmd.CLOSE_HOST_STAGE, struct.pack("<Q", 7))
    tensor = remote_sidecar_tensor((4,), DataType.UINT8.value, 4, 0, 1, 1, AddressSpace.HOST)
    flags = wire.TENSOR_ARG_PRESENT | (TensorArgType.INPUT.value << 4)
    inline = wire.RemoteTensorDesc(wire.RemoteAddressSpace.HOST_INLINE, 0, 0, 0, 4, 0, 0, 0, 0, 4, flags)
    desc = inline
    if kind == "shared":
        desc = replace(inline, flags=flags | wire.HOST_FD, inline_payload_len=0)
    elif kind != "short":
        desc = replace(inline, flags=flags | wire.HOST_STAGED, generation=7, inline_payload_len=0)
    args = wire.RemoteTaskArgsWire((tensor,), (wire.RemoteTensorSidecar(True, desc),), (), b"")
    callback = Mock(return_value=None)
    with pytest.raises(ValueError, match="inline Host"):
        runtime_mod._execute_subworker_task(callback, args, stage)
    callback.assert_not_called()
    args = replace(args, remote_desc=(wire.RemoteTensorSidecar(True, inline),), inline_payload=b"abcd")
    assert runtime_mod._execute_subworker_task(callback, args, stage) == b""
    callback.assert_called_once()


def _update_subworker_host_views(args):
    first, second, output, overlap, *tail = args
    if tail:
        assert tail[0].buffer.readonly
    assert overlap.buffer.readonly
    assert (struct.unpack_from("B", overlap.buffer)[0], struct.unpack_from("B", overlap.buffer, 4995)[0]) == (3, 42)
    assert first.byte_offset == 0
    assert second.byte_offset == 8
    assert first.buffer.readonly and struct.unpack_from("<q", first.buffer) == (3,)
    assert struct.unpack_from("<q", second.buffer) == (5,)
    struct.pack_into("<q", second.buffer, 0, 11)
    assert struct.unpack_from("<q", first.buffer) == (3,)
    struct.pack_into("<q", output.buffer, 0, 17)
    struct.pack_into("<q", output.buffer, 16, 23)
    if args.scalar(0):
        raise ValueError("injected SUB error after changing a private Host copy " + "\u2603" * 5000)


def _forward_subworker_args(orch, args, _config):
    with orch.host_view(args.tensor(0)) as values:
        assert values.tolist() == [11]
    child = TaskArgs()
    child.add_tensor(args.tensor(0), TensorArgType.INOUT)
    orch.submit_sub(args.handle(0), child, worker=15)


def _increment_subworker_host_value(args):
    (value,) = struct.unpack_from("<q", args[0].buffer)
    struct.pack_into("<q", args[0].buffer, 0, value + 2)


def _cpu_subworker_transport_case(*, automatic, platform, transport, mpi):
    settings = {} if platform is None else {"platform": platform, "transport": transport or "auto"}
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub", worker_id=None if automatic else 7)])
    with Worker(spec, **settings) as worker:
        handle = worker.register(_increment_subworker_host_value, kind="sub")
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
            worker.run(submit_entry, args=args)
            with large.host_view() as view:
                assert struct.unpack_from("<q", view, limit) == (33,)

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
    cpu = WorkerSpec(kind="sub", worker_id=None if automatic else 0)
    spec = WorkerSpec(4, children=[_cpu_stage(15), cpu]) if nested else WorkerSpec(3, children=[cpu])
    transport = "auto" if not nested and platform == "a2a3sim" else "mpi"
    with Worker(spec, platform=platform, transport=transport) as worker:
        update = worker.register(_update_subworker_host_views, children=worker.topology.subworkers)
        if nested:
            increment = worker.register(_increment_subworker_host_value, kind="sub", level=2)
            direct_only = worker.register(transfer, children=worker.topology.subworkers)
            forward = worker.register("tests.ut.py.test_mpi_direct:_forward_subworker_args", kind="orch", level=3)
        worker.init()
        assert worker._mpi_direct_session is not None
        assert not worker._sub_shms
        size = 40 if automatic else wire.MAX_INLINE_PAYLOAD_BYTES + 1
        host = worker._create_exportable_host_buffer(size)
        try:
            with host.host_view() as data:
                struct.pack_into("<5q", data, 0, 3, 5, -7, 19, -11)

            overlap = bytearray([3]) * 4996
            overlap[-1] = 42

            def graph(orch, fail, cfg):
                second = host.tensor((1,), DataType.INT64, byte_offset=8)
                conflict = TaskArgs()
                conflict.add_tensor(host.tensor((2,), DataType.INT64), TensorArgType.INPUT)
                conflict.add_tensor(second, TensorArgType.INOUT, no_dep=True)
                with pytest.raises(ValueError, match="INPUT"):
                    orch.submit_sub(update, conflict)

                args = TaskArgs()
                args.add_tensor(host.tensor((1,), DataType.INT64), TensorArgType.INPUT)
                args.add_tensor(second, TensorArgType.INOUT)
                args.add_tensor(
                    host.tensor((2,), DataType.INT64, strides=(2,), byte_offset=16), TensorArgType.OUTPUT_EXISTING
                )
                view = worker.make_tensor_arg(overlap, shapes=(1000,) * 5, dtype=DataType.UINT8, strides=(1,) * 5)
                args.add_tensor(view, TensorArgType.INPUT, no_dep=True)
                if not automatic:
                    args.add_tensor(host.tensor((1,), DataType.UINT8, byte_offset=size - 1), TensorArgType.INPUT)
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
            worker.release_buffer(host)


def _update_sparse_sub_view(args):
    view = args[0]
    with view.buffer as data:
        stride = view.strides[0]
        assert view.byte_offset == 17
        assert (data[0], data[1], data[stride]) == (3, 0, 5)
        data[0], data[1], data[stride] = 7, 11, 13
    if args.scalar(0):
        raise ValueError("injected sparse SUB failure")


def _sparse_subworker_case():
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        handle = worker.register(_update_sparse_sub_view, kind="sub")
        worker.init()
        stride = 16 << 20
        host = worker._create_exportable_host_buffer(stride + 18)
        try:
            with host.host_view() as data:
                data[17], data[18], data[-1] = 3, 19, 5

            def graph(orch, run_args, _cfg):
                args = TaskArgs()
                tensor = host.tensor((2,), DataType.UINT8, strides=(stride,), byte_offset=17)
                args.add_tensor(tensor, TensorArgType.INOUT)
                args.add_scalar(run_args.scalar(0))
                orch.submit_sub(handle, args)

            entry = worker.register(graph, kind="orch")
            fail = TaskArgs()
            fail.add_scalar(1)
            with pytest.raises(RuntimeError, match="injected sparse SUB failure"):
                worker.run(entry, args=fail)
            with host.host_view() as data:
                assert (data[17], data[18], data[-1]) == (3, 19, 5)
            retry = TaskArgs()
            retry.add_scalar(0)
            worker.run(entry, args=retry)
            with host.host_view() as data:
                assert (data[17], data[18], data[-1]) == (7, 19, 13)
        finally:
            worker.release_buffer(host)


@pytest.mark.direct_mpi
def test_mpi_subworker_sparse_view_preserves_prefix_and_gaps_after_failure(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_sparse_subworker_case()")


def _check_sub_directions(args):
    source, target = args
    assert source.buffer.readonly and not target.buffer.readonly
    assert struct.unpack_from("<Q", source.buffer) == (7,)
    struct.pack_into("<Q", target.buffer, 0, 11)


def _check_sub_gap(args):
    with args[0].buffer.cast("B") as source, args[1].buffer.cast("B") as target:
        assert source.readonly and not target.readonly
        if args[0].shapes[0] == 2:
            assert (source[0], source[-1]) == (7, 9)
            target[0] = 11
        else:
            # Even a raw write into the writable view's gap must not change INPUT.
            assert source[0] == 11
            target[:] = b"abc"


def _subworker_gap_case():
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        handle = worker.register(_check_sub_gap, kind="sub")
        worker.init()
        stride = wire.MAX_STAGE_BYTES
        host = worker.create_buffer(stride + 1)
        try:
            with host.host_view() as data:
                data[0], data[-1] = 7, 9

            def graph(orch, _args, _cfg):
                # The one writable byte lies between the two INPUT elements.
                # Copying the read view would exceed the staging limit.
                source = host.tensor((2,), DataType.UINT8, strides=(stride,))
                for offset in (stride, 1):
                    args = TaskArgs()
                    args.add_tensor(source, TensorArgType.INPUT)
                    args.add_tensor(host.tensor((1,), DataType.UINT8, byte_offset=offset), TensorArgType.INOUT)
                    if offset == stride:
                        with pytest.raises(ValueError, match="INPUT"):
                            orch.submit_sub(handle, args)
                    else:
                        orch.submit_sub(handle, args)

                inverse = TaskArgs()
                inverse.add_tensor(host.tensor((1,), DataType.UINT8, byte_offset=1), TensorArgType.INPUT)
                inverse.add_tensor(host.tensor((2,), DataType.UINT8, strides=(2,)), TensorArgType.INOUT)
                orch.submit_sub(handle, inverse)

            worker.run(worker.register(graph, kind="orch"))
            with host.host_view() as data:
                assert bytes(data[:3]) == b"a\x0bc"
                assert data[-1] == 9
        finally:
            worker.release_buffer(host)


@pytest.mark.direct_mpi
def test_mpi_subworker_shares_sparse_input_and_protects_writable_gaps(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_subworker_gap_case()")


def _subworker_direction_case():
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        handle = worker.register(_check_sub_directions, kind="sub")
        worker.init()
        limit = wire.MAX_INLINE_PAYLOAD_BYTES
        buffers = [worker.create_buffer(limit + extra) for extra in (0, 64)]
        try:

            def member(buf, *, conflict, strided):
                args = TaskArgs()
                if strided:
                    source = buf.tensor((2,), DataType.UINT64, strides=(2,), byte_offset=buf.nbytes - 24)
                    offset = buf.nbytes - (8 if conflict else 16)
                else:
                    source = buf.tensor((buf.nbytes if conflict else buf.nbytes - 8,), DataType.UINT8)
                    offset = buf.nbytes - 8
                args.add_tensor(source, TensorArgType.INPUT)
                args.add_tensor(buf.tensor((1,), DataType.UINT64, byte_offset=offset), TensorArgType.INOUT, no_dep=True)
                return args

            def graph(orch, run_args, _cfg):
                strided = bool(run_args.scalar(0))
                valid = [member(buf, conflict=False, strided=strided) for buf in buffers]
                for index, buf in enumerate(buffers):
                    invalid = member(buf, conflict=True, strided=strided)
                    with pytest.raises(ValueError, match="INPUT"):
                        orch.submit_sub(handle, invalid)
                    group = valid.copy()
                    group[index] = invalid
                    with pytest.raises(ValueError, match="INPUT"):
                        orch.submit_sub_group(handle, group)
                frame = _callback_frame_for(worker)
                assert frame is not None and not frame.has_submitted_task
                resources = worker._building_run_resources
                assert resources is not None and not resources.mpi_host_views
                orch.submit_sub_group(handle, valid)

            entry = worker.register(graph, kind="orch")
            for strided in (False, True):
                for buf in buffers:
                    with buf.host_view() as view:
                        struct.pack_into("<Q", view, 0, 7)
                        struct.pack_into("<3Q", view, buf.nbytes - 24, 7, 8, 9)
                args = TaskArgs()
                args.add_scalar(int(strided))
                worker.run(entry, args=args)
                for buf in buffers:
                    with buf.host_view() as view:
                        expected = (7, 11, 9) if strided else (7, 8, 11)
                        assert struct.unpack_from("<3Q", view, buf.nbytes - 24) == expected
        finally:
            for buf in buffers:
                worker.release_buffer(buf)


@pytest.mark.direct_mpi
def test_mpi_subworker_checks_elements_before_group_admission(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_subworker_direction_case()")


def _subworker_budget_rejection_case():
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(5)])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        handle = worker.register(_increment_subworker_host_value, kind="sub")
        worker.init()
        large = worker._create_exportable_host_buffer(wire.MAX_STAGE_BYTES + 8)
        small = worker.create_buffer(8)

        def member(buf, offset):
            args = TaskArgs()
            args.add_tensor(buf.tensor((1,), DataType.INT64, byte_offset=offset), TensorArgType.INOUT)
            return args

        def graph(orch, _args, _cfg):
            last = member(large, wire.MAX_STAGE_BYTES - 8)
            over = member(large, wire.MAX_STAGE_BYTES)
            valid = member(small, 0)
            with pytest.raises(ValueError, match="512 MiB"):
                orch.submit_sub(handle, over)
            with pytest.raises(ValueError, match="512 MiB"):
                orch.submit_sub_group(handle, [valid] * 4 + [over])
            with pytest.raises(ValueError, match="staging budget"):
                orch.submit_sub_group(handle, [last] * 5)
            too_many = member(small, 0)
            for _ in range(wire.MAX_SCALARS):
                valid.add_scalar(0)
                too_many.add_scalar(0)
            too_many.add_scalar(0)
            with pytest.raises(ValueError, match="scalar count"):
                orch.submit_sub_group(handle, [valid, too_many])
            resources = worker._building_run_resources
            assert resources is not None
            assert not resources.touched_identities
            assert not resources.mpi_host_views
            frame = _callback_frame_for(worker)
            assert frame is not None and not frame.has_submitted_task
            orch.submit_sub(handle, valid)

        run = worker.submit(worker.register(graph, kind="orch"))
        try:
            worker.release_buffer(large)
        finally:
            run.wait()
        with small.host_view() as data:
            assert struct.unpack_from("<q", data) == (2,)
        worker.release_buffer(small)


@pytest.mark.direct_mpi
def test_mpi_subworker_rejects_budget_before_pinning_or_admission(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_subworker_budget_rejection_case()")


def _share_or_copy(args):
    with args[0].buffer.cast("B") as shared, args[1].buffer.cast("B") as private:
        assert shared[0] == private[0] == 7
        shared[0] = private[0] = 31
        if args.scalar(0):
            raise ValueError("injected mixed SUB failure")


def _mark_dependent(args):
    args[0].buffer.cast("B")[0] = 99


def _mixed_sub_storage_case():
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        fn = worker.register(_share_or_copy, kind="sub")
        dependent = worker.register(_mark_dependent, kind="sub")
        worker.init()
        offset = wire.MAX_STAGE_BYTES + 7
        host = worker.create_buffer(offset + 1)
        try:
            for n in (8, 16 << 20):
                copy = worker._create_exportable_host_buffer(n)
                try:

                    def graph(orch, run_args, _cfg, copy=copy, n=n):
                        args = TaskArgs()
                        args.add_tensor(host.tensor((1,), DataType.UINT8, byte_offset=offset), TensorArgType.INOUT)
                        args.add_tensor(copy.tensor((n,), DataType.UINT8), TensorArgType.INOUT)
                        args.add_scalar(run_args.scalar(0))
                        orch.submit_sub(fn, args)
                        if run_args.scalar(0):
                            after = TaskArgs()
                            after.add_tensor(host.tensor((1,), DataType.UINT8, byte_offset=offset), TensorArgType.INOUT)
                            orch.submit_sub(dependent, after)

                    entry = worker.register(graph, kind="orch")
                    with copy.host_view() as data:
                        data[0] = 7
                    for fail in (1, 0):
                        with host.host_view() as data:
                            data[offset] = 7
                        args = TaskArgs()
                        args.add_scalar(fail)
                        if fail:
                            with pytest.raises(RuntimeError, match="injected mixed SUB failure"):
                                worker.run(entry, args=args)
                        else:
                            worker.run(entry, args=args)
                        with host.host_view() as data:
                            assert data[offset] == 31
                        with copy.host_view() as data:
                            assert data[0] == (7 if fail else 31)
                finally:
                    worker.release_buffer(copy)
        finally:
            worker.release_buffer(host)


@pytest.mark.direct_mpi
def test_sub_mixed_shared_and_private_failure(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_mixed_sub_storage_case()")


def _check_and_fill_subworker(args):
    data = args[0].buffer.cast("B")
    assert bytes(data) == b"\x11" * len(data)
    data[:] = b"\x22" * len(data)
    if args.scalar(0):
        raise ValueError("injected large SUB failure")


def _large_subworker_group_case(size=16 << 20):
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub", worker_id=i) for i in (8, 3)])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        handle = worker.register(_check_and_fill_subworker, kind="sub")
        worker.init()
        buffers = [worker.create_buffer(n) for n in (wire.MAX_INLINE_PAYLOAD_BYTES, size)]
        try:
            members = []
            for buf in buffers:
                with buf.host_view() as data:
                    data[:] = b"\x11" * buf.nbytes
                args = TaskArgs()
                args.add_tensor(buf.tensor((buf.nbytes,), DataType.UINT8), TensorArgType.INOUT)
                args.add_scalar(0)
                members.append(args)
            large = buffers[1]
            fail = TaskArgs()
            fail.add_tensor(large.tensor((large.nbytes,), DataType.UINT8), TensorArgType.INOUT)
            fail.add_scalar(1)
            with pytest.raises(RuntimeError, match="injected large SUB failure"):
                worker.run(
                    worker.register(lambda orch, _args, _cfg: orch.submit_sub(handle, fail, worker=3), kind="orch")
                )
            with large.host_view() as data:
                assert bytes(data) == b"\x22" * large.nbytes
                data[:] = b"\x11" * large.nbytes
            worker.run(worker.register(lambda orch, _args, _cfg: orch.submit_sub_group(handle, members), kind="orch"))
            for buf in buffers:
                with buf.host_view() as data:
                    assert bytes(data) == b"\x22" * buf.nbytes
        finally:
            for buf in buffers:
                worker.release_buffer(buf)


@pytest.mark.direct_mpi
@pytest.mark.parametrize("size", [2 << 20, 16 << 20])
def test_mpi_subworker_mixed_group_after_large_failure(require_mpi, size):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case(f"_large_subworker_group_case({size})")


def _forward_large_group(orch, args, _cfg):
    members = []
    for i in range(args.tensor_count()):
        member = TaskArgs()
        member.add_tensor(args.tensor(i), TensorArgType.INOUT)
        member.add_scalar(int(args.scalar(0) == i))
        members.append(member)
    orch.submit_sub_group(args.handle(0), members)


def _nested_large_group_case():
    ids = list(range(4))
    stage = WorkerSpec(3, name="stage", children=[WorkerSpec(kind="sub") for _ in ids])
    with Worker(WorkerSpec(4, children=[stage]), platform="a2a3sim", transport="mpi") as worker:
        scope = worker.child("stage")
        update = scope.register(_check_and_fill_subworker, kind="sub")
        forward = scope.register("tests.ut.py.test_mpi_direct:_forward_large_group", kind="orch")
        worker.init()
        buffers = [worker.create_buffer((5 + i) << 20) for i in ids]
        try:

            def graph(orch, _args, cfg):
                child = TaskArgs()
                for buf in buffers:
                    child.add_tensor(buf.tensor((buf.nbytes,), DataType.UINT8), TensorArgType.INOUT)
                child.add_handle(update)
                child.add_scalar(failed)
                orch.submit_next_level(forward, child, cfg, worker=0)

            entry = worker.register(graph, kind="orch")
            for failed in (0, len(ids), 3, len(ids)):
                for buf in buffers:
                    with buf.host_view() as data:
                        data[:] = b"\x11" * buf.nbytes
                if failed < len(ids):
                    with pytest.raises(RuntimeError, match="injected large SUB failure"):
                        worker.run(entry)
                    with buffers[failed].host_view() as data:
                        assert bytes(data) == b"\x22" * len(data)
                else:
                    worker.run(entry)
                    for buf in buffers:
                        with buf.host_view() as data:
                            assert bytes(data) == b"\x22" * len(data)
        finally:
            for buf in buffers:
                worker.release_buffer(buf)


@pytest.mark.direct_mpi
def test_nested_large_group_reuses_routes_after_member_failure(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_nested_large_group_case()")


def _a5_subworker_pool_case(directory):
    root = Path(directory)
    gate, entered = root / "gate", root / "entered"
    os.mkfifo(gate)
    os.mkfifo(entered)
    with (
        Worker(
            WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]), platform="a5sim", transport="mpi"
        ) as worker,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
        os.fdopen(os.open(entered, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as started,
    ):
        handle = worker.register(transfer, kind="sub")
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
        WorkerSpec(3, children=[WorkerSpec(kind="sub", worker_id=i) for i in (8, 3)]),
        platform="a2a3sim",
        transport="mpi",
        session_timeout_s=5,
    )
    disconnected = False
    try:
        target = worker.register(_exit_after_subworker_update, children=[worker.topology.subworkers[1]])
        worker.init()
        host = worker._create_exportable_host_buffer(8)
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


@pytest.mark.skipif(sys.platform != "linux", reason="local MPI FD channel")
@pytest.mark.parametrize("upload", [False, True])
def test_lost_host_copy_fences_storage_until_peer_drain(upload):
    from _task_interface import _HostCopyUnconfirmed  # noqa: PLC0415

    parent, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    parent.setblocking(False)
    size = wire.MAX_INLINE_PAYLOAD_BYTES + 1
    with _mpi_buffer_session(3) as (worker, native), parent, peer:
        worker._mpi_host_links[0] = parent
        host = worker.create_buffer(size)
        device = Mock(_remote_ref=(7, 1), _owner_slot=0)
        native.import_copy_host_fd.return_value = True

        def copy():
            worker._copy_mpi_device_buffer(device, host, 0, 0, size, to_device=upload)

        class RefusePin(dict):
            def __setitem__(self, key, value):
                raise MemoryError("pin refused")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(worker, "_pending_host_copies", RefusePin())
            with pytest.raises(MemoryError, match="pin refused"):
                copy()
            native.remote_l2_memory_control.assert_not_called()

        # A validated error reply ends the borrow. The next call may retry.
        native.remote_l2_memory_control.side_effect = RuntimeError("confirmed failure")
        with pytest.raises(RuntimeError, match="confirmed failure"):
            copy()
        native.remote_l2_memory_control.side_effect = _HostCopyUnconfirmed("lost reply")
        with pytest.raises(_HostCopyUnconfirmed):
            copy()
        with pytest.raises(BufferError):
            host.host_view()
        with pytest.raises(BufferError):
            worker.release_buffer(host)
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.close()
        assert not host.closed
        peer.close()
        worker.close()
        assert not worker._pending_host_copies
        assert parent.fileno() < 0
        assert host.closed


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Host descriptors")
def test_distinct_mpi_copy_commands():
    commands = wire.ControlName
    assert len(commands.__members__) == len(commands)
    assert [commands(i).name for i in (51, 52, 53, 55, 62)] == [
        "OPEN_HOST_INOUT",
        "CLOSE_HOST_INOUT",
        "TAKE_HOST_CHUNK",
        "ZERO_HOST_RANGE",
        "COPY_HOST_FD",
    ]


@pytest.mark.skipif(sys.platform != "linux", reason="local MPI FD channel")
@pytest.mark.parametrize("late_close", [False, True])
def test_single_import_rolls_back_before_publication(late_close, tmp_path, monkeypatch):
    class Refuse(dict):
        def __setitem__(self, key, record):
            self.record = record
            raise MemoryError("registration failed")

    close = os.close

    def fail_close(fd):
        close(fd)
        raise OSError("late close")

    with _mpi_buffer_session(3) as (worker, _), (tmp_path / "file").open("w+b") as f:
        f.truncate(8)
        stage = remote_l3_session._HostImports(worker, True)
        send, receive = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        key = wire.HOST_FD_KEY.pack(b"12345678", 1, 1)
        access = int(remote_l3_session.AccessMode.READWRITE)
        data = key + struct.pack("<QB", 8, access)
        with send, receive, monkeypatch.context() as patch:
            stage.link = receive
            socket.send_fds(send, [key], [f.fileno()])
            if late_close:
                patch.setattr(remote_l3_session, "os", SimpleNamespace(close=fail_close))
            else:
                patch.setattr(stage, "imports", Refuse())
            with pytest.raises(OSError if late_close else MemoryError):
                stage._import(data, reject=False)
            assert not stage.imports and not worker._buffers
            if not late_close:
                assert stage.imports.record.closed


def _internal_host_copies():
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(kind="sub")])
    with Worker(spec, platform="a2a3sim", transport="mpi") as worker:
        increment = worker.register(_increment_subworker_host_value, kind="sub")
        worker.init()
        memory = worker.device_memory(worker_id=0)
        size = wire.MAX_INLINE_PAYLOAD_BYTES + 1
        device = memory.malloc(size + 2)
        host = worker.create_buffer(size + 2)
        control = worker._mpi_device_control
        commands = []

        def observe(target, command, packet):
            commands.append(command)
            return control(target, command, packet)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(worker, "_mpi_device_control", observe)
                for count in (size - 2, size - 1, size, 5):
                    if count in (size - 1, size):
                        worker.release_buffer(host)
                        host = worker.create_buffer(size + 2)
                    expected = b"." + b"x" * count + b"." * (size + 1 - count)
                    with host.host_view() as view:
                        view[:] = expected
                    worker.copy_to(device, host, src_offset=1, dst_offset=2, nbytes=count)
                    with host.host_view() as view:
                        view[1 : 1 + count] = bytes(count)
                    worker.copy_from(host, device, src_offset=2, dst_offset=1, nbytes=count)
                    with host.host_view() as view:
                        assert bytes(view) == expected
            inline = [wire.ControlName.COPY_TO_REMOTE, wire.ControlName.COPY_FROM_REMOTE]
            assert commands == inline * 2 + [wire.ControlName.COPY_HOST_FD] * 4

            # The same backing is already imported by L2. SUB must establish its
            # own mapping and finish its write before the next device transfer.
            with host.host_view() as view:
                struct.pack_into("<q", view, 0, 31)
            args = TaskArgs()
            args.add_tensor(host.tensor((1,), DataType.INT64), TensorArgType.INOUT)

            def submit(orch, run_args, _cfg):
                orch.submit_sub(increment, run_args)

            worker.run(worker.register(submit, kind="orch"), args=args)
            worker.copy_to(device, host, nbytes=8)
            worker.copy_from(host, device, nbytes=8)
            with host.host_view() as view:
                assert struct.unpack_from("<q", view) == (33,)
        finally:
            worker.release_buffer(host)
            memory.free(device)


@pytest.mark.direct_mpi
def test_mpi_internal_host_copy_reuses_local_fd(require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case("_internal_host_copies()")


def _two_live_buffer_owners():
    def controller():
        return Worker(_chips(0), platform="a2a3sim", transport="mpi")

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


def _update_private_file_views(args):
    (value,) = struct.unpack_from("<f", args[0].buffer)
    struct.pack_into("<f", args[0].buffer, 0, value + 47)
    struct.pack_into("<f", args[1].buffer, 0, 23)
    if args.scalar(0):
        raise ValueError("injected failure after updating both views")


def _private_file_copy_case(path):
    import torch  # noqa: PLC0415

    Path(path).write_bytes(bytes(16))
    target = torch.from_file(path, shared=False, size=4, dtype=torch.float32)
    target[1] = 3
    with Worker(_cpu_stage(7), platform="a2a3sim", transport="mpi") as worker:
        update = worker.register(_update_private_file_views, kind="sub")
        value = worker.make_tensor_arg(target[1:2], shapes=(1,), dtype=DataType.FLOAT32)
        assert value.buffer.backend_kind == BackendKind.OWNER_HOST
        worker.init()
        assert worker._mpi_direct_session is not None
        target[1] = 7
        output = worker.make_tensor_arg(target[2:3], shapes=(1,), dtype=DataType.FLOAT32)
        assert output.buffer.identity == value.buffer.identity

        def submit(orch, args, _config):
            orch.submit_sub(update, args)

        entry = worker.register(submit, kind="orch")

        def run(fail):
            args = TaskArgs()
            args.add_tensor(value, TensorArgType.INOUT)
            args.add_tensor(output, TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(fail)
            worker.run(entry, args)

        with pytest.raises(RuntimeError, match="injected failure after updating both views"):
            run(1)
        assert target.tolist() == [0, 7, 0, 0]
        run(0)
        assert target.tolist() == [0, 54, 23, 0]
        assert Path(path).read_bytes() == bytes(16)


@pytest.mark.direct_mpi
def test_mpi_subworker_writes_back_private_file_views_only_on_success(tmp_path, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _run_mpi_subworker_case(f"_private_file_copy_case({str(tmp_path / 'private.bin')!r})")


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
def test_cpu_subworker_default_transport_and_large_offset(automatic, platform, transport, mpi, require_mpi):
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
        Worker(
            WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]), platform="a2a3sim", transport="mpi"
        ) as worker,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
    ):
        handle = worker.register(transfer, kind="sub")
        worker.init()
        limit = wire.MAX_STAGE_BYTES
        active = worker.create_buffer(8)
        unused = worker.create_buffer(8)
        large = worker._create_exportable_host_buffer(limit + 8)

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
            with pytest.raises(ValueError, match="512 MiB"):
                if grouped:
                    orch.submit_sub_group(handle, [first, last])
                else:
                    orch.submit_sub(handle, first)

        try:
            run = worker.submit(worker.register(graph, kind="orch"))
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

    def loop(*_args, cleanup_errors, **_kwargs):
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


def test_nested_l3_reports_heartbeat_reader_failure_to_supervisor(monkeypatch):
    topology = MpiDirectTopology.from_dict(_topology_dict())
    error = RuntimeError("timed out waiting for HEALTH frame")
    channel = Mock(_health_error=error)
    worker, reporter = Mock(), Mock()
    failure = Mock(requested=threading.Event())
    progress = Mock()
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

    failure.request.assert_called_once_with(error)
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

    def receive(_mpi, _world, _source, tag=None, _frames=None):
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
    with pytest.raises(ValueError, match="session_timeout_s must be a positive finite number"):
        Worker(_cpu_stage(), transport="mpi", session_timeout_s=timeout)


def test_health_timeout_is_independent_of_native_command_timeout():
    with Worker(
        WorkerSpec(4, children=[_chips(0), _chips(1)]),
        platform="a2a3sim",
        transport="mpi",
        session_timeout_s=3,
        health_timeout_s=6,
    ) as worker:
        assert worker._owned_mpi_launch is not None
        assert worker._owned_mpi_launch.topology.effective_health_timeout_s == 6
        native = Mock()
        worker._worker = native
        try:
            worker._activate_mpi_direct_workers(time.monotonic() + 5)
            assert native.add_remote_l3_mpi.call_count == 2
            assert all(call.args[-2:] == (3.0, 3) for call in native.add_remote_l3_mpi.call_args_list)
        finally:
            worker._worker = None


def _copy_window_bytes(args):
    source, *owner_views, target = args
    assert source.buffer.readonly
    assert source.byte_offset == target.byte_offset == args.scalar(1) + 1
    assert struct.unpack_from("BB", source.buffer) == (2, 3)
    struct.pack_into("<H", target.buffer, 0, struct.unpack_from("<H", source.buffer)[0])
    assert struct.unpack_from("BB", source.buffer) == (2, 3)
    for view in owner_views:
        assert struct.unpack_from("BB", view.buffer) == (2, 3)


def _forward_peer_windows(orch, args, _config):
    from simpler.buffer import AccessMode, ImportContext, ImportRegistry  # noqa: PLC0415
    from simpler.comm_endpoints import HOST_CPU  # noqa: PLC0415

    source, target = args.tensor(0), args.tensor(args.tensor_count() - 1)
    assert source.buffer.access == AccessMode.READ and target.buffer.access == AccessMode.WRITE
    assert args.tag(args.tensor_count() - 1) == TensorArgType.OUTPUT_EXISTING
    assert source.buffer.nbytes == target.buffer.nbytes == args.scalar(1) + 4
    assert source.byte_offset == target.byte_offset == args.scalar(1) + 1
    windows = orch._worker._mpi_host_windows
    origin = windows[source.buffer.identity].origin
    assert (source.buffer.window_origin, target.buffer.window_origin) == (1, args.scalar(0))
    assert origin[2:] == (0, args.scalar(1) + 10)
    assert windows[target.buffer.identity].origin == origin
    orch.set_tensor_data(target, (0,), 2)
    if args.tensor_count() == 3:
        # On the owner, child dependencies must match ordinary views of the allocation.
        assert origin[0] == args.tensor(1).buffer.identity
    with closing(ImportRegistry(ImportContext(deployment=HOST_CPU))) as imports:
        assert imports.materialize(source.buffer).base != imports.materialize(target.buffer).base
    with pytest.raises(ValueError, match="access"):
        TaskArgs().add_tensor(target, TensorArgType.INPUT)

    copy = args.handle(0)
    with pytest.raises(ValueError, match="access"):
        invalid = TaskArgs()
        invalid.add_tensor(source, TensorArgType.INOUT, no_dep=True)
        orch.submit_sub(copy, invalid, worker=15)
    # The imported window grants four bytes, but the caller declared only bytes 1 and 2.
    outside = TaskArgs()
    outside.add_tensor(target.buffer.tensor((1,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING, no_dep=True)
    with pytest.raises(ValueError):
        orch.submit_sub(copy, outside, worker=15)
    if args.tensor_count() == 3:
        # The owner's writable backing does not override the caller's INPUT declaration.
        rewrite = TaskArgs()
        rewrite.add_tensor(args.tensor(1), TensorArgType.INOUT)
        with pytest.raises(ValueError, match="INPUT"):
            orch.submit_sub(copy, rewrite, worker=15)
    child = TaskArgs()
    child.add_tensor(source, TensorArgType.INPUT)
    if args.tensor_count() == 3:
        child.add_tensor(args.tensor(1), TensorArgType.INPUT)
    child.add_tensor(target, TensorArgType.OUTPUT_EXISTING)
    child.add_scalar(target.buffer.window_origin)
    child.add_scalar(args.scalar(1))
    orch.submit_sub(copy, child, worker=15)


@pytest.mark.direct_mpi
@pytest.mark.parametrize("owner_id", [0, 1])
@pytest.mark.parametrize(
    ("dst_start", "pad"), [(5, 0), (3, 0), (3, 1 << 20)], ids=["disjoint", "overlap", "chunked-overlap"]
)
def test_forward_windows_of_one_allocation_to_subworker(require_mpi, owner_id, dst_start, pad):
    require_mpi(native=True, default_mpich=True)
    with Worker(WorkerSpec(4, children=[_cpu_stage(), _cpu_stage(15)]), platform="a2a3sim", transport="mpi") as worker:
        copy = worker.register(_copy_window_bytes, kind="sub", level=2)
        forward = worker.child(worker.topology.workers[1]).register(
            "tests.ut.py.test_mpi_direct:_forward_peer_windows", kind="orch"
        )
        worker.init()
        owner = worker.remote_malloc(worker=owner_id, nbytes=pad + 10)
        data = (ctypes.c_ubyte * (pad + 10))()
        data[pad:] = range(10)
        worker.remote_copy_to(owner, data, len(data))
        src = worker.remote_import(worker.remote_export(owner, offset=1, nbytes=pad + 4), worker=1, access="read")
        dst = worker.remote_import(
            worker.remote_export(owner, offset=dst_start, nbytes=pad + 4), worker=1, access="write"
        )

        def dispatch(orch, _args, config):
            source = RemoteTensorRef(src, offset=pad + 1, shape=(2,), dtype=DataType.UINT8)
            if dst_start == 3:
                # Owner byte pad + 3 belongs to both imports. Only the actual Tensor views must be disjoint.
                conflict = RemoteTensorRef(dst, offset=pad, shape=(2,), dtype=DataType.UINT8)
                operands = [(source, TensorArgType.INPUT), (conflict, TensorArgType.OUTPUT_EXISTING)]
                for order in (operands, reversed(operands)):
                    invalid = TaskArgs()
                    for view, tag in order:
                        invalid.add_tensor(view, tag)
                    with pytest.raises(ValueError, match="INPUT"):
                        orch.submit_next_level(forward, invalid, config, worker=1)
                    with pytest.raises(ValueError, match="INPUT"):
                        orch.submit_next_level_group(forward, [invalid], config, workers=[1])

            task = TaskArgs()
            task.add_tensor(source)
            if owner_id == 1:
                task.add_tensor(RemoteTensorRef(owner, offset=pad + 2, shape=(2,), dtype=DataType.UINT8))
            task.add_tensor(
                RemoteTensorRef(dst, offset=pad + 1, shape=(2,), dtype=DataType.UINT8), TensorArgType.OUTPUT_EXISTING
            )
            task.add_handle(copy)
            task.add_scalar(dst_start)
            task.add_scalar(pad)
            orch.submit_next_level(forward, task, config, worker=1)

        worker.run(worker.register(dispatch, kind="orch"))
        worker.remote_release_import(src)
        worker.remote_release_import(dst)
        worker.remote_copy_from(owner, data, len(data))
        expected = list(range(10))
        expected[dst_start + 1 : dst_start + 3] = [2, 3]
        assert bytes(data) == bytes(pad) + bytes(expected)
        worker.remote_free(owner)


def _check_read_only_window(orch, args, _config):
    from simpler.buffer import AccessMode, ImportContext, ImportRegistry, MappedArg  # noqa: PLC0415
    from simpler.comm_endpoints import HOST_CPU  # noqa: PLC0415
    from simpler.task_interface import ArgDirection, TensorTransfer, _validate_chip_directions  # noqa: PLC0415

    tensor = args.tensor(0)
    assert tensor.buffer.access == AccessMode.READ
    assert tensor.buffer.nbytes == 4 and tensor.byte_offset == 1
    assert orch.get_tensor_data(tensor, (0,)) == args.scalar(0)
    with pytest.raises(ValueError):
        orch.set_tensor_data(tensor, (0,), 0)
    with orch.host_view(tensor) as values:
        assert values.readonly
        assert values.tolist() == [args.scalar(0), 44]
    for tag in (TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.OUTPUT):
        with pytest.raises(ValueError, match="access"):
            TaskArgs().add_tensor(tensor, tag)
    with pytest.raises(ValueError, match="extends past"):
        tensor.buffer.tensor((1,), DataType.UINT8, byte_offset=4)
    window = tensor.buffer.tensor((4,), DataType.UINT8)
    with pytest.raises(ValueError):
        orch.host_view(window)
    child = TaskArgs()
    child.add_tensor(window, TensorArgType.INPUT, transfer=TensorTransfer.H2D)
    # An INPUT tag must not let a CHIP callable write the read-only window.
    writer = ChipCallable.build(signature=[ArgDirection.OUT], func_name="write", binary=b"x", children=[])
    with pytest.raises(ValueError, match="direction.*conflicts"):
        _validate_chip_directions(writer, child)
    with closing(ImportRegistry(ImportContext(deployment=HOST_CPU))) as imports:
        imported = imports.materialize(tensor.buffer)
        assert ctypes.string_at(imported.base + tensor.byte_offset, 2) == bytes((args.scalar(0), 44))
        mapped = MappedArg(
            imported, tensor.byte_offset, tensor.shapes, tensor.strides, tensor.dtype, TensorArgType.INPUT
        )
        with mapped.buffer as data:
            assert data.readonly
            assert bytes(data[:2]) == bytes((args.scalar(0), 44))


@pytest.mark.direct_mpi
def test_two_live_mpi_trees_reject_foreign_allocations_and_imports(require_mpi):
    require_mpi(native=True, default_mpich=True)

    sub = WorkerSpec(kind="sub")
    tree = WorkerSpec(
        4,
        children=[
            WorkerSpec(3, name="l3_a", worker_id=25, children=[sub]),
            WorkerSpec(3, name="l3_b", worker_id=7, children=[sub]),
        ],
    )

    def controller():
        return Worker(tree, platform="a2a3sim", transport="mpi")

    with controller() as left, controller() as right:
        target = right.register(_check_read_only_window, kind="orch", children=right.topology.workers)
        left.init()
        right.init()
        with pytest.raises(ValueError, match="direct"):
            right.remote_malloc(worker=left.topology["l3_a"], nbytes=8)
        with pytest.raises(ValueError, match="unknown"):
            right.remote_malloc(worker=0, nbytes=8)
        first = left.remote_malloc(worker=25, nbytes=8)
        second = right.remote_malloc(worker=right.topology["l3_a"], nbytes=8)
        assert first.owner_worker_id == second.worker_id == second.owner_worker_id == 25
        assert (first._buffer_id, first._generation) == (second._buffer_id, second._generation)
        pairs = ((left, first, 41), (right, second, 42))
        for worker, buf, value in pairs:
            worker.remote_copy_to(buf, (ctypes.c_ubyte * 8)(0, 1, 42, value, 44, 45, 6, 7), 8)
        exports = [w.remote_export(buf, offset=2, nbytes=4, access="read") for w, buf, _ in pairs]
        assert exports[0].owner_worker_id == exports[1].owner_worker_id == 25
        with pytest.raises(ValueError, match="direct"):
            right.remote_import(exports[1], worker=left.topology["l3_b"])
        a = left.remote_import(exports[0], worker=7)
        b = right.remote_import(exports[1], worker=right.topology["l3_b"])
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
def test_remote_copies_obey_host_declarations_in_owner_coordinates(require_mpi):
    require_mpi(native=True, default_mpich=True)
    stages = [WorkerSpec(3, worker_id=i, children=[WorkerSpec(kind="sub")]) for i in (25, 7)]
    with Worker(WorkerSpec(4, children=stages), platform="a2a3sim", transport="mpi") as worker:
        worker.init()
        owner = worker.remote_malloc(worker=25, nbytes=10)
        other = worker.remote_malloc(worker=7, nbytes=10)
        data = (ctypes.c_ubyte * 10)(*range(10))
        worker.remote_copy_to(owner, data, 10)
        peer = worker.remote_import(worker.remote_export(owner, offset=2, nbytes=4), worker=7, access="read")
        args = TaskArgs()
        args.add_tensor(RemoteTensorRef(peer, offset=1, shape=(2,), dtype=DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(RemoteTensorRef(owner, offset=6, shape=(2,), dtype=DataType.UINT8), TensorArgType.INOUT)

        def graph(_orch, _args, _cfg):
            pair = (ctypes.c_ubyte * 2)(70, 71)
            with pytest.raises(ValueError, match="INPUT"):
                worker.remote_copy_to(owner, pair, 2, offset=3)
            with pytest.raises(ValueError, match="declared"):
                worker.remote_copy_from(owner, pair, 2, offset=4)
            assert list(pair) == [70, 71]
            worker.remote_copy_to(owner, pair, 2, offset=6)
            worker.remote_copy_from(owner, pair, 2, offset=3)
            assert list(pair) == [3, 4]
            worker.remote_copy_to(other, pair, 2, offset=3)

        worker.run(worker.register(graph, kind="orch"), args=args)
        worker.remote_copy_from(owner, data, 10)
        assert list(data) == [0, 1, 2, 3, 4, 5, 70, 71, 8, 9]
        worker.remote_release_import(peer)
        worker.remote_free(other)
        worker.remote_free(owner)


@pytest.mark.direct_mpi
def test_direct_mpi_read_only_window_survives_owner_free_until_last_run(require_mpi):
    require_mpi(native=True, default_mpich=True)
    with Worker(WorkerSpec(4, children=[_cpu_stage(), _cpu_stage(15)]), platform="a2a3sim", transport="mpi") as worker:
        check = worker.child(worker.topology.workers[1]).register(
            "tests.ut.py.test_mpi_direct:_check_read_only_window", kind="orch"
        )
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
    tensor = args.tensor(0)
    with pytest.raises(ValueError, match="access"):
        TaskArgs().add_tensor(tensor, TensorArgType.INPUT)
    with pytest.raises(ValueError, match="extends past"):
        tensor.buffer.tensor((2,), DataType.UINT8, byte_offset=3)
    # An OUTPUT can be read back only if the physical grant permits reads.
    orch.set_tensor_data(tensor, (2,), 73)
    with pytest.raises(ValueError, match="readable"):
        orch.get_tensor_data(tensor, (2,))
    child = TaskArgs()
    child.add_tensor(tensor[:2], TensorArgType.OUTPUT_EXISTING)
    orch.submit_sub(args.handle(0), child, worker=15)


@pytest.mark.direct_mpi
def test_direct_mpi_forwarded_window_honors_narrower_import_access(require_mpi):
    require_mpi(native=True, default_mpich=True)
    with Worker(WorkerSpec(4, children=[_cpu_stage(), _cpu_stage(15)]), platform="a2a3sim", transport="mpi") as worker:
        write = worker.register(_write_window, kind="sub", level=2)
        forward = worker.child(worker.topology.workers[1]).register(
            "tests.ut.py.test_mpi_direct:_forward_window_output", kind="orch"
        )
        worker.init()
        owner = worker.remote_malloc(worker=0, nbytes=8)
        worker.remote_copy_to(owner, (ctypes.c_ubyte * 8)(*range(40, 48)), 8)
        exported = worker.remote_export(owner, offset=2, nbytes=4, access="readwrite")
        peer = worker.remote_import(exported, worker=1, access="write")

        def dispatch(orch, _args, config):
            task = TaskArgs()
            view = RemoteTensorRef(peer, offset=1, shape=(3,), dtype=DataType.UINT8)
            task.add_tensor(view, TensorArgType.OUTPUT_EXISTING)
            task.add_handle(write)
            orch.submit_next_level(forward, task, config, worker=1)

        worker.run(worker.register(dispatch, kind="orch"))
        worker.remote_release_import(peer)
        result = (ctypes.c_ubyte * 8)()
        worker.remote_copy_from(owner, result, 8)
        assert tuple(result) == (40, 41, 42, 71, 72, 73, 46, 47)
        worker.remote_free(owner)


@pytest.mark.parametrize("missing", [False, True])
def test_worker_launcher_requires_every_rank_to_confirm_cleanup(missing):
    topology = MpiDirectTopology.from_dict(_topology_dict(second_host="192.0.2.20"))
    ledger = MpiDirectCleanupLedger(topology, "job", 91)
    for rank, report in ledger.snapshot().items():
        incomplete = missing and rank == 2
        ledger.accept(
            replace(
                report,
                sequence=1 if incomplete else 2,
                command="not_observed" if rank == 0 else "observed",
                cleanup="unknown" if incomplete else "succeeded",
            ).to_dict()
        )

    proc = Mock(poll=Mock(return_value=0), wait=Mock(return_value=0))
    failed = threading.Event()
    receiver = Mock(wait_for_failure=failed.wait, request_failure=lambda _reason: failed.set())
    with closing(socket.socket()) as control:
        status = supervisor_mod._wait_for_runtime_failure(proc, receiver, ledger, 0.01, control)
    assert (status != 0) == missing
