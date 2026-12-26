# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch declared Worker trees through Direct MPI."""

import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec, mpi_direct_runtime
from simpler import worker as worker_module
from simpler._worker_tree import WorkerPlan
from simpler.mpi_direct_topology import MpiDirectTopology, load_runtime_manifest_data, mpi_deployment
from simpler.startup_artifacts import StartupArtifactSpec
from simpler.startup_preparation import NodeStartupHook
from simpler.task_interface import TaskArgs

from tests.ut.py.test_worker._harness import requires_sim_binaries


def test_recursive_runtime_manifest_preserves_names_and_logical_ids():
    host = "127.0.0.1"
    topology = MpiDirectTopology.from_dict(
        {
            "controller_level": 6,
            "controller_name": "site",
            "controller_host": host,
            "controller_platform": "a2a3sim",
            "heap_ring_size": 0,
            "executor_ranks": [
                {
                    "rank": 1,
                    "worker_id": 0,
                    "level": 5,
                    "host": host,
                    "platform": "a2a3sim",
                    "logical_id": 25,
                    "name": "cluster",
                },
                {
                    "rank": 2,
                    "worker_id": 0,
                    "level": 0,
                    "host": host,
                    "platform": "a2a3sim",
                    "parent_rank": 1,
                    "runtime": "python",
                    "subworker_id": 7,
                    "name": "cpu",
                },
            ],
        }
    )
    restored, _ = load_runtime_manifest_data(json.loads(json.dumps(topology.runtime_manifest(123))))
    assert restored.heap_ring_size == 0
    tree = restored.worker_topology()
    assert tree.name == "site"
    assert tree["cluster"].worker_id == 25
    cpu = tree["cluster"]["cpu"]
    assert (cpu.kind, cpu.level, cpu.worker_id) == ("sub", 4, 7)


def test_host_grouping_preserves_declaration_order_and_parent(monkeypatch):
    root, peer = "192.0.2.10", "192.0.2.20"
    monkeypatch.setattr("_task_interface._local_ipv4_addresses", lambda: [root])
    spec = WorkerSpec(
        4,
        name="pod",
        host=root,
        children=[
            WorkerSpec(3, name="l3_a", worker_id=25, children=[WorkerSpec(2, device_id=1, host=peer)]),
            WorkerSpec(kind="sub", worker_id=7, name="notify", host=peer),
            WorkerSpec(
                3,
                name="l3_b",
                host=peer,
                worker_id=7,
                children=[
                    WorkerSpec(kind="sub", name="cpu", worker_id=25),
                    WorkerSpec(2, name="chip", host=root, device_id=1, worker_id=25),
                ],
            ),
        ],
    )
    settings = dict(
        platform="a2a3sim",
        runtime="host_build_graph",
        comm_profile="sim",
        startup_timeout_s=123,
        session_timeout_s=9,
        py_control_timeout_s=7.25,
        collect_across_runs=True,
    )
    plan = WorkerPlan.resolve(spec, settings)
    topology = MpiDirectTopology.from_dict(mpi_deployment(plan))
    assert topology.hosts == (root, root, root, peer, peer, peer, peer)
    assert (topology.startup_timeout_s, topology.session_timeout_s) == (123, 9)
    assert topology.py_control_timeout_s == 7.25
    assert [item.public_worker_id for item in topology.children_of(0)] == [7, 25, 7]
    assert all(
        item.collect_across_runs and item.runtime == "host_build_graph" for item in topology.executors if item.level
    )
    tree = topology.worker_topology()
    assert str(tree) == str(plan.topology)
    assert tree["l3_b"]["chip"].global_device_rank == 0
    assert tree["l3_a"].workers[0].global_device_rank == 1


def _site():
    node = WorkerSpec(
        3,
        name="node",
        worker_id=7,
        children=[
            WorkerSpec(kind="sub", name="cpu", worker_id=5),
            WorkerSpec(2, name="chip", device_id=0, worker_id=5),
        ],
    )
    pod = WorkerSpec(4, name="pod", worker_id=25, children=[node])
    cluster = WorkerSpec(5, name="cluster", worker_id=3, children=[pod])
    return WorkerSpec(6, name="site", children=[cluster])


def _hook_settings(directory, *, reject=False):
    source = b"""
import socket
from pathlib import Path

import pytest

def blocked_task(_orch, args, _config):
    with socket.create_connection(("127.0.0.1", args.scalar(0)), timeout=10) as peer:
        assert peer.recv(1) == b"x"
        peer.sendall(b"y")

class Prepare:
    def __init__(self, context):
        self.worker = context.inner_worker
        assert not self.worker._initialized
        with pytest.raises(RuntimeError, match="application root"):
            self.worker.register(blocked_task, kind="orch")
        assert self.worker._config["heap_ring_size"] == 1 << 20
        assert self.worker._config["runtime"] == "tensormap_and_ringbuffer"
        assert self.worker._config["collect_across_runs"]
        assert self.worker._config["session_timeout_s"] == 10
        assert self.worker._py_control_timeout_s == 7.25
        node = self.worker.topology
        assert node.worker_id == context.rank
        assert node.level in (3, 4, 5)
        assert len(context.artifact_roots) == 1
        self.path = Path(context.parameters["directory"]) / node.name
        with self.path.open("x") as f:
            f.write(str(node))
        if context.parameters["reject"] and node.level == 3:
            self.task_completed = False

    def close(self):
        assert not self.worker._has_live_resources()
        self.path.with_suffix(".closed").touch(exist_ok=False)
"""
    path = directory / "hooks.tar.gz"
    with tarfile.open(path, "w:gz", format=tarfile.USTAR_FORMAT) as archive:
        info = tarfile.TarInfo("entry.py")
        info.size = len(source)
        archive.addfile(info, io.BytesIO(source))
    artifact = StartupArtifactSpec(path, hashlib.sha256(path.read_bytes()).hexdigest(), "tree_hooks")
    hook = NodeStartupHook("tree_hooks.entry:Prepare", {"directory": str(directory), "reject": reject})
    return dict(
        platform="a2a3sim",
        runtime="tensormap_and_ringbuffer",
        comm_profile="sim",
        collect_across_runs=True,
        heap_ring_size=1 << 20,
        startup_timeout_s=30,
        session_timeout_s=10,
        py_control_timeout_s=7.25,
        startup_hook=hook,
        startup_artifacts=[artifact],
    )


def _check_root(worker):
    assert str(worker.topology) == str(_site().resolve())
    assert worker.level == 6
    assert worker._config["heap_ring_size"] == 1 << 20
    assert worker._config["platform"] == "a2a3sim"
    assert worker._config["collect_across_runs"]
    assert worker._config["session_timeout_s"] == 10
    worker.init()


@pytest.mark.direct_mpi
@requires_sim_binaries
def test_recursive_mpi_launch(tmp_path, monkeypatch, require_mpi):
    require_mpi(native=True, default_mpich=True)
    monkeypatch.setenv("SIMPLER_STARTUP_ARTIFACT_CACHE", str(tmp_path / "cache"))
    spec = _site()
    with Worker(spec, **_hook_settings(tmp_path)) as worker:
        _check_root(worker)

    node = spec.resolve()
    for name in ("cluster", "pod", "node"):
        node = node[name]
        assert (tmp_path / name).read_text() == str(node)
        assert (tmp_path / f"{name}.closed").is_file()


def _cpu_tree():
    node = WorkerSpec(3, name="node", children=[WorkerSpec(kind="sub")])
    return WorkerSpec(4, children=[node])


@pytest.mark.direct_mpi
def test_failed_scheduler_bootstrap_releases_hook_before_return(tmp_path, monkeypatch, require_mpi):
    require_mpi(native=True, default_mpich=True)
    monkeypatch.setenv("SIMPLER_STARTUP_ARTIFACT_CACHE", str(tmp_path / "cache"))
    with Worker(_cpu_tree(), **_hook_settings(tmp_path, reject=True)) as worker:
        with pytest.raises(RuntimeError, match="task_completed must be callable"):
            worker.init()
        assert worker._owned_mpi_launch.supervisor_exited
        with pytest.raises(RuntimeError, match="startup failed"):
            worker.init()
    assert (tmp_path / "node.closed").is_file()


def _run_executor_with_fault(role):
    if sys.argv[1:3] != ["-m", "simpler.mpi_direct_runtime"]:
        # Pass through the supervisor's interpreter and mpi4py checks.
        os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
    args = sys.argv[3:]
    # Hydra numbers the two executors before the application joins as rank zero.
    if role == "L3" and mpi_direct_runtime._launcher_rank() == 0:
        start = threading.Thread.start

        def fail_watch(thread):
            if thread.name == "simpler-mpi-failure":
                raise RuntimeError("injected L3 watch failure")
            start(thread)

        with patch.object(threading.Thread, "start", fail_watch):
            return mpi_direct_runtime.main(args)
    if role == "L2":
        initialize = worker_module._initialize_chip_runtime

        def fail_device(*args, **kwargs):
            assert sys.modules["mpi4py.MPI"].Is_initialized()
            initialize(*args, **kwargs)
            raise RuntimeError("injected L2 device failure")

        with patch.object(worker_module, "_initialize_chip_runtime", fail_device):
            return mpi_direct_runtime.main(args)
    return mpi_direct_runtime.main(args)


def _run_failed_startup(directory, role):
    directory = Path(directory)
    launcher = directory / "rank-python"
    launcher.write_text(
        f"#!{sys.executable}\n"
        f"import sys\nsys.path.insert(0, {str(Path.cwd())!r})\n"
        f"from {__name__} import _run_executor_with_fault\n"
        f"sys.exit(_run_executor_with_fault({role!r}))\n"
    )
    launcher.chmod(0o700)
    stage = WorkerSpec(3, name="node", worker_id=7, children=[WorkerSpec(2, worker_id=1, device_id=0)])
    spec = WorkerSpec(4, children=[stage])
    with Worker(spec, mpi_python_executable=str(launcher), **_hook_settings(directory)) as root:
        with pytest.raises(RuntimeError, match="MPI job is closing"):
            root.init()
        assert root._owned_mpi_launch.supervisor_exited


@pytest.mark.direct_mpi
@requires_sim_binaries
@pytest.mark.parametrize(("role", "fault"), [("L3", "watch"), ("L2", "device")])
def test_post_join_startup_rollback(tmp_path, require_mpi, role, fault):
    require_mpi(native=True, default_mpich=True)
    # A failed MPI world can leave the application singleton unusable.
    script = f"from {__name__} import _run_failed_startup; _run_failed_startup({str(tmp_path)!r}, {role!r})"
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "SIMPLER_STARTUP_ARTIFACT_CACHE": str(tmp_path / "cache")},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert (tmp_path / "node.closed").is_file(), output
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"mpi_direct_')]
    (failure,) = [row for row in rows if "mpi_direct_failure" in row]
    assert failure["mpi_direct_failure"] == f"{role} startup: RuntimeError: injected {role} {fault} failure"
    assert failure["pending_cleanup_ranks"] == []
    reports = [row["mpi_direct_cleanup"] for row in rows if "mpi_direct_cleanup" in row]
    # The root cannot confirm an orderly shutdown of the failed MPI world.
    # Both executors can still release their local resources.
    assert sorted((r["rank"], r["role"], r["worker_id"], r["sequence"], r["cleanup"]) for r in reports) == [
        (0, "L4", None, 2, "failed"),
        (1, "L3", 7, 2, "succeeded"),
        (2, "L2", 1, 2, "succeeded"),
    ]
    assert all(r["command"] == "not_observed" for r in reports)


@pytest.mark.direct_mpi
def test_close_drains_mpi_task_before_scheduler_hook(tmp_path, monkeypatch, require_mpi):
    require_mpi(native=True, default_mpich=True)
    monkeypatch.setenv("SIMPLER_STARTUP_ARTIFACT_CACHE", str(tmp_path / "cache"))
    with socket.socket() as listener, Worker(_cpu_tree(), **_hook_settings(tmp_path)) as worker:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        handle = worker.register("tree_hooks.entry:blocked_task", kind="orch", level=3)
        worker.init()

        def dispatch(orch, _args, config):
            args = TaskArgs()
            args.add_scalar(listener.getsockname()[1])
            orch.submit_next_level(handle, args, config, worker=0)

        def release_on_close(peer):
            with worker._hierarchical_start_cv:
                assert worker._hierarchical_start_cv.wait_for(lambda: not worker._initialized, timeout=10)
            assert not (tmp_path / "node.closed").exists()
            peer.settimeout(10)
            peer.sendall(b"x")
            assert peer.recv(1) == b"y"

        run = worker.submit(worker.register(dispatch, kind="orch"))
        with listener.accept()[0] as peer, ThreadPoolExecutor(max_workers=1) as pool:
            released = pool.submit(release_on_close, peer)
            worker.close()
            released.result()
        run.wait()
        assert (tmp_path / "node.closed").is_file()
        assert worker._owned_mpi_launch.supervisor_exited
