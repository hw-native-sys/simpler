# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Network1 ST for the complete L4-to-L3 direct MPI path."""

import importlib.util
import json
import os
import shutil
import struct
import sys
from unittest.mock import patch

import pytest
from simpler.global_comm_domain import GlobalDomainPhase, decode_domain_command
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology, expand_l4_mpi_topology
from simpler.remote_l3_protocol import ControlName
from simpler.task_interface import CallConfig, CommBufferSpec, TaskArgs
from simpler.worker import RemoteCallable

from examples.workers.l4.global_tload_mixed_l3.main import (
    COUNT,
    _add_digest_scalars,
    _build_tload_callable,
    _expected_values,
    _input_values,
    remote_rank_orch,
)
from simpler_setup import SceneTestLevel, scene_level

from .main import _check_cleanup_reports, run


def _cross_l3_domain_controller(context):
    from _task_interface import _MpiDirectProgress  # noqa: PLC0415 -- imported only in the MPI executor

    assert isinstance(context._progress._native, _MpiDirectProgress)
    worker = context.create_worker()
    chip = worker.register(_build_tload_callable("a2a3sim", "tensormap_and_ringbuffer"))
    target = worker.register(
        RemoteCallable(f"{remote_rank_orch.__module__}:{remote_rank_orch.__name__}"), workers=[0, 1]
    )
    worker.init()
    control = worker._global_domain_control
    nbytes = COUNT * 4
    payload_format = f"<{COUNT}f"
    rollback = []

    def allocate(orch):
        return orch.allocate_global_domain(
            name="cross-l3-tload",
            members=((0, 0), (1, 0)),
            window_size=1024 * 1024,
            buffers=tuple(CommBufferSpec(name, "float32", COUNT, nbytes) for name in ("input", "result")),
            retain_after_run=True,
        )

    def fail_after_import(node, name, payload, **kwargs):
        reply = control(node, name, payload, **kwargs)
        if name in (ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN):
            rollback.append((node, name))
        if (
            node == 1
            and name == ControlName.ALLOC_DOMAIN
            and decode_domain_command(payload).phase is GlobalDomainPhase.IMPORT
        ):
            raise RuntimeError("injected failure after both L3 subtrees import")
        return reply

    def build(orch, _args, cfg):
        with (
            patch.object(worker, "_global_domain_control", side_effect=fail_after_import),
            pytest.raises(RuntimeError, match="injected failure"),
        ):
            allocate(orch)
        assert rollback == [
            (0, ControlName.UNMAP_DOMAIN),
            (1, ControlName.UNMAP_DOMAIN),
            (0, ControlName.RELEASE_DOMAIN),
            (1, ControlName.RELEASE_DOMAIN),
        ]
        domain = allocate(orch)
        for node in range(2):
            orch.copy_to_global_domain(domain, node, struct.pack(payload_format, *_input_values(node)), buffer="input")
            args = TaskArgs()
            args.add_scalar(domain.domain_id)
            args.add_scalar(0)
            _add_digest_scalars(args, bytes(chip.digest))
            orch.submit_next_level(target, args, cfg, worker=node)

    worker.run(build, config=CallConfig())

    def verify(orch, _args, _cfg):
        domain = orch.get_domain("cross-l3-tload")
        for node in range(2):
            actual = orch.copy_from_global_domain(domain, node, nbytes, buffer="result")
            assert struct.unpack(payload_format, actual) == _expected_values(2)
        domain.release()

    worker.run(verify)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_direct_mpi_cross_l3_global_domain(st_device_ids, tmp_path):
    import _task_interface  # noqa: PLC0415

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if (
        launcher is None
        or importlib.util.find_spec("mpi4py") is None
        or not hasattr(_task_interface, "_MpiDirectProgress")
    ):
        pytest.skip("Direct MPI requires an MPI-enabled build, launcher and mpi4py")
    topology = {
        "controller_host": "127.0.0.1",
        "startup_timeout_s": 50,
        "session_timeout_s": 20,
        "executor_ranks": [
            {
                "rank": worker + 1,
                "worker_id": worker,
                "host": "127.0.0.1",
                "platform": "a2a3sim",
                "comm_profile": "sim",
                "device_ids": [device],
            }
            for worker, device in enumerate(st_device_ids)
        ],
    }
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology), encoding="utf-8")
    reports = {}
    assert (
        run_supervisor(
            str(topology_path),
            "examples.workers.l4.vector_add_mpi_direct_l3.test_vector_add_mpi_direct_l3:_cross_l3_domain_controller",
            mpirun_path=launcher,
            python_executable=sys.executable,
            cleanup_reports=reports,
        )
        == 0
    )
    _check_cleanup_reports(MpiDirectTopology.from_dict(expand_l4_mpi_topology(topology)[0]), reports)


def _device_spec(device_ids) -> str:
    return ",".join(str(device_id) for device_id in device_ids)


def _require_mpi_direct_network1_env() -> tuple[str, str, str]:
    mpi_launcher = shutil.which("mpirun")
    if mpi_launcher is None:
        mpi_launcher = shutil.which("mpiexec")
    if mpi_launcher is None:
        pytest.skip("mpirun or mpiexec is not on PATH")
    assert mpi_launcher is not None
    if importlib.util.find_spec("mpi4py") is None:
        pytest.skip("mpi4py is not installed")
    local_ip = os.environ.get("NETWORK1_LOCAL_IP", "")
    if not local_ip:
        pytest.skip("NETWORK1_LOCAL_IP is required for the L4/rank-0 startup gate")
    mpi_python = os.environ.get("NETWORK1_MPI_PYTHON", "")
    if not mpi_python:
        pytest.skip("NETWORK1_MPI_PYTHON is required on both MPI hosts")
    return mpi_launcher, local_ip, mpi_python


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.network1_remote_device_count(2)
def test_vector_add_mpi_direct_l3(
    st_platform, st_device_ids, st_network1_peer, st_network1_remote_device_ids, st_network1_logs
):
    mpirun, local_ip, mpi_python = _require_mpi_direct_network1_env()
    remote_host, _daemon_port = st_network1_peer.endpoint.rsplit(":", 1)
    rc = run(
        local_host=local_ip,
        remote_host=remote_host,
        python_executable=mpi_python,
        local_devices=_device_spec(st_device_ids),
        remote_devices=_device_spec(st_network1_remote_device_ids),
        platform=st_platform,
        startup_timeout=st_network1_peer.session_timeout_s,
        session_timeout=st_network1_peer.session_timeout_s,
        mpirun_path=mpirun,
    )
    assert rc == 0
