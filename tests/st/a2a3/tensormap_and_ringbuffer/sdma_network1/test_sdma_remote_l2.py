# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fetch peer Device-domain data with SDMA across local and remote L2 workers."""

import importlib.util
import json
import os
import shutil

import pytest
import torch
from simpler.mpi_direct_supervisor import _detect_launcher_family
from simpler.task_interface import AddressSpace, CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from examples.a2a3.tensormap_and_ringbuffer.sdma_async_completion_demo import test_sdma_async_completion_demo as scene
from simpler_setup import SceneTestLevel, scene_level

_RUNTIME = "tensormap_and_ringbuffer"
_BUFFERS = ("input", "out", "result")


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.sdma
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
def test_sdma_local_and_remote_l2(
    st_platform, st_device_ids, st_network1_peer, st_network1_remote_device_ids, st_network1_logs, capfd, monkeypatch
):
    launcher = shutil.which("mpirun")
    if launcher is None or importlib.util.find_spec("mpi4py") is None or _detect_launcher_family(launcher) != "mpich":
        pytest.skip("standalone Direct MPI requires MPICH and mpi4py")
    local_host = os.environ.get("NETWORK1_LOCAL_IP")
    mpi_python = os.environ.get("NETWORK1_MPI_PYTHON")
    if not local_host or not mpi_python:
        pytest.skip("NETWORK1_LOCAL_IP and NETWORK1_MPI_PYTHON are required")
    remote_host = st_network1_peer.endpoint.rsplit(":", 1)[0]
    assert local_host != remote_host, "this test requires two distinct hosts"
    # MPICH SSH startup must forward the Direct MPI token without Level Zero discovery.
    monkeypatch.delenv("ZES_ENABLE_SYSMAN", raising=False)
    worker = Worker(
        level=3,
        controller_host=local_host,
        platform=st_platform,
        runtime=_RUNTIME,
        comm_profile="a3-fabric-v1",
        enable_sdma=True,
        device_ids=[*st_device_ids, *st_network1_remote_device_ids],
        device_ips=[None, remote_host],
        mpi_python_executable=mpi_python,
        startup_timeout_s=st_network1_peer.session_timeout_s,
        remote_session_timeout_s=st_network1_peer.session_timeout_s,
    )
    try:
        _run_peer_fetch(worker, st_platform)
    finally:
        worker.close()

    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in capfd.readouterr().out.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    assert sorted((report["rank"], report["role"]) for report in reports) == [(0, "L3"), (1, "L2"), (2, "L2")], reports
    assert all(report["cleanup"] == "succeeded" for report in reports), reports
    with capfd.disabled():
        print("SDMA peer fetch and dependent consumer golden matched on both hosts; Device domain freed")
        for report in reports:
            print(json.dumps({"mpi_direct_cleanup": report}))


def _run_peer_fetch(worker, platform):
    chip = scene.TestSdmaAsyncCompletionDemo()._compile_l3_callables(platform)["sdma_async_completion"]  # noqa: SLF001
    handle = worker.register(chip)
    nbytes = scene.N * scene.DTYPE_NBYTES
    inputs = [torch.arange(scene.N, dtype=torch.float32) + rank * 100000 for rank in range(scene.NRANKS)]
    sentinel = torch.full((scene.N,), -77.0, dtype=torch.float32).numpy().tobytes()
    domains = []

    def allocate(orch, _args, _cfg):
        domains.append(
            orch.allocate_domain(
                name="sdma-remote-l2",
                members=[0, 1],
                memory_source=AddressSpace.DEVICE,
                window_size=len(_BUFFERS) * nbytes,
                buffers=[CommBufferSpec(name, "float32", scene.N, nbytes) for name in _BUFFERS],
                retain_after_run=True,
            )
        )

    def exchange(orch, _args, cfg):
        tasks = []
        for rank in range(scene.NRANKS):
            orch.copy_to_domain(domain, rank, inputs[rank].numpy().tobytes(), buffer="input")
            for name in _BUFFERS[1:]:
                orch.copy_to_domain(domain, rank, sentinel, buffer=name)
            member = domain.member(rank)
            args = TaskArgs()
            for name in _BUFFERS:
                direction = TensorArgType.INPUT if name == "input" else TensorArgType.OUTPUT_EXISTING
                args.add_tensor(member.buffers[name].tensor((scene.N,), DataType.FLOAT32), direction)
            args.add_domain_context(domain, rank)
            tasks.append(args)
        orch.submit_next_level_group(handle, tasks, cfg, workers=[0, 1])

    def verify(orch, _args, _cfg):
        for rank in range(scene.NRANKS):
            expected = inputs[1 - rank]
            for name, golden in (("out", expected), ("result", expected + 1.0)):
                data = orch.copy_from_domain(domain, rank, nbytes, buffer=name)
                actual = torch.frombuffer(bytearray(data), dtype=torch.float32)
                torch.testing.assert_close(actual, golden, rtol=0, atol=0, msg=f"rank={rank} buffer={name}")

    config = CallConfig()
    config.aicpu_thread_num = 3
    config.enable_chip_swimlane = 0
    worker.init()
    worker.run(allocate)
    domain = domains[0]
    try:
        with domain.request():
            worker.run(exchange, config=config)
            worker.run(verify)
    finally:
        domain.release()
    assert domain.freed
