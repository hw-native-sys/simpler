# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fetch peer Device-domain data with SDMA through two local L3 workers."""

import re
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from _task_interface import _host_log_directory  # pyright: ignore[reportMissingImports]
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import AddressSpace, CommBufferSpec, CommDomainRef, DataType, TaskArgs, TensorArgType
from simpler.worker import RemoteCallable, Worker

from examples.a2a3.tensormap_and_ringbuffer.sdma_async_completion_demo import test_sdma_async_completion_demo as scene
from simpler_setup import SceneTestLevel, scene_level
from tests.st.worker.comm_domain.fabric import A2_FABRIC_SKIP, require_a3_fabric

_RUNTIME = "tensormap_and_ringbuffer"
_BUFFERS = ("input", "out", "result")
_FABRIC_UNSUPPORTED = "L4 Device domains require Fabric V2 handle export (ACL_ERROR_RT_FEATURE_NOT_SUPPORT)"
_FABRIC_EXPORT_UNSUPPORTED = re.compile(r"\[global domain rank \d+\] export Fabric handle -> 207000(?:\s|$)")


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.sdma
@pytest.mark.device_count(2)
@pytest.mark.usefixtures("drain_host_log")
@pytest.mark.coverage_skip(platforms=["a2a3"], reason=_FABRIC_UNSUPPORTED)
def test_sdma_between_local_l3_workers(st_platform, st_device_ids):
    chip = scene.TestSdmaAsyncCompletionDemo()._compile_l3_callables(st_platform)["sdma_async_completion"]  # noqa: SLF001
    with ExitStack() as cleanup:
        children = []
        for rank, device in enumerate(st_device_ids):
            child = Worker(
                level=3,
                platform=st_platform,
                runtime=_RUNTIME,
                device_ids=[int(device)],
                num_sub_workers=0,
                comm_profile="a3-fabric-v1",
                global_device_ranks=(rank,),
            )
            cleanup.callback(child.close)
            children.append((child, child.register(chip)))

        worker = Worker(level=4, num_sub_workers=0, platform=st_platform, runtime=_RUNTIME)
        cleanup.callback(worker.close)
        nodes, forwards = [], []
        for rank, (child, handle) in enumerate(children):
            nodes.append(worker.add_worker(child))
            forwards.append(worker.register(_forward_peer_fetch(handle, rank)))
        worker.register(chip)
        worker.init()
        _run_peer_fetch(worker, nodes, forwards, cleanup)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.sdma
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.usefixtures("drain_host_log")
@pytest.mark.coverage_skip(platforms=["a2a3"], reason=A2_FABRIC_SKIP)
def test_sdma_between_mpi_l3_workers(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    require_a3_fabric(st_device_ids[0])
    chip = scene.TestSdmaAsyncCompletionDemo()._compile_l3_callables(st_platform)["sdma_async_completion"]  # noqa: SLF001
    deployment = {
        "children": [
            {
                "platform": st_platform,
                "runtime": _RUNTIME,
                "device_ids": [int(device)],
                "global_device_ranks": [rank],
            }
            for rank, device in enumerate(st_device_ids)
        ]
    }
    with ExitStack() as cleanup:
        worker = Worker(level=4, deployment=deployment)
        cleanup.callback(worker.close)
        handle = worker.register(chip)
        nodes = list(range(scene.NRANKS))
        forward = worker.register(RemoteCallable(f"{__name__}:_forward_mpi_peer_fetch"), workers=nodes)
        worker.init()
        _run_peer_fetch(worker, nodes, [forward] * scene.NRANKS, cleanup, digest=bytes(handle.digest))


def _forward_mpi_peer_fetch(orch, args, cfg):
    digest = b"".join(int(args.scalar(i)).to_bytes(8, "little") for i in range(4, 8))
    _submit_peer_fetch(orch, args, cfg, get_inner_handle(digest.hex()), int(args.scalar(3)))


def _forward_peer_fetch(chip, rank):
    def forward(orch, args, cfg):
        _submit_peer_fetch(orch, args, cfg, chip, rank)

    return forward


def _submit_peer_fetch(orch, args, cfg, chip, rank):
    ref = CommDomainRef(int(args.scalar(0)).to_bytes(8, "little"), int(args.scalar(1)), int(args.scalar(2)))
    domain = orch.get_domain(ref)
    assert domain.borrowed
    assert domain.member(rank).domain_rank == rank and len(domain.members) == scene.NRANKS
    chip_args = TaskArgs()
    for index in range(len(_BUFFERS)):
        direction = TensorArgType.INPUT if index == 0 else TensorArgType.OUTPUT_EXISTING
        chip_args.add_tensor(args.tensor(index), direction)
    chip_args.add_domain_context(domain, rank)
    chip_args.add_scalar(0)  # L4 uses GlobalContext alone for SDMA.
    orch.submit_next_level(chip, chip_args, cfg, worker=0)


def _run_peer_fetch(worker, nodes, forwards, cleanup, *, digest=None):
    nbytes = scene.N * scene.DTYPE_NBYTES
    inputs = [torch.arange(scene.N, dtype=torch.float32) + rank * 100000 for rank in range(scene.NRANKS)]
    sentinel = torch.full((scene.N,), -77.0, dtype=torch.float32).numpy().tobytes()
    domains = []

    def allocate(orch, _args, _cfg):
        domains.append(
            orch.allocate_domain(
                name="sdma-local-l3",
                members=[(node, 0) for node in nodes],
                memory_source=AddressSpace.DEVICE,
                window_size=len(_BUFFERS) * nbytes,
                buffers=[CommBufferSpec(name, "float32", scene.N, nbytes) for name in _BUFFERS],
                retain_after_run=True,
            )
        )

    def exchange(orch, _args, cfg):
        for rank in range(scene.NRANKS):
            orch.copy_to_domain(domain, rank, inputs[rank].numpy().tobytes(), buffer="input")
            for name in _BUFFERS[1:]:
                orch.copy_to_domain(domain, rank, sentinel, buffer=name)
        for rank, node in enumerate(nodes):
            args = TaskArgs()
            for name in _BUFFERS:
                direction = TensorArgType.INPUT if name == "input" else TensorArgType.OUTPUT_EXISTING
                args.add_tensor(domain.member(rank).buffers[name].tensor((scene.N,), DataType.FLOAT32), direction)
            for value in (
                int.from_bytes(domain.ref.owner_instance_id, "little"),
                domain.ref.domain_id,
                domain.ref.generation,
            ):
                args.add_scalar(value)
            if digest is not None:
                args.add_scalar(rank)
                for offset in range(0, len(digest), 8):
                    args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))
            orch.submit_next_level(forwards[rank], args, cfg, worker=node)

    def verify(orch, _args, _cfg):
        for rank in range(scene.NRANKS):
            for name, golden in (("out", inputs[1 - rank]), ("result", inputs[1 - rank] + 1.0)):
                data = orch.copy_from_domain(domain, rank, nbytes, buffer=name)
                actual = torch.frombuffer(bytearray(data), dtype=torch.float32)
                torch.testing.assert_close(actual, golden, rtol=0, atol=0, msg=f"rank={rank} buffer={name}")

    _allocate_device_domain(worker, allocate, cleanup)
    domain = domains[0]
    try:
        assert domain.memory_source == AddressSpace.DEVICE
        with domain.request():
            worker.run(worker.register(exchange, kind="orch"))
            worker.run(worker.register(verify, kind="orch"))
    finally:
        domain.release()
    assert domain.freed and worker.live_domains == {}


def _allocate_device_domain(worker, allocate, cleanup):
    directory = _host_log_directory()
    assert directory
    log_dir = Path(directory)
    offsets = {path: path.stat().st_size for path in log_dir.glob("host.*.log")}
    try:
        worker.run(worker.register(allocate, kind="orch"))
    except RuntimeError as error:
        if "comm_global_domain_prepare failed with code -1" not in str(error):
            raise
        # Worker shutdown drains the child Host-log writers before diagnostics are read.
        cleanup.close()
        # Only diagnostics emitted by this allocation establish unsupported Fabric export.
        diagnostics = "".join(
            path.read_bytes()[offsets.get(path, 0) :].decode(errors="replace") for path in log_dir.glob("host.*.log")
        )
        if _FABRIC_EXPORT_UNSUPPORTED.search(diagnostics):
            pytest.skip(_FABRIC_UNSUPPORTED)
        raise
