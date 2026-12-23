# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 Host and Device SDMA under a co-located Direct MPI L3."""

import json
import subprocess
import sys

import pytest
import torch
from simpler import Worker
from simpler.task_interface import AddressSpace, CommBufferSpec, DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestLevel, scene_level
from tests.st.worker.comm_domain.fabric import A2_FABRIC_SKIP, require_a3_fabric
from tests.st.worker.comm_domain.test_a3_host_source_domain import _HOST_MAPPING_PROBE, _build_sdma_callable

_RUNTIME = "tensormap_and_ringbuffer"
_NO_HOST_SDMA = "Host SDMA unsupported on the allocated devices"
pytestmark = [
    pytest.mark.platforms(["a2a3"]),
    pytest.mark.runtime(_RUNTIME),
    pytest.mark.device_count(2),
    pytest.mark.direct_mpi,
]


@scene_level(SceneTestLevel.NODE)
@pytest.mark.sdma
@pytest.mark.coverage_skip(reason=_NO_HOST_SDMA, platforms=["a2a3"])
def test_mpi_host_sdma(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    devices = list(st_device_ids[:2])
    capabilities = subprocess.check_output(
        [sys.executable, "-c", _HOST_MAPPING_PROBE, *map(str, devices)], text=True, timeout=30
    )
    if 0 in json.loads(capabilities.splitlines()[-1]):
        pytest.skip(_NO_HOST_SDMA)
    count = 128 * 128
    nbytes = count * 4
    members = [1, 0]
    with Worker(level=3, platform=st_platform, runtime=_RUNTIME, device_ids=devices) as w:
        chip = w.register(_build_sdma_callable(st_platform))
        w.init()
        assert w._mpi_direct_worker_ids == [0, 1]
        outputs = [[w.device_memory(worker_id=i).malloc(nbytes) for _ in range(2)] for i in members]
        scratch = w.create_buffer(nbytes)
        domains = []

        def gather(orch, _, cfg):
            domain = orch.get_or_allocate_domain(
                name="host",
                members=members,
                window_size=nbytes,
                buffers=[CommBufferSpec("table", "float32", count, nbytes)],
                memory_source=AddressSpace.HOST,
                workspace_engines=("sdma",),
                retain_after_run=True,
            )
            domains.append(domain)
            tasks = []
            for rank in range(2):
                buf = domain.member(rank).buffers["table"]
                torch.frombuffer(buf.shm.buf, dtype=torch.float32).fill_(rank + len(domains))
                args = TaskArgs()
                args.add_tensor(buf.tensor((count,), DataType.FLOAT32))
                for out in outputs[rank]:
                    args.add_tensor(out.tensor((count,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                args.add_domain_context(domain, rank)
                args.add_scalar(1)  # The Host domain must publish the Worker workspace.
                tasks.append(args)
            orch.submit_next_level_group(chip, tasks, cfg, workers=members)

        gather_entry = w.register(gather, kind="orch")
        for step in (1, 2):
            w.run(gather_entry)
            assert domains[-1] is domains[0]
            for rank, pair in enumerate(outputs):
                for index, out in enumerate(pair):
                    w.copy_from(scratch, out)
                    assert torch.all(torch.frombuffer(scratch.shm.buf, dtype=torch.float32) == step + 1 - rank + index)
        domains[0].release()
        assert domains[0].freed
        for worker, pair in zip(members, outputs):
            for out in pair:
                w.device_memory(worker_id=worker).free(out)
        scratch.close()


@scene_level(SceneTestLevel.NODE)
@pytest.mark.sdma
@pytest.mark.coverage_skip(reason=A2_FABRIC_SKIP, platforms=["a2a3"])
def test_mpi_device_sdma_scene(st_platform, st_device_ids, require_mpi):
    from examples.a2a3.tensormap_and_ringbuffer.sdma_async_completion_demo import (  # noqa: PLC0415
        test_sdma_async_completion_demo as scene,
    )

    require_mpi(native=True, default_mpich=True)
    require_a3_fabric(st_device_ids[0])
    case = scene.TestSdmaAsyncCompletionDemo()
    with Worker(level=3, platform=st_platform, runtime=_RUNTIME, device_ids=list(st_device_ids)) as worker:
        handles = {
            name: chip if name.endswith("_sig") else worker.register(chip)
            for name, chip in case._compile_l3_callables(st_platform).items()
        }
        worker.init()
        assert worker._mpi_direct_worker_ids == [0, 1]
        case._run_and_validate_l3(worker, handles, {}, case.CASES[0])
