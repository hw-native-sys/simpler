# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 Host SDMA under a co-located Direct MPI L3."""

import json
import subprocess
import sys
from contextlib import contextmanager

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.startup_preparation import NodeStartupHook
from simpler.task_interface import AddressSpace, CommBufferSpec, DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestLevel, scene_level
from tests.st.worker.comm_domain.test_a3_host_source_domain import _HOST_MAPPING_PROBE, _build_sdma_callable

_RUNTIME = "tensormap_and_ringbuffer"
_COUNT = 128 * 128
_NBYTES = _COUNT * 4
_MEMBERS = [1, 0]
_NO_HOST_SDMA = "Host SDMA unsupported on the allocated devices"
pytestmark = [
    pytest.mark.platforms(["a2a3"]),
    pytest.mark.coverage_skip(reason=_NO_HOST_SDMA, platforms=["a2a3"]),
    pytest.mark.runtime(_RUNTIME),
    pytest.mark.device_count(2),
    pytest.mark.direct_mpi,
]


@scene_level(SceneTestLevel.NODE)
@pytest.mark.sdma
@pytest.mark.parametrize("nested", [False, True], ids=["l3", "l4-l3"])
def test_mpi_host_sdma(st_platform, st_device_ids, require_mpi, nested):
    require_mpi(native=True, default_mpich=True)
    devices = list(st_device_ids[:2])
    capabilities = subprocess.check_output(
        [sys.executable, "-c", _HOST_MAPPING_PROBE, *map(str, devices)], text=True, timeout=30
    )
    if 0 in json.loads(capabilities.splitlines()[-1]):
        pytest.skip(_NO_HOST_SDMA)
    node = WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices])
    with Worker(
        WorkerSpec(4, children=[node]) if nested else node,
        platform=st_platform,
        runtime=_RUNTIME,
        enable_sdma=True,
        transport="mpi",
        startup_hook=NodeStartupHook(f"{__name__}:_prepare_sdma") if nested else None,
    ) as worker:
        program = _build_sdma_callable(st_platform)
        if nested:
            (target,) = worker.topology.workers
            chip = worker.register(program, subtree=target)
            gather = worker.register(_nested_gather, workers=[target])
            worker.init()
            args = TaskArgs()
            args.add_handle(chip)
            for _ in range(2):
                worker.run(lambda orch, _, cfg: orch.submit_next_level(gather, args, cfg, worker=target))
        else:
            chip = worker.register(program)
            worker.init()
            case = _HostSdma(worker)
            for _ in range(2):
                with case.task_scope(None):
                    worker.run(lambda orch, _, cfg: case.gather(orch, chip, cfg))


class _HostSdma:
    def __init__(self, worker):
        self.worker = worker
        self.domains = []

    def gather(self, orch, chip, cfg):
        domain = orch.get_or_allocate_domain(
            name="host",
            members=_MEMBERS,
            window_size=_NBYTES,
            buffers=[CommBufferSpec("table", "float32", _COUNT, _NBYTES)],
            memory_source=AddressSpace.HOST,
            workspace_engines=("sdma",),
            retain_after_run=True,
        )
        self.domains.append(domain)
        tasks = []
        for rank, pair in enumerate(self.outputs):
            buf = domain.member(rank).buffers["table"]
            torch.frombuffer(buf.shm.buf, dtype=torch.float32).fill_(rank + len(self.domains))
            args = TaskArgs()
            args.add_tensor(buf.tensor((_COUNT,), DataType.FLOAT32))
            for out in pair:
                args.add_tensor(out.tensor((_COUNT,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_domain_context(domain, rank)
            tasks.append(args)
        orch.submit_next_level_group(chip, tasks, cfg, workers=_MEMBERS)

    @contextmanager
    def task_scope(self, _args):
        if not self.domains:
            self.outputs = [
                [self.worker.device_memory(worker_id=i).malloc(_NBYTES) for _ in range(2)] for i in _MEMBERS
            ]
            self.scratch = self.worker.create_buffer(_NBYTES)
        step = len(self.domains) + 1
        yield
        assert len(self.domains) == step and self.domains[-1] is self.domains[0]
        for rank, pair in enumerate(self.outputs):
            for index, out in enumerate(pair):
                self.worker.copy_from(self.scratch, out)
                expected = step + 1 - rank + index
                assert torch.all(torch.frombuffer(self.scratch.shm.buf, dtype=torch.float32) == expected)
        if step == 2:
            self.domains[0].release()
            assert self.domains[0].freed
            for owner, pair in zip(_MEMBERS, self.outputs, strict=True):
                for out in pair:
                    self.worker.device_memory(worker_id=owner).free(out)
            self.scratch.close()

    def close(self):
        global _nested_case  # noqa: PLW0603 -- drop the scheduler's state on teardown
        _nested_case = None


# Each MPI scheduler process handles one task at a time.
_nested_case = None


def _prepare_sdma(context):
    global _nested_case  # noqa: PLW0603 -- process-local state shared with the dispatcher
    _nested_case = _HostSdma(context.inner_worker)
    return _nested_case


def _nested_gather(orch, args, cfg):
    assert _nested_case is not None
    _nested_case.gather(orch, args.handle(0), cfg)
