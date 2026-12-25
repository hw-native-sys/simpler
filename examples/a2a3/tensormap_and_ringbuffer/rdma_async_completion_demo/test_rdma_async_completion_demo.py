#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-rank A3 IN_DIE RDMA PUT and GET."""

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType

from simpler_setup import Scalar, SceneTestCase, SceneTestLevel, TaskArgsBuilder, TensorArg, scene_level, scene_test
from simpler_setup.hardware import verify_l2_transport
from simpler_setup.scene_test import _rehosted_buffer_for

COUNT = 64
SLOTS = ("put_src", "put_dst", "get_src", "get_dst")
DOMAIN = "rdma_put_get"
SIGNATURE = [D.IN, D.IN, D.IN, D.OUT, D.IN, D.IN, D.IN]


def rdma_host_orchestration(orch, callables, task_args, config):
    buffers = [CommBufferSpec(name=name, dtype="float32", count=COUNT, nbytes=COUNT * 4) for name in SLOTS]
    domain = orch.get_or_allocate_domain(
        name=DOMAIN,
        members=[0, 1],
        workspace_engines=("rdma",),
        window_size=sum(buffer.nbytes for buffer in buffers),
        buffers=buffers,
        retain_after_run=True,
    )
    # Both ranks' sources and zeroed destinations must be staged before either NIC can write.
    for rank in range(2):
        for slot in SLOTS:
            value = getattr(task_args, f"{slot}_{rank}")
            orch.copy_to(domain[rank].buffers[slot], _rehosted_buffer_for(task_args, value))

    for rank in range(2):
        args = TaskArgs()
        for slot in SLOTS:
            view = domain[rank].buffers[slot].tensor((COUNT,), DataType.FLOAT32)
            # The local put_dst and get_src views identify the matching slots in the peer MR.
            access = TensorArgType.OUTPUT_EXISTING if slot == "get_dst" else TensorArgType.INPUT
            args.add_tensor(view, access)
        # Validate the workspace here and let the target resolve its own context.
        domain.device_context(rank, workspace_engines=("rdma",))
        args.add_domain_context(domain, rank)
        args.add_scalar(1 - rank)
        args.add_scalar(task_args.reuse_session)
        orch.submit_next_level(callables.rdma, args, config, worker=rank)


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a3",))
class TestRdmaAsyncCompletionDemo(SceneTestCase):
    CALLABLE = {
        "orchestration": rdma_host_orchestration,
        "callables": [
            {
                "name": "rdma",
                "orchestration": {
                    "source": "kernels/orchestration/rdma_async_completion_orch.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": SIGNATURE,
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": "kernels/aiv/rdma_transfer.cpp",
                        "core_type": "aiv",
                        "signature": SIGNATURE,
                    }
                ],
            }
        ],
    }
    CASES = [
        {
            "name": "put_get_256b_reuse" if reuse else "put_get_256b",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {"device_count": 2, "num_sub_workers": 0},
            "params": {"reuse_session": reuse},
        }
        for reuse in (False, True)
    ]
    RTOL = ATOL = 0

    def generate_args(self, params):
        tensors = []
        for rank in range(2):
            source = torch.arange(1, COUNT + 1, dtype=torch.float32) + rank * COUNT
            tensors.extend(
                (
                    TensorArg(f"put_src_{rank}", source),
                    TensorArg(f"put_dst_{rank}", torch.zeros_like(source)),
                    TensorArg(f"get_src_{rank}", -source),
                    TensorArg(f"get_dst_{rank}", torch.zeros_like(source)),
                )
            )
        return TaskArgsBuilder(*tensors, Scalar("reuse_session", int(params["reuse_session"])))

    def compute_golden(self, args, params):
        for rank in range(2):
            for op in ("put", "get"):
                getattr(args, f"{op}_dst_{rank}").copy_(getattr(args, f"{op}_src_{1 - rank}"))

    def _run_and_validate_l3(self, worker, *args, **kwargs):
        self._rdma_worker = worker
        try:
            super()._run_and_validate_l3(worker, *args, **kwargs)
        finally:
            domain = worker.live_domains.get(DOMAIN)
            if domain is not None:
                domain.release()
            del self._rdma_worker

    def compare_outputs(self, actual, golden, output_names, params):
        # Worker.run() has fenced the deferred transfers on both ranks.
        worker = self._rdma_worker
        domain = worker.live_domains[DOMAIN]
        destinations = []
        for rank in range(2):
            for slot in ("put_dst", "get_dst"):
                name = f"{slot}_{rank}"
                worker.copy_from(_rehosted_buffer_for(actual, getattr(actual, name)), domain[rank].buffers[slot])
                destinations.append(name)
        super().compare_outputs(actual, golden, destinations, params)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.manual(["a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
def test_mpi_rdma(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    scene = TestRdmaAsyncCompletionDemo()
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids[:2]]),
        platform=st_platform,
        runtime="tensormap_and_ringbuffer",
    ) as worker:
        entries = scene._compile_l3_callables(st_platform)  # noqa: SLF001
        entries["rdma"] = worker.register(entries["rdma"])
        worker.init()
        verify_l2_transport(worker, None, 2)
        scene._run_and_validate_l3(worker, entries, {}, scene.CASES[0], rounds=2)  # noqa: SLF001
        assert not worker.live_domains


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
