# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Paired AIVs use independent queues for local prefetch and deferred peer GETs."""

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.scene_test import _rehosted_buffer_for, _rehosted_ref_for


def peer_fetch_orchestration(orch, callables, task_args, config):
    ranks = int(task_args.ranks)
    count = int(task_args.elements)
    nbytes = count * 4
    with orch.allocate_domain(
        workspace_engines=("sdma",),
        name="peer_fetch",
        workers=list(range(ranks)),
        window_size=max(nbytes, 4096),
        buffers=[CommBufferSpec(name="input", dtype="float32", count=count, nbytes=nbytes)],
    ) as domain:
        for rank in range(ranks):
            orch.copy_to(
                domain[rank].buffers["input"], _rehosted_buffer_for(task_args, getattr(task_args, f"in_{rank}"))
            )
        for rank in range(ranks):
            args = TaskArgs()
            args.add_tensor(domain[rank].buffers["input"].tensor((count,), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(_rehosted_ref_for(task_args, getattr(task_args, f"out_{rank}")), TensorArgType.INOUT)
            args.add_tensor(
                _rehosted_ref_for(task_args, getattr(task_args, f"result_{rank}")), TensorArgType.OUTPUT_EXISTING
            )
            args.add_tensor(_rehosted_ref_for(task_args, getattr(task_args, f"stamps_{rank}")), TensorArgType.INOUT)
            args.add_scalar(domain.device_context(rank, workspace_engines=("sdma",)))
            args.add_scalar(int(task_args.transfer_elements))
            orch.submit_next_level(callables.peer_fetch, args, config, worker=rank)


class _PeerFetchBase(SceneTestCase):
    RTOL = 0
    ATOL = 1e-3
    CALLABLE = {
        "orchestration": peer_fetch_orchestration,
        "callables": [
            {
                "name": "peer_fetch",
                "orchestration": {
                    "source": "kernels/orchestration/peer_fetch.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.INOUT, D.OUT, D.INOUT, D.SCALAR, D.SCALAR],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": "kernels/aiv/peer_fetch.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT, D.INOUT, D.SCALAR, D.SCALAR],
                    },
                    {
                        "func_id": 1,
                        "source": "../sdma_defer_wait/kernels/aiv/consumer.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT],
                    },
                ],
            }
        ],
    }

    def generate_args(self, params):
        count = params["elements"]
        specs = []
        for rank in range(params["ranks"]):
            values = (torch.arange(count, dtype=torch.float32) % 251 + rank * 1000) / 10
            specs += [
                TensorArg(f"in_{rank}", values),
                TensorArg(f"out_{rank}", torch.full((count,), -17.0)),
                TensorArg(f"result_{rank}", torch.full((count,), -99.0)),
                TensorArg(f"stamps_{rank}", torch.zeros(1024, dtype=torch.int64)),
            ]
        return TaskArgsBuilder(
            *specs,
            Scalar("ranks", params["ranks"]),
            Scalar("elements", count),
            Scalar("transfer_elements", 0 if params.get("zero") else count),
        )

    def compute_golden(self, args, params):
        for rank in range(params["ranks"]):
            target = getattr(args, f"out_{rank}")
            if not params.get("zero"):
                target.copy_(getattr(args, f"in_{(rank + 1) % params['ranks']}"))
            getattr(args, f"result_{rank}").copy_(target + 1)

    def compare_outputs(self, test_args, golden_args, output_names, params):
        super().compare_outputs(
            test_args, golden_args, [n for n in output_names if not n.startswith("stamps_")], params
        )
        for rank in range(params["ranks"]):
            stamps = getattr(test_args, f"stamps_{rank}")
            assert int(stamps[0]) == 16 and int(stamps[16]) == 16, stamps[:32].tolist()
            aivs = [int(stamps[1]), int(stamps[17])]
            assert aivs[0] % 2 == 0 and aivs[1] == aivs[0] + 1, f"expected both AIVs of one cluster: {aivs}"
            assert int(stamps[2]) == 16 and int(stamps[18]) == 16, f"lost registration count: {stamps[:32].tolist()}"
            prefetch_addr, prefetch_id = map(int, stamps[19:21])
            assert prefetch_addr > 0 and prefetch_id > 0
            records = stamps[32 : 32 + 16 * 32].reshape(16, 2, 16)
            addresses = records[0, :, 1].tolist()
            assert addresses[0] > 0 and addresses[0] != addresses[1] == prefetch_addr
            for lane in range(2):
                assert records[:, lane, 1].tolist() == [addresses[lane]] * 16
                ids = records[:, lane, 0].tolist()
                first = prefetch_id + 1 if lane else ids[0]
                assert first > 0 and ids == list(range(first, first + 16)), f"rank {rank}, AIV {aivs[lane]}: {ids}"
                print("SDMA_PAIRED_POST_IDS", rank, aivs[lane], addresses[lane], ids, flush=True)


def cases(ranks):
    return [
        {
            "name": name,
            "platforms": ["a5"],
            "manual": ranks > 2,
            "config": {"device_count": ranks, "num_sub_workers": 0},
            "params": {"ranks": ranks, "elements": elements, "zero": zero},
        }
        for name, elements, zero in [
            ("peer_fetch", 16384, False),
        ]
    ]


@pytest.mark.sdma
@scene_test(level=3, runtime="host_build_graph")
class TestSdmaSharedChannelTwoRanks(_PeerFetchBase):
    CASES = cases(2)


@pytest.mark.sdma
@scene_test(level=3, runtime="host_build_graph")
class TestSdmaSharedChannelFourRanks(_PeerFetchBase):
    CASES = cases(4)


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
