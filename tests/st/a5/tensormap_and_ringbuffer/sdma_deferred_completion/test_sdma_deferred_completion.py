#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Peer SDMA fetches whose successors consume deferred outputs.

Each producer task posts `repeats` transfers on one SDMA queue and returns
without waiting. A downstream consumer task only runs after every post-done
record has been observed. The same task repeatedly posts on the same queue, so
the runtime can fold the per-post conditions into one slot.
"""

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CommBufferSpec, DataType, TaskArgs, TensorArgType

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.scene_test import _rehosted_buffer_for, _rehosted_ref_for

NRANKS = 2
DTYPE_NBYTES = 4


def sdma_deferred_completion_orch_fn(orch, callables, task_args, config):
    elem_count = int(task_args.elems)
    input_nbytes = elem_count * DTYPE_NBYTES
    ranks = NRANKS
    with orch.allocate_domain(
        workspace_engines=("sdma",),
        name="sdma_deferred_completion",
        workers=list(range(ranks)),
        window_size=max(input_nbytes, 4 * 1024 * 1024),
        buffers=[
            CommBufferSpec(name="input_window", dtype="float32", count=elem_count, nbytes=input_nbytes),
        ],
    ) as handle:
        for rank in range(ranks):
            source = getattr(task_args, f"in_{rank}")
            orch.copy_to(handle[rank].buffers["input_window"], _rehosted_buffer_for(task_args, source))
        for rank in range(ranks):
            domain = handle[rank]
            args = TaskArgs()
            args.add_tensor(domain.buffers["input_window"].tensor((elem_count,), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(_rehosted_ref_for(task_args, getattr(task_args, f"out_{rank}")), TensorArgType.INOUT)
            args.add_tensor(
                _rehosted_ref_for(task_args, getattr(task_args, f"result_{rank}")), TensorArgType.OUTPUT_EXISTING
            )
            args.add_scalar(handle.device_context(rank, workspace_engines=("sdma",)))
            args.add_scalar(elem_count)
            args.add_scalar(int(task_args.repeats))
            args.add_scalar(int(task_args.chunk))
            args.add_scalar(int(task_args.blocks))
            args.add_scalar(int(task_args.lanes))
            orch.submit_next_level(callables.sdma_deferred_completion, args, config, worker=rank)


class _SdmaDeferredCompletion(SceneTestCase):
    RTOL = 0
    ATOL = 1e-3
    CALLABLE = {
        "orchestration": sdma_deferred_completion_orch_fn,
        "callables": [
            {
                "name": "sdma_deferred_completion",
                "orchestration": {
                    "source": "kernels/orchestration/sdma_deferred_completion_orch.cpp",
                    "function_name": "sdma_deferred_completion_orchestration",
                    "config_name": "sdma_deferred_completion_orchestration_config",
                    "signature": [D.IN, D.INOUT, D.OUT] + [D.SCALAR] * 6,
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": "kernels/aiv/kernel_sdma_tget_async.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT, D.SCALAR] + [D.SCALAR] * 6,
                    },
                    {
                        "func_id": 1,
                        "source": "kernels/aiv/kernel_consumer.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT, D.SCALAR],
                    },
                ],
            }
        ],
    }

    def generate_args(self, params):
        count = params["elems"]
        specs = []
        for rank in range(NRANKS):
            values = torch.arange(count, dtype=torch.int64).remainder_(251).to(torch.float32) / 10 + rank * 100
            specs += [
                TensorArg(f"in_{rank}", values),
                TensorArg(f"out_{rank}", torch.full((count,), -17.0)),
                TensorArg(f"result_{rank}", torch.full((count,), -99.0)),
            ]
        specs.extend(
            [
                Scalar("repeats", params["repeats"]),
                Scalar("elems", count),
                Scalar("chunk", params["chunk"]),
                Scalar("blocks", params["blocks"]),
                Scalar("lanes", params["lanes"]),
            ]
        )
        return TaskArgsBuilder(*specs)

    def compute_golden(self, args, params):
        for rank in range(NRANKS):
            expected = getattr(args, f"in_{(rank + 1) % NRANKS}")
            getattr(args, f"out_{rank}").copy_(expected)
            getattr(args, f"result_{rank}").copy_(expected + 1.0)


def _case(name, repeats, elems, chunk, blocks=1, lanes=1, manual=True):
    return [
        {
            "name": name,
            "platforms": ["a5"],
            "manual": manual,
            "config": {"device_count": NRANKS, "num_sub_workers": 0},
            "params": {"repeats": repeats, "elems": elems, "chunk": chunk, "blocks": blocks, "lanes": lanes},
        }
    ]


@pytest.mark.sdma(worker_workspace=False)
@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestSdmaSingleFetch(_SdmaDeferredCompletion):
    CASES = _case("single_fetch", repeats=1, elems=16384, chunk=16384)


@pytest.mark.sdma(worker_workspace=False)
@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestSdmaRepeatedFetch(_SdmaDeferredCompletion):
    CASES = _case("repeated_fetch", repeats=16, elems=65536, chunk=4096)


@pytest.mark.sdma(worker_workspace=False)
@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestSdmaRepeatedFetchLarge(_SdmaDeferredCompletion):
    CASES = _case("repeated_fetch_large", repeats=16, elems=1048576, chunk=65536)


@pytest.mark.sdma(worker_workspace=False)
@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestSdmaMultiBlock(_SdmaDeferredCompletion):
    CASES = _case("multi_block", repeats=1, elems=16384, chunk=4096, blocks=4)


@pytest.mark.sdma(worker_workspace=False)
@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestSdmaQueueWrap(_SdmaDeferredCompletion):
    CASES = _case("queue_wrap", repeats=32, elems=524288, chunk=8192, lanes=2)


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
