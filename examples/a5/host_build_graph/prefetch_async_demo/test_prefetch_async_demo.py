#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise HBG workspace injection and prefetch/copy on a5sim with inert SDMA scratch."""

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@pytest.mark.sdma
@scene_test(level=2, runtime="host_build_graph")
class TestA5HbgPrefetchAsyncDemo(SceneTestCase):
    RTOL = 0
    ATOL = 0
    CALLABLE = {
        "orchestration": {
            "source": (
                "../../tensormap_and_ringbuffer/prefetch_async_demo/kernels/orchestration/prefetch_async_orch.cpp"
            ),
            "function_name": "prefetch_async_orchestration",
            # Copy the -1 sentinel to the device on every run so a skipped block fails comparison.
            "signature": [D.IN, D.INOUT],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "../../tensormap_and_ringbuffer/prefetch_async_demo/kernels/aiv/kernel_prefetch_copy.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            },
        ],
    }
    CASES = [
        {"name": "prefetch_copy", "platforms": ["a5sim"], "params": {"blocks": 1}},
        {"name": "prefetch_four_blocks", "platforms": ["a5sim"], "params": {"blocks": 4}},
    ]

    def generate_args(self, params):
        size = params["blocks"] * 128
        return TaskArgsBuilder(
            TensorArg("src", torch.arange(size, dtype=torch.float32) / 8.0),
            TensorArg("out", torch.full((size,), -1.0, dtype=torch.float32)),
        )

    def compute_golden(self, args, params):
        args.out[:] = args.src


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
