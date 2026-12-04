#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serial Graph invocations sharing packed output storage observe fresh scalar reads."""

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@pytest.mark.scheduler_mode("calendar")
@scene_test(level=2, runtime="host_build_graph")
class TestGraphSharedHeapCache(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph_shared_heap_cache_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.OUT, D.OUT],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "../vector_example/kernels/aiv/kernel_add_scalar.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "source": "kernels/aiv/kernel_scalar_read_pair.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
        ],
    }
    CASES = [{"name": "shared_output_scalar_read", "platforms": ["a5sim", "a5"], "params": {}}]

    def generate_args(self, params):
        return TaskArgsBuilder(
            TensorArg("input", torch.full((16384,), 2.0, dtype=torch.float32)),
            TensorArg("out0", torch.zeros(16384, dtype=torch.float32)),
            TensorArg("out1", torch.zeros(16384, dtype=torch.float32)),
        )

    def compute_golden(self, args, params):
        # Invocation 1: buf0 = 2.0 + 5.0 = 7.0 -> 7.0 + 100.0 * 7.0 = 707.0
        args.out0[:] = 707.0
        # Invocation 2: large_buf (reordered to offset 0) = 2.0 + 20.0 = 22.0,
        # small_buf = 2.0 + 1.0 = 3.0 -> 22.0 + 100.0 * 3.0 = 322.0
        args.out1[:] = 322.0


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
