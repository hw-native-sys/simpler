#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Vector example — host_build_graph runtime with host-side DAG building.

Computation: f = (a + b + 1) * (a + b + 2), where a=2.0, b=3.0, so f=42.0.
Tests host_build_graph runtime with intermediate tensors allocated from HeapRing.
"""

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@scene_test(level=2, runtime="host_build_graph")
class TestVectorExampleHostBuildGraphA5(SceneTestCase):
    """Vector example: f = (a + b + 1) * (a + b + 2) via host-side DAG."""

    SCHEDULER_MODE = 5  # Calendar
    RTOL = 1e-5
    ATOL = 1e-5

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/example_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.OUT],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "kernels/aiv/kernel_add.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "source": "kernels/aiv/kernel_add_scalar.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            },
            {
                "func_id": 2,
                "source": "kernels/aiv/kernel_mul.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
        ],
    }

    CASES = [
        {
            "name": "default",
            "platforms": ["a5sim", "a5"],
            "manual": ["a5sim", "a5"],
            "params": {},
        },
    ]

    def test_run(self, st_platform, st_worker, request):
        before = st_worker.scheduler_mode_publish_count
        super().test_run(st_platform, st_worker, request)
        assert st_worker.scheduler_mode_publish_count > before
        assert st_worker.scheduler_runtime_mode == self.SCHEDULER_MODE

    def generate_args(self, params):
        SIZE = 128 * 128
        a = torch.full((SIZE,), 2.0, dtype=torch.float32)
        b = torch.full((SIZE,), 3.0, dtype=torch.float32)
        f = torch.zeros(SIZE, dtype=torch.float32)

        return TaskArgsBuilder(
            TensorArg("a", a),
            TensorArg("b", b),
            TensorArg("f", f),
        )

    def compute_golden(self, args, params):
        a = args.a
        b = args.b
        args.f[:] = (a + b + 1) * (a + b + 2)


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
