#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dependent Graph roots preserve data and per-invocation scalar bindings under prestaging."""

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@scene_test(level=2, runtime="host_build_graph")
class TestGraphRootPrestage(SceneTestCase):
    RTOL = 0
    ATOL = 0
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph_root_prestage_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.OUT, D.OUT, D.OUT, D.IN],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "../vector_example/kernels/aiv/kernel_add.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "source": "../vector_example/kernels/aiv/kernel_add_scalar.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            },
        ],
    }
    CASES = [
        {"name": f"dependent_graph_hint_{enabled}", "platforms": ["a2a3", "a2a3sim"], "params": {"hint": enabled}}
        for enabled in (False, True)
    ]

    def generate_args(self, params):
        return TaskArgsBuilder(
            TensorArg("a", torch.full((128 * 128,), 2.0, dtype=torch.float32)),
            TensorArg("b", torch.full((128 * 128,), 3.0, dtype=torch.float32)),
            TensorArg("first", torch.zeros(128 * 128, dtype=torch.float32)),
            TensorArg("second", torch.zeros(128 * 128, dtype=torch.float32)),
            TensorArg("third", torch.zeros(128 * 128, dtype=torch.float32)),
            Scalar("hint", int(params["hint"])),
        )

    def compute_golden(self, args, params):
        args.first[:] = args.a + args.b + 1
        args.second[:] = args.first + args.b + 2
        args.third[:] = args.second + args.b + 3


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
