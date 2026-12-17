#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise both directions of the full-chip boundary between Graph invocations."""

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test

INVOCATIONS = 32


@scene_test(level=2, runtime="host_build_graph")
class TestGraphBoundaryDirections(SceneTestCase):
    RTOL = 1e-3
    ATOL = 1e-3

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph_boundary_directions_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.IN, D.OUT, D.OUT, D.SCALAR],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "kernels/aic/kernel_matmul.cpp",
                "core_type": "aic",
                "signature": [D.IN, D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "source": "kernels/aiv/kernel_add.cpp",
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
        ],
    }

    CASES = [
        {"name": "cube_to_vector", "platforms": ["a5sim", "a5"], "params": {"cube_first": False}},
        {"name": "vector_to_cube", "platforms": ["a5sim", "a5"], "params": {"cube_first": True}},
    ]

    def generate_args(self, params):
        shape = (128 * 128,)
        return TaskArgsBuilder(
            TensorArg("input", torch.full(shape, 0.01)),
            TensorArg("weight", torch.full(shape, 1.0 / 128)),
            TensorArg("bias", torch.full(shape, 0.03)),
            TensorArg("output", torch.zeros(shape)),
            TensorArg("scratch", torch.zeros(shape)),
            Scalar("cube_first", int(params["cube_first"])),
        )

    def compute_golden(self, args, params):
        source, weight, bias = (tensor.reshape(128, 128) for tensor in (args.input, args.weight, args.bias))
        for index in range(INVOCATIONS):
            source = source @ weight + bias if params["cube_first"] else (source + bias) @ weight
            target = args.output if index % 2 else args.scratch
            target[:] = source.flatten()


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
