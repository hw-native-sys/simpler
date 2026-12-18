# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check a PyPTO Graph across initial dispatch and input rebinding."""

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@scene_test(level=2, runtime="host_build_graph")
class TestPyPTOGraph(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.OUT],
        },
        "incores": [
            {"func_id": 0, "core_type": "aiv", "source": "kernels/aiv/add.cpp", "signature": [D.IN, D.IN, D.OUT]},
        ],
    }
    RTOL = ATOL = 0
    CASES = [
        {
            "name": name,
            "platforms": ["a6", "a5sim"],
            "manual": True,
            "params": {"offset": offset},
            "config": {"outer_calendar_hash": 0},
        }
        for name, offset in (("initial", 0), ("rebind", 4))
    ]

    def generate_args(self, params):
        grid = torch.arange(1024, dtype=torch.float32).reshape(16, 64)
        return TaskArgsBuilder(
            TensorArg("x", grid % 17 - 8 + params["offset"]),
            TensorArg("y", grid % 11 - 5),
            TensorArg("out", torch.full_like(grid, float("nan"))),
        )

    def compute_golden(self, args, params):
        args.out[:] = 2 * args.x + 3 * args.y
