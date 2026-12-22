# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run one ordinary AIV task before and after restarting the single-device Worker."""

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@scene_test(level=2, runtime="host_build_graph")
class TestVectorAdd(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/add.cpp",
            "function_name": "aicpu_orchestration_entry",
            # Stage the NaN sentinel on the device so any unwritten element fails comparison.
            "signature": [D.IN, D.IN, D.INOUT],
        },
        "incores": [
            {"func_id": 0, "core_type": "aiv", "source": "kernels/aiv/add.cpp", "signature": [D.IN, D.IN, D.OUT]},
        ],
    }
    RTOL = ATOL = 0
    _x_offset = 0
    CASES = [
        {
            "name": "fp32_16x64",
            "platforms": ["a6"],
            "manual": True,
            "params": {},
            "config": {"outer_calendar_hash": 0},
        }
    ]

    def test_run(self, st_platform, st_device_ids, request):
        # The normal scene fixture pools Workers. Exercise two independent
        # lifetimes on the same device in the same process instead.
        if not self._matching_cases(st_platform, request):
            pytest.skip("A6 manual Vector Add was not selected")
        # Disjoint result ranges expose a stale output from the previous Worker.
        for x_offset in (0, 32):
            self._x_offset = x_offset
            worker = self._create_worker(st_platform, st_device_ids[0])
            try:
                super().test_run(st_platform, worker, request)
            finally:
                worker.close()

    def generate_args(self, params):
        grid = torch.arange(1024, dtype=torch.float32).reshape(16, 64)
        return TaskArgsBuilder(
            TensorArg("x", grid % 17 - 8 + self._x_offset),
            TensorArg("y", grid % 11 - 5),
            TensorArg("out", torch.full_like(grid, float("nan"))),
        )

    def compute_golden(self, args, params):
        args.out[:] = args.x + args.y
