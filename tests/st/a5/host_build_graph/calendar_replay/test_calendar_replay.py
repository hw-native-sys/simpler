#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@pytest.mark.scheduler_mode("calendar")
@scene_test(level=2, runtime="host_build_graph")
class TestCalendarReplay(SceneTestCase):
    RTOL = 0
    ATOL = 0
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/replay.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT],
        },
        "incores": [
            {"func_id": 0, "source": "kernels/increment.cpp", "core_type": "aic", "signature": [D.INOUT]},
            {"func_id": 1, "source": "kernels/increment.cpp", "core_type": "aiv", "signature": [D.INOUT]},
        ],
    }
    CASES = [
        {"name": "four_steps", "platforms": ["a5sim", "a5"], "params": {"steps": 4}},
        {"name": "ordinary_steps", "platforms": ["a5sim", "a5"], "params": {"steps": 4, "graphs": 0}},
        {"name": "one_graph_steps", "platforms": ["a5sim", "a5"], "params": {"steps": 4, "graphs": 1}},
        {"name": "1024_steps", "platforms": ["a5"], "params": {"steps": 1024}},
        {"name": "514_rows", "platforms": ["a5"], "params": {"steps": 1, "pairs": 128}, "manual": True},
        {"name": "514_rows_replay", "platforms": ["a5"], "params": {"steps": 8, "pairs": 128}, "manual": True},
    ]

    def generate_args(self, params):
        return TaskArgsBuilder(
            TensorArg("state", torch.zeros(8, dtype=torch.int64)),
            Scalar("steps", ctypes.c_int64(params["steps"])),
            Scalar("pairs", ctypes.c_int64(params.get("pairs", 1))),
            Scalar("graphs", ctypes.c_int64(params.get("graphs", 2))),
        )

    def compute_golden(self, args, params):
        graphs = params.get("graphs", 2)
        increments = 2 * params.get("pairs", 1) * graphs + (0 if graphs == 1 else 2)
        args.state[0] += increments * params["steps"]

    def test_failed_replay_admission_leaves_the_worker_reusable(self, st_platform, st_worker):
        callable_obj = self.build_callable(st_platform)
        invalid = {"name": "zero_steps", "params": {"steps": 0}}
        with pytest.raises(RuntimeError, match="prepare_native_run failed with code -5"):
            self._run_and_validate_l2(st_worker, callable_obj, invalid)
        self._run_and_validate_l2(st_worker, callable_obj, self.CASES[0])


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
"""Correctness gates for homogeneous and mixed AIC/AIV dependency graphs."""
