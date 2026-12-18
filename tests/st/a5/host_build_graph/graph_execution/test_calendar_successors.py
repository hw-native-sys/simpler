#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Adjacent synchronized AIC rows call different kernels and write distinct cache-line layouts."""

import ctypes

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test

MAX_CLUSTERS = 36
FLOATS_PER_LINE = 16


@pytest.mark.scheduler_mode("calendar")
@scene_test(level=2, runtime="host_build_graph")
class TestCalendarSuccessors(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/calendar_successors.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT, D.SCALAR],
        },
        "incores": [
            {"func_id": i, "source": source, "core_type": "aic", "signature": [D.INOUT, D.SCALAR]}
            for i, source in enumerate(
                (
                    "../spmd_multiblock_aic/kernels/aic/kernel_stamp_block.cpp",
                    "kernels/aic/kernel_spmd_mix.cpp",
                )
            )
        ],
    }
    CASES = [
        {"name": "ordinary_sync_successor", "platforms": ["a5sim", "a5"], "params": {"rows": 3, "graph": False}},
        # Consecutive Graph rows reuse the same successor path even on longer lanes.
        {"name": "graph_long_calendar", "platforms": ["a5sim", "a5"], "params": {"rows": 18, "graph": True}},
    ]

    def generate_args(self, params):
        out = torch.full((params["rows"], 3 * MAX_CLUSTERS * FLOATS_PER_LINE), -1.0)
        return TaskArgsBuilder(TensorArg("out", out), Scalar("graph", ctypes.c_int32(params["graph"])))

    def compute_golden(self, args, params):
        # The even-row kernel reports the launch width alongside its block index.
        pass

    def compare_outputs(self, test_args, golden_args, output_names, params):
        blocks = int(test_args.out[0, 1].item())
        assert 1 < blocks <= MAX_CLUSTERS
        expected = golden_args.out.reshape(params["rows"], -1, FLOATS_PER_LINE)
        indexes = torch.arange(blocks, dtype=expected.dtype)
        expected[0::2, :blocks, 0] = indexes
        expected[0::2, :blocks, 1] = blocks
        expected[1::2, : 3 * blocks : 3, 0] = indexes
        torch.testing.assert_close(test_args.out, expected.reshape_as(test_args.out), rtol=0, atol=0)
