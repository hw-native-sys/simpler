# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check full-width SPMD dependencies through the values each consumer observes."""

import ctypes
from enum import IntEnum

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test

MAX_CLUSTERS = 36
ROLES = 3
DEFAULT_WAVES = 3
SLOT_WORDS = 32
UNWRITTEN = -1


class Scenario(IntEnum):
    MIX = 0
    AIC_FANIN = 1
    AIC_DEFER = 2
    AIV = 3
    WINDOW_HANDOFF = 4
    MIX_WITH_SIDE = 5


@pytest.mark.scheduler_mode("calendar")
@scene_test(level=2, runtime="host_build_graph")
class TestSpmdFullWaveBarrier(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/orchestration.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR],
        },
        "incores": [
            {
                "func_id": index,
                "source": f"kernels/{kind}/stamp.cpp",
                "core_type": kind,
                "signature": [D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR],
            }
            for index, kind in enumerate(("aic", "aiv"))
        ]
        + [
            {
                "func_id": 2,
                "source": "kernels/aiv/publish_deferred.cpp",
                "core_type": "aiv",
                "signature": [D.INOUT, D.SCALAR],
            }
        ],
    }

    CASES = [
        {"name": "mix_chain", "platforms": ["a5sim", "a5"], "params": {"scenario": Scenario.MIX}},
        {"name": "mix_window_8", "platforms": ["a5"], "params": {"scenario": Scenario.MIX, "waves": 8}},
        {"name": "mix_window_9", "platforms": ["a5"], "params": {"scenario": Scenario.MIX, "waves": 9}},
        {"name": "mix_window_12", "platforms": ["a5sim", "a5"], "params": {"scenario": Scenario.MIX, "waves": 12}},
        {"name": "mix_window_13", "platforms": ["a5sim", "a5"], "params": {"scenario": Scenario.MIX, "waves": 13}},
        {
            "name": "mix_window_12_gm",
            "platforms": ["a5sim", "a5"],
            "params": {"scenario": Scenario.MIX_WITH_SIDE, "waves": 12},
        },
        {
            "name": "window_handoff",
            "platforms": ["a5"],
            "params": {"scenario": Scenario.WINDOW_HANDOFF, "waves": 10},
        },
        {"name": "aiv_chain", "platforms": ["a5sim", "a5"], "params": {"scenario": Scenario.AIV}},
        {
            "name": "aic_chain_with_aiv_fanin",
            "platforms": ["a5sim", "a5"],
            "params": {"scenario": Scenario.AIC_FANIN},
        },
        {
            "name": "aic_chain_with_deferred_return",
            "platforms": ["a5sim", "a5"],
            "params": {"scenario": Scenario.AIC_DEFER},
        },
    ]

    def _run_and_validate_l2(self, worker, callable_obj, case, **kwargs):
        # The training run records row timings and cannot use call windows.
        # Exercise the cached calendar even in the default single-round sweep.
        if "waves" in case["params"] and kwargs.get("rounds", 1) == 1:
            super()._run_and_validate_l2(worker, callable_obj, case, skip_golden=kwargs.get("skip_golden", False))
        super()._run_and_validate_l2(worker, callable_obj, case, **kwargs)

    def generate_args(self, params):
        scenario = params["scenario"]
        waves = params.get("waves", DEFAULT_WAVES)
        words = (3 + waves * MAX_CLUSTERS * ROLES) * SLOT_WORDS
        output = torch.full((words,), UNWRITTEN, dtype=torch.int32)
        if scenario == Scenario.AIC_DEFER:
            output[SLOT_WORDS] = 0
        return TaskArgsBuilder(
            TensorArg("output", output),
            Scalar("capacity", ctypes.c_int32(MAX_CLUSTERS)),
            Scalar("scenario", ctypes.c_int32(scenario)),
            Scalar("waves", ctypes.c_int32(waves)),
        )

    def compute_golden(self, args, params):
        if params["scenario"] in (
            Scenario.AIC_FANIN,
            Scenario.AIC_DEFER,
            Scenario.WINDOW_HANDOFF,
            Scenario.MIX_WITH_SIDE,
        ):
            args.output[SLOT_WORDS] = 41
        if params["scenario"] == Scenario.AIC_DEFER:
            args.output[2 * SLOT_WORDS] = 1

    def compare_outputs(self, test_args, golden_args, output_names, params):
        clusters = int(test_args.output[0])
        assert 2 <= clusters <= MAX_CLUSTERS
        expected = golden_args.output
        expected[0] = clusters
        waves = params.get("waves", DEFAULT_WAVES)
        tiles = expected[3 * SLOT_WORDS :].reshape(waves, MAX_CLUSTERS, ROLES, SLOT_WORDS)
        stamps = torch.arange(clusters * ROLES, dtype=torch.int32).reshape(clusters, ROLES)
        roles = {Scenario.MIX: ROLES, Scenario.MIX_WITH_SIDE: ROLES, Scenario.AIV: 2}.get(params["scenario"], 1)
        for wave in range(waves):
            if params["scenario"] == Scenario.WINDOW_HANDOFF and wave == waves - 1:
                roles = ROLES
            tiles[wave, :clusters, :roles, 0] = 1000 * (wave + 1) + stamps[:, :roles]
        torch.testing.assert_close(test_args.output, expected, rtol=0, atol=0)


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
