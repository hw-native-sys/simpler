# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check Graph rebinding and cross-phase execution after folding a dependency-only task."""

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.worker import Worker

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test

_MODES = {"ordinary": 0, "graph": 1, "folded": 2}


@scene_test(level=2, runtime="host_build_graph")
class TestGraphExecution(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.INOUT, D.SCALAR],
        },
        "incores": [
            {
                "func_id": 0,
                "core_type": "aiv",
                "source": "../vector_add/kernels/aiv/add.cpp",
                "signature": [D.IN, D.IN, D.OUT],
            },
        ],
    }
    RTOL = ATOL = 0
    CASES = [
        {
            "name": f"{name}_{offset}",
            "platforms": ["a6"],
            "manual": True,
            "params": {"mode": name, "offset": offset},
        }
        for name in _MODES
        for offset in ((0, 32, 64) if name == "folded" else (0, 32))
    ]

    @pytest.mark.parametrize("disable_pgo", [False, True], ids=["pgo-on", "pgo-off"])
    def test_run(self, st_platform, st_device_ids, request, disable_pgo):
        if not self._matching_cases(st_platform, request):
            pytest.skip("A6 manual Graph execution was not selected")
        worker = Worker(
            WorkerSpec(2, device_id=st_device_ids[0]),
            platform=st_platform,
            runtime="host_build_graph",
            disable_pgo=disable_pgo,
        )
        try:
            worker.init()
            super().test_run(st_platform, worker, request)
        finally:
            worker.close()

    def generate_args(self, params):
        grid = torch.arange(1024, dtype=torch.float32).reshape(16, 64)
        return TaskArgsBuilder(
            TensorArg("x", grid % 17 - 8 + params["offset"]),
            TensorArg("y", grid % 11 - 5 + 2 * params["offset"]),
            TensorArg("out", torch.full_like(grid, float("nan"))),
            Scalar("mode", _MODES[params["mode"]]),
        )

    def compute_golden(self, args, params):
        args.out[:] = args.x + 2 * args.y if params["mode"] == "folded" else 2 * args.x + 3 * args.y


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
