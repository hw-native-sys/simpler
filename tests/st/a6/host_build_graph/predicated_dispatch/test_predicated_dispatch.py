# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check both predicate decisions and a dependent read on the same Worker."""

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@scene_test(level=2, runtime="host_build_graph")
class TestPredicatedDispatch(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/predicate.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.INOUT, D.INOUT, D.INOUT, D.SCALAR],
        },
        "incores": [
            {
                "func_id": 0,
                "core_type": "aiv",
                "source": "kernels/aiv/write.cpp",
                "signature": [D.IN, D.INOUT, D.SCALAR],
            },
        ],
    }
    RTOL = ATOL = 0
    CASES = [
        {"name": name, "platforms": ["a6"], "manual": True, "params": {"gate": gate}}
        for name, gate in (("skip", 0), ("execute", 1), ("skip_again", 0))
    ]

    def generate_args(self, params):
        initial = torch.full((16,), -1, dtype=torch.int32)
        # An early predicate read would take the opposite path.
        gate = initial.clone()
        gate[0] = 1 - params["gate"]
        return TaskArgsBuilder(
            TensorArg("zero", torch.zeros_like(initial)),
            TensorArg("gate", gate),
            TensorArg("value", initial.clone()),
            TensorArg("out", initial.clone()),
            Scalar("flag", params["gate"]),
        )

    def compute_golden(self, args, params):
        args.gate[0] = params["gate"]
        args.value[0] = args.out[0] = 999 if params["gate"] else 42


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
