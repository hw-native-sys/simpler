# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original three-layer application comparison and native build/deploy entry."""

from dataclasses import replace

from ....multilayers.l20_l24_l25.program import build, deploy
from ...layers.l20_c1_full import application as l20
from . import context_1k, golden

INTERFACE_VERSION = 2
cases = ("l20_l24_l25",)
final_checks = {"layer_precision": context_1k.check_precision}
__all__ = ["build", "deploy", "example", "cases", "final_checks"]


def example(case, run, compare):
    inputs = context_1k.make_inputs(case)
    expected, remote_outputs = context_1k.evaluate_chain(inputs)
    actual = run(
        {layer: replace(sample, remote_expert_outputs=remote_outputs[layer]) for layer, sample in inputs.items()}
    )
    l20.compare_candidate_pool(actual["l20_cand_pool"], expected["l20_candidate_blocks"], compare)
    for name, value in expected.items():
        if golden.needs_precision_check(name):
            compare(actual[name], final_check="layer_precision")
        elif name.endswith("_result"):
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
        elif name.endswith("_weights") or "_weight_" in name:
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        else:
            compare(actual[name], value)
