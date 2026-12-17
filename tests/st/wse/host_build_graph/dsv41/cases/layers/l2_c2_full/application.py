# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole-source l2_c2_full layer acceptance contract; collection does not start a Worker."""

from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program

from . import golden

cases = tuple(golden.CASE_LAYERS)
__all__ = ["program", "golden", "cases"]


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    # Match the 80 WSE owner reductions, as in L24. A5 uses the dense Recipes path.
    expected = golden.reference(inputs, wse_mhc=True, wse_wo=True)
    actual = run(inputs)
    for name, value in expected.items():
        if name in ("weights", "c2_state") or "_weight_" in name:
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        elif name == "attention_out":
            compare(actual[name], value, atol=0.01, rtol=1 / 128, max_nrms=0.008)
        elif name == "engram_y" or name.endswith("_result"):
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], value)
