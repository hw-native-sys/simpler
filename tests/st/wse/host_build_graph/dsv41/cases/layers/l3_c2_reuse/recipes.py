# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay L3 with the verified L2 compressed cache and selected positions."""

from tests.st.wse.host_build_graph.dsv41.cases.c2_reuse_fa.recipes import attention
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.layers import c1_recipes, c2_recipes

from ..context_selection import cpu_inputs
from . import golden


def prepare(case):
    inputs = golden.make_inputs(case)
    return inputs, golden.reference(cpu_inputs(inputs))


def execute(engine, inputs):
    def reuse(engine, inputs, _qr, _hidden, query, window):
        data = dict(inputs.attention, q=query, window=window, **inputs.incoming)
        return {}, attention(engine, data)

    return c1_recipes.execute(engine, inputs, index_stage=reuse)


def measure(inputs, actual, expected):
    results = {}
    for name, ref in expected.items():
        if name == "weights" or "_weight_" in name:
            results[name] = c2_recipes.measure_tensor(actual[name], ref, state=True)
        elif name.endswith("_result"):
            results[name] = c2_recipes.measure_tensor(actual[name], ref)
        else:
            results[name] = layer_math._measure_layer_tensor(actual[name], ref)
    return results


if __name__ == "__main__":
    raise SystemExit(c2_recipes.main("l3_c2_reuse", ("l3_c2_reuse",), prepare, execute, measure))
