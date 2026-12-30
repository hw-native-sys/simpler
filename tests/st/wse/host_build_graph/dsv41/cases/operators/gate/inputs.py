# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Inputs for the gate operator."""

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import ffn_inputs
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import activations
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import mx_quantize as quantize_round_up

CASES = ("fixed_batch",)


def make_inputs(case):
    local, _, _, weights, bias = ffn_inputs(41080, True)
    routes = [[(1, 0), (0, 3)], [(1, 1), (1, 2)], [(0, 2)], [(0, (3 * i + 3) % 8) for i in range(8)]]
    external = activations(41112)
    return dict(
        local=local,
        external=external,
        external_mx=quantize_round_up(external),
        weights=weights,
        bias=bias,
        options=dict(layer=0, slot_rows=routes, gate_cube=True, compact_expert_weights=True, step_budget=1000000000),
    )
