# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The MoE part of a C1 layer reference, taken from the Gate and FFN operator Goldens.

Users are the L20, L24 and L25 layer Goldens. Production routing quantizes
every row it dispatches with the round-up MX rule, including the rows that
other ranks request, and runs the experts as an MXFP4 grouped matmul. The
Gate and FFN operator Goldens model both.
"""

from tests.st.wse.host_build_graph.dsv41.cases.ffn import golden as ffn_golden
from tests.st.wse.host_build_graph.dsv41.cases.gate import golden as gate_golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.c1_inputs import expert_inputs


def reference_experts(inputs, dispatch):
    """Evaluate the four slots through the last device output with the FFN operator Golden.

    The projection functions are the defaults of the FFN operator Golden, so a
    layer and the FFN operator compare their device output with one reference.
    """
    expert = expert_inputs(inputs)
    outputs = {}
    for slot, result in enumerate(dispatch.slots):
        hq, hs, value = ffn_golden.expert_rows(expert, slot, result.codes, result.scales)
        outputs.update(
            {
                f"slot{slot}_rows": result.rows,
                f"slot{slot}_codes": result.codes,
                f"slot{slot}_scales": result.scales,
                f"slot{slot}_hidden_codes": hq,
                f"slot{slot}_hidden_scales": hs,
                f"slot{slot}_output": value,
            }
        )
    return outputs


def moe_outputs(inputs, front):
    """Dispatch and expert rows of a layer whose front ended at the gate.

    ``front`` is the result of layer_math.evaluate_recipes. Its dispatch
    input, choices and weights are the operands production hands to the
    routing operator.
    """
    # The rows other ranks request are inputs of the fixture. The input
    # factory quantizes them once with the round-up rule of production routing.
    dispatch = gate_golden.reference_dispatch(
        dict(local=front["dispatch_input"], external_mx=inputs.ep_mx, options=inputs.options),
        front["choices"],
        front["weights"],
    )
    experts = reference_experts(inputs, dispatch)
    return dict(
        experts,
        expert=[experts[f"slot{slot}_output"] for slot in range(4)],
        mapping=[list(map(tuple, result.rows)) for result in dispatch.slots],
    )
