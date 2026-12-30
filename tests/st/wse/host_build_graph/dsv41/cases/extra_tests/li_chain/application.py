# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-frontend exact output checks."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import from_bf16, unbf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import quantize
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.li_chain.golden import reference
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.li_chain.inputs import make_inputs

cases = ("li_chain", "li_chain_bound")


def example(case, run, compare):
    inputs = make_inputs(case)
    actual = run(inputs)
    expected = reference(inputs)
    values = dict(
        chain_q_records=expected["q_records"],
        chain_weights=expected["head_weights"][None],
        k_pipeline_partial=expected["k_reduced"][None],
        k_pipeline_rope=from_bf16(expected["k_rope"])[None],
        k_pipeline_output=from_bf16(expected["k_output"])[None],
        k_pipeline_records=expected["k_records"][None],
    )
    if case == "li_chain_bound":
        p, s = quantize(unbf16(inputs["q_inputs"]["qr"][0]).reshape(1, 1280), "ocp_e4m3")
        values.update(
            bound_qr_payload=np.asarray(p, np.uint8).reshape(10, 1, 128),
            bound_qr_scale=np.asarray(s, np.uint8).reshape(10, 1, 4),
            bound_normalized_x=np.stack([from_bf16(part["x"]) for part in inputs["weight_inputs"]]),
            bound_latent_output=from_bf16(inputs["k_inputs"]["x"])[None],
        )
    if set(actual) != set(values):
        raise ValueError("LI chain observed tensor names differ")
    for name, value in values.items():
        compare(actual[name], value, exact=True)
