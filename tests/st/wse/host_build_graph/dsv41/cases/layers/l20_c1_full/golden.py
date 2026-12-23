# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_history import with_index_history
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    check_layer_precision,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference as reference,
)


def input_options(case):
    if case not in ("l20_c1_full", "l20_l24_l25"):
        raise ValueError("unknown L20 case: " + case)
    return {
        "cache_capture": str(generated("window-20")),
        "fa_sample": str(generated("c1")),
        "connected_index": True,
        "index_seed": 41083,
        "index_ratio": 1,
        "index_start": 8,
        "step_budget": 18000000000,
        "candidate_header": True,
        "layer": 20,
        "attn_coeff_cube": True,
        "ffn_coeff_cube": True,
        "gate_cube": True,
        "index_bf16_cube": True,
        "index_key_cube": True,
    }


def make_inputs(case):
    return with_index_history(sample(input_options(case), round_up_ep=True))


def check_precision(case, views, *, observations=None, provenance=None, exported=None):
    inputs = make_inputs(case)
    if provenance is not None and list(provenance) != list(inputs.incoming.get("provenance", ())):
        raise ValueError("native predecessor provenance differs from the actual layer inputs")
    return check_layer_precision(case, inputs, views, observations=observations, exported=exported)


__all__ = ["make_inputs", "reference", "check_precision"]
