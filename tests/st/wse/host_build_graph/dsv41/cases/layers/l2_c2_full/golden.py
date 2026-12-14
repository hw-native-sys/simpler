# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import (
    generated,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference as reference,
)

from ...common.layer_outputs import check, measure


def make_inputs(case):
    options = {
        "cache_capture": str(generated("window-2")),
        "fa_sample": str(generated("c2")),
        "connected_index": True,
        "index_seed": 41083,
        "index_ratio": 2,
        "index_start": 1,
        "step_budget": 48000000000,
        "source_layer": 2,
        "layer": 2,
        "full_backbone_image": True,
        "stable_task_roster": True,
        "compressed_pool_offset": 2147483648,
        "attn_coeff_cube": True,
        "ffn_coeff_cube": True,
        "gate_cube": True,
        "index_bf16_cube": True,
        "c2_compressor_cube": True,
        "index_key_cube": True,
    }
    return sample(options)


__all__ = ["make_inputs", "reference", "check", "measure"]
