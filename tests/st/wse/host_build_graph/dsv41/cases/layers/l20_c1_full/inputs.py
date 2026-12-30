# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import generated, sample, with_index_history

from ...common.test_support import context
from ...common.test_support.inputs import LI_GROUPS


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
    return with_index_history(sample(input_options(case)))


cases = ("l20_c1_full", "l20_c1_full_128k")
# These records are published to downstream layers.
HANDOFF_EXACT = (
    "selected_positions",
    "candidate_blocks",
    "compressed_pool",
    "compressed_pages",
    "combined_pages",
    "split_s",
)


def candidate_pool(headers):
    if headers.shape != (8, 1, 8196) or headers.dtype != np.uint8:
        raise ValueError("expected eight complete candidate headers")
    expected = np.empty((120, *headers.shape[1:]), dtype=headers.dtype)
    for group, row in zip(LI_GROUPS, headers, strict=True):
        expected[list(group)] = row
    return expected


final_checks = {"layer_precision": context.check_c1_precision}
