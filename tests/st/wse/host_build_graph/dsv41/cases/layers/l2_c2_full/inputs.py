# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from ...common.golden.backbone import generated, sample, with_index_history
from ...common.test_support import context

CASE_LAYERS = {"l2_c2_full": 2, "with_engram": 14, "cross_page_top512": 2}
CASES = tuple(CASE_LAYERS)


# ── Request Preparation ───────────────


def input_options(case):
    if case not in CASE_LAYERS:
        raise ValueError(case)
    layer = CASE_LAYERS[case]
    options = {
        "cache_capture": str(generated("window-2")),
        "fa_sample": str(generated("c2")),
        "connected_index": True,
        "index_seed": 41083,
        "index_ratio": 2,
        "index_start": 1,
        "step_budget": 48000000000,
        "source_layer": layer,
        "layer": layer,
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
    if case == "cross_page_top512":
        # 511 history rows, then four writes spanning pages 3 and 4.
        options["index_start"] = 1023
    return options


def make_inputs(case):
    if case == "l2_c2_full_128k":
        return context.source_inputs(2, context.START_128K)
    options = input_options(case)
    inputs = with_index_history(sample(options))
    if case == "cross_page_top512":
        pages = len(inputs.index["history"][0])
        table = np.random.default_rng(options["index_start"]).permutation(pages).astype("<u4")
        pool = inputs.attention["pool"]
        inputs.attention.update(table=table, pool=np.resize(pool, (128 * pages, 320)))
        inputs.index.update(main_page_table=table.tolist(), external_pool_slots=128 * pages)
    return inputs


def example(case, run, compare):
    inputs = context.make_inputs(2, case)
    expected = context.reference(inputs)
    actual = run(inputs)
    for name, value in expected.items():
        if name in ("weights", "c2_state") or "_weight_" in name:
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        elif name == "engram_y" or name.endswith("_result"):
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], value)
