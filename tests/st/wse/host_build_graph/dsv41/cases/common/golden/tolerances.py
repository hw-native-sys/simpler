# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared DSv4.1 precision rules for the Recipes replay and WSE checks.

The sources follow the acceptance hierarchy used by the DSv4.1 work:
cann-recipes-infer operator tests first, then the matching layer/operator
checks in PyPTO-Lib.  A stricter retained rule keeps its source note.
Where upstream has no test of a quantity, the rule is the nearest upstream
rule for the same quantity and its source says so.
"""

from typing import NamedTuple, Optional

import numpy as np


class Rule(NamedTuple):
    method: str
    atol: float = 0.0
    rtol: float = 0.0
    max_error_ratio: float = 0.0
    diff_thd: Optional[float] = None
    pct_thd: Optional[float] = None
    source: str = ""
    # cann data_compare: the worst offending point must stay below this
    # relative difference, in addition to the allowed fraction.
    max_diff_hd: Optional[float] = None


EXACT = Rule(
    "exact",
    source="PyPTO-Lib exact cache/index/position comparisons",
)

# cann-recipes-infer ops/ascendc/examples/test_npu_hc_pre.py:191-196.
HC_PRE_Y = Rule(
    "reldiff",
    diff_thd=4e-3,
    pct_thd=0.02,
    source="cann-recipes-infer test_npu_hc_pre.py:191-196 (BF16 y)",
)
HC_PRE_POST = Rule(
    "reldiff",
    diff_thd=1e-4,
    pct_thd=5e-3,
    source="cann-recipes-infer test_npu_hc_pre.py:193-196 (FP32 post/comb)",
)

# cann-recipes-infer ops/ascendc/examples/test_npu_moe_gating_top_k.py:207.
GATE_WEIGHT = Rule(
    "allclose",
    atol=1e-3,
    rtol=1e-2,
    max_error_ratio=0.0,
    source="cann-recipes-infer test_npu_moe_gating_top_k.py:207",
)

# PyPTO-Lib c795bd7c, models/deepseek_v4_1_flash/.
QKV = Rule(
    "allclose",
    atol=1e-2,
    rtol=1 / 128,
    max_error_ratio=5e-3,
    source="PyPTO-Lib qkv_proj_rope.py:1978",
)
INDEX_WEIGHTS = Rule(
    "allclose",
    atol=0.003,
    rtol=1 / 128,
    max_error_ratio=0.0,
    source="PyPTO-Lib models/deepseek_v4_1_flash_w8a8/decode_indexer.py:2518; "
    "nearest rule for the indexer head weights, also used for WSE scan_weights",
)
SPARSE_ATTENTION = Rule(
    "allclose",
    atol=0.003,
    rtol=0.03,
    max_error_ratio=0.0,
    source="PyPTO-Lib sparse_attention.py:3009",
)
WO = Rule(
    "allclose",
    atol=0.003,
    rtol=1 / 128,
    max_error_ratio=0.0,
    source="PyPTO-Lib o_proj.py:2149; retained atol is stricter (0.003)",
)
ATTN_RESIDUAL = Rule(
    "reldiff",
    diff_thd=1e-2,
    pct_thd=0.05,
    source="PyPTO-Lib decode_layer.py:1168 (x_mixed)",
)

# PyPTO-Lib decode_moe.py:970-972 maps the MoE output budget.
ROUTED_PY_PTO = Rule(
    "allclose",
    atol=1e-4,
    rtol=1 / 128,
    max_error_ratio=5e-3,
    source="PyPTO-Lib decode_moe.py:970-972 (x_mixed)",
)
FFN_OUTPUT_PY_PTO = Rule(
    "allclose",
    atol=1e-4,
    rtol=1 / 128,
    max_error_ratio=5e-3,
    source="PyPTO-Lib decode_moe.py:970-972 (x_mixed)",
)
# The L25 layer budget keeps the wider atol used by the L25 Recipes checks.
ROUTED_LAYER = Rule(
    "allclose",
    atol=1e-2,
    rtol=1 / 128,
    max_error_ratio=5e-3,
    source="L25 layer budget (QKV tolerance), retained for the L25 replay",
)
FFN_OUTPUT_LAYER = Rule(
    "allclose",
    atol=1e-2,
    rtol=1 / 128,
    max_error_ratio=5e-3,
    source="L25 layer budget (QKV tolerance), retained for the L25 replay",
)

# PyPTO-Lib decode_c1a_reindex.py:370; cann-recipes-infer has no layer test.
LAYER_OUTPUT = Rule(
    "allclose",
    atol=1e-2,
    rtol=1e-2,
    max_error_ratio=1e-2,
    source="PyPTO-Lib decode_c1a_reindex.py:370",
)

# PyPTO-Lib hc.py:1007.
HC_POST_SAME_INPUT = Rule(
    "allclose",
    atol=1e-6,
    rtol=1e-5,
    max_error_ratio=0.0,
    source="PyPTO-Lib hc.py:1007",
)

# Standalone FFN Recipes / requantize comparisons.
FFN_CODES = Rule(
    "codes",
    atol=1.0,
    max_error_ratio=1e-3,
    source="standalone FFN operator Recipes requantize comparison",
)
FFN_SCALES = Rule(
    "scales",
    atol=1.0,
    rtol=1e-4,
    max_error_ratio=0.0,
    source="standalone FFN operator Recipes requantize comparison",
)
FFN_RESULT = Rule(
    "result",
    diff_thd=2e-3,
    pct_thd=1e-2,
    source="standalone FFN operator Recipes result budget",
)

# PyPTO-Lib 4ec10cb8 models/deepseek_v4_1_flash/o_proj.py:3630-3651, 3691,
# compare_o_proj: the standalone WO-A + WO-B output.
O_PROJECTION = Rule(
    "allclose",
    atol=1e-2,
    rtol=1 / 128,
    max_error_ratio=5e-3,
    source="PyPTO-Lib o_proj.py:3691 compare_o_proj",
)

# cann-recipes-infer ops/ascendc/examples/test_npu_inplace_partial_rotary_mul.py:60.
# data_compare(diff_thd=0.0001, pct_thd=0.0005, max_diff_hd=0.0001).
PARTIAL_ROPE = Rule(
    "reldiff",
    diff_thd=1e-4,
    pct_thd=5e-4,
    max_diff_hd=1e-4,
    source="cann-recipes-infer test_npu_inplace_partial_rotary_mul.py:60",
)

# PyPTO-Lib models/deepseek_v4_1_flash/quant.py:536-556,
# decode_window_cache_compare: payload and scale of a standard dynamic MX
# quantization are accepted as equivalent when their dequantized values agree.
# Neither repository tests npu_dynamic_mx_quant itself, so this is the nearest
# rule for a quantity that operator produces (here the inverse-rotated
# attention output before the WO projection).
MXFP8_DEQUANT = Rule(
    "allclose",
    atol=2**-9,
    rtol=2**-3,
    max_error_ratio=1e-4,
    source="PyPTO-Lib quant.py:536-556 decode_window_cache_compare; nearest "
    "rule, upstream has no npu_dynamic_mx_quant test",
)

# PyPTO-Lib models/deepseek_v4_1_flash_w8a8/decode_indexer.py:2516-2517.
# Neither repository tests indexer_prologue_qw, so this is the nearest rule.
INDEX_QUERY = Rule(
    "exact",
    source="PyPTO-Lib models/deepseek_v4_1_flash_w8a8/decode_indexer.py:2516-2517; "
    "nearest rule, upstream has no indexer_prologue_qw test",
)

# The selection is checked against the Golden's scores: every candidate above
# the cutoff score must be chosen and none below it.  Positions tied at the
# cutoff may be exchanged, as in the WSE selection check
# (index_search.measure_topk).  PyPTO-Lib decode_c1a_reindex.py:331 allows 2%
# of the reindex positions to differ; this rule allows none beyond ties.
QSLI_SELECTION = Rule(
    "topk_scores",
    source="score validation as in index_search.measure_topk; stricter than PyPTO-Lib decode_c1a_reindex.py:331 (2%)",
)


def measure(actual, expected, rule):
    """Compare one observation with a rule from this table.

    Returns JSON-serializable evidence.  A dequantized MXFP8 comparison
    passes ``mx_decode(codes, scales)`` as the actual values.
    """
    actual, expected = np.asarray(actual), np.asarray(expected)
    result = dict(elements=int(expected.size), **rule._asdict())
    if actual.shape != expected.shape:
        return dict(
            result,
            passed=False,
            reason="shape mismatch",
            actual_shape=list(actual.shape),
            expected_shape=list(expected.shape),
        )
    if rule.method == "exact":
        different = int(np.count_nonzero(actual != expected))
        return dict(result, passed=different == 0, bad=different, allowed=0)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(result, passed=False, reason="non-finite values")
    value, reference = actual.astype("f4"), expected.astype("f4")
    delta = np.abs(value - reference)
    max_abs = float(delta.max(initial=0))
    if rule.method == "allclose":
        bad = int(np.count_nonzero(delta > rule.atol + rule.rtol * np.abs(reference)))
        allowed = round(rule.max_error_ratio * value.size)
        relative = delta / np.maximum(np.abs(reference), np.float32(2.0**-14))
    elif rule.method == "reldiff":
        # cann-recipes-infer data_compare: small differences count as they
        # are, larger ones relative to the larger magnitude.
        denominator = np.maximum(np.maximum(np.abs(value), np.abs(reference)), (2.0**-14) / rule.diff_thd)
        relative = np.where(delta < rule.diff_thd, delta, delta / (denominator + 1e-9))
        bad = int(np.count_nonzero(relative > rule.diff_thd))
        allowed = round(rule.pct_thd * value.size)
        if rule.max_diff_hd is not None and np.any(relative >= rule.max_diff_hd):
            return dict(
                result,
                passed=False,
                bad=bad,
                allowed=allowed,
                max_abs=max_abs,
                max_relative_diff=float(relative.max(initial=0)),
                reason="a point reaches the max_diff_hd limit",
            )
    else:
        raise ValueError(f"unknown rule method: {rule.method}")
    return dict(
        result,
        passed=bad <= allowed,
        bad=bad,
        allowed=allowed,
        max_abs=max_abs,
        max_relative_diff=float(relative.max(initial=0)),
    )
