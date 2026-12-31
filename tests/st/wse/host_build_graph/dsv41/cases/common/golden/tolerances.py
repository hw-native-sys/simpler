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

MOE_OUTPUT = Rule(
    "allclose",
    atol=1e-2,
    rtol=1e-2,
    max_error_ratio=1e-2,
    source="PyPTO-Lib 4ec10cb8 decode_moe.py:857-861, 1005-1007 output",
)

LAYER_OUTPUT = Rule(
    "allclose",
    atol=1e-2,
    rtol=1e-2,
    max_error_ratio=1e-2,
    source="PyPTO-Lib 4ec10cb8 decode_c1a_reindex.py:338 output",
)

HC_POST_SAME_INPUT = Rule(
    "allclose",
    atol=1e-6,
    rtol=1e-5,
    max_error_ratio=0.0,
    source="PyPTO-Lib hc.py:1007",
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
INDEX_WEIGHTS = Rule(
    "allclose",
    atol=0.003,
    rtol=1 / 128,
    max_error_ratio=0.0,
    source="PyPTO-Lib models/deepseek_v4_1_flash_w8a8/decode_indexer.py:2518; "
    "nearest rule for the indexer head weights, also used for WSE scan_weights",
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


QKV_BF16 = Rule("allclose", 1e-2, 1 / 128, 0.005, source="deepseek_v4_1_flash/qkv_proj_rope.py:compare_qkv_output")
RMS_BF16 = Rule("allclose", 1e-4, 1 / 128, 0.005, source="deepseek_v4_flash_lowlat/rmsnorm.py:x_normed")
HC_BF16 = Rule("reldiff", diff_thd=0.004, pct_thd=0.02, source="test_npu_hc_pre.py:y")
HC_COEFFICIENT = Rule("reldiff", diff_thd=1e-4, pct_thd=0.005, source="test_npu_hc_pre.py:pre/post/comb")


def _relative_diff(value, reference, delta, threshold):
    denominator = np.maximum(np.maximum(np.abs(value), np.abs(reference)), (2.0**-14) / threshold)
    return np.where(delta < threshold, delta, delta / (denominator + 1e-9))


def measure_tensor(actual, expected, tolerance=None):
    """Compare one logical tensor and return JSON-serializable evidence."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    if tolerance is None:
        mask = actual != expected
        errors = int(np.count_nonzero(mask))
        first = list(map(int, np.argwhere(mask)[0])) if errors else None
        return dict(passed=errors == 0, elements=size, bad=errors, allowed=0, first=first)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(passed=False, elements=size, reason="non-finite values", source=tolerance.source)
    value = actual.astype("f4", copy=False)
    reference = expected.astype("f4", copy=False)
    error = np.abs(value - reference)
    if tolerance.method == "reldiff":
        relative = _relative_diff(value, reference, error, tolerance.diff_thd)
        mask = relative > tolerance.diff_thd
        allowed = int(tolerance.pct_thd * size)
        metrics = dict(
            diff_thd=tolerance.diff_thd,
            pct_thd=tolerance.pct_thd,
            source=tolerance.source,
            method="cann_recipes_data_compare",
            max_relative_diff=float(relative.max(initial=0)),
        )
    else:
        metrics = dict(
            atol=tolerance.atol, rtol=tolerance.rtol, max_error_ratio=tolerance.max_error_ratio, source=tolerance.source
        )
        mask = error > tolerance.atol + tolerance.rtol * np.abs(reference)
        allowed = round(tolerance.max_error_ratio * size)
    bad = int(np.count_nonzero(mask))
    reference_norm = float(np.linalg.norm(reference.astype("f8").ravel()))
    error_norm = float(np.linalg.norm(error.astype("f8").ravel()))
    nrms = error_norm / reference_norm if reference_norm else (None if error_norm else 0.0)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        max_abs=float(error.max(initial=0)),
        nrms=nrms,
        first=first,
        **metrics,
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
        relative = _relative_diff(value, reference, delta, rule.diff_thd)
        errors = relative[relative > rule.diff_thd]
        bad = int(errors.size)
        allowed = int(rule.pct_thd * value.size)
        if bad and rule.max_diff_hd is not None and errors.max() >= rule.max_diff_hd:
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


def measure_owner(value, ref, *, atol, rtol, max_nrms):
    """Use the original reference dtype for pointwise limits and FP64 for the difference and norms."""
    delta = value.astype("f8") - ref
    norm = float(np.linalg.norm(ref.astype("f8")))
    distance = float(np.linalg.norm(delta))
    bad = int(np.count_nonzero(np.abs(delta) > atol + rtol * np.abs(ref)))
    return dict(
        passed=bool(np.isfinite(delta).all() and not bad and distance <= max_nrms * norm),
        bad=bad,
        nrms=distance / norm if norm else (float("inf") if distance else 0.0),
        max_abs=float(np.max(np.abs(delta), initial=0)),
    )


def measure_chain(actual, expected, tolerance=None, *, max_nrms, max_row_nrms=None, max_abs_limit=None):
    """Measure a cumulatively propagated tensor against an independent recurrence.

    ``max_nrms``, ``max_row_nrms`` and ``max_abs_limit`` bound the drift
    accumulated through the chain.  When the compared inputs match, a
    cann-recipes-infer / PyPTO-Lib pointwise ``tolerance`` can also be
    supplied and must pass alongside the chain limits.
    """
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            reason="shape/dtype mismatch",
            elements=0,
            actual=(list(actual.shape), str(actual.dtype)),
            expected=(list(expected.shape), str(expected.dtype)),
        )
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(
            passed=False,
            reason="non-finite values",
            elements=int(actual.size),
            shape=list(actual.shape),
            dtype=str(actual.dtype),
        )
    rows = expected.reshape(len(expected), -1).astype(np.float64)
    errors = actual.reshape(len(expected), -1).astype(np.float64) - rows
    row_norms = np.linalg.norm(rows, axis=1)
    row_errors = np.linalg.norm(errors, axis=1)
    reference_norm = float(np.linalg.norm(rows))
    error_norm = float(np.linalg.norm(errors))
    nrms = error_norm / reference_norm if reference_norm else (0.0 if not error_norm else None)
    row_nrms = row_errors / np.where(row_norms > 0, row_norms, 1.0)
    worst_row_nrms = float(row_nrms.max(initial=0.0))
    max_abs = float(np.max(np.abs(errors), initial=0.0))
    result = dict(
        passed=True,
        elements=int(actual.size),
        shape=list(actual.shape),
        dtype=str(actual.dtype),
        nrms=nrms,
        max_nrms=max_nrms,
        nrms_ok=bool(nrms is not None and nrms <= max_nrms),
        row_nrms=[float(value) for value in row_nrms],
        worst_row=int(row_nrms.argmax()) if row_nrms.size else None,
        worst_row_nrms=worst_row_nrms,
        max_row_nrms=max_row_nrms,
        row_ok=bool(max_row_nrms is None or worst_row_nrms <= max_row_nrms),
        max_abs=max_abs,
        max_abs_limit=max_abs_limit,
        max_abs_ok=bool(max_abs_limit is None or max_abs <= max_abs_limit),
    )
    result["passed"] = bool(result["nrms_ok"] and result["row_ok"] and result["max_abs_ok"])
    if tolerance is not None:
        operator = measure(actual, expected, tolerance)
        result["operator_rule"] = operator
        result["operator_ok"] = bool(operator.get("passed", False))
        result["passed"] = bool(result["passed"] and result["operator_ok"])
    return result


def layer_measure(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    if name in ("weights", "c2_state") or "_weight_" in name:
        atol, rtol, max_nrms = 1e-5, 1e-4, 0.008
    elif name == "engram_y" or name.endswith("_result"):
        atol, rtol, max_nrms = 0.002, 0.016, 0.008
    else:
        return dict(passed=bool(np.array_equal(actual, expected)), elements=int(expected.size), exact=True)
    owners = [
        dict(owner=owner, **measure_owner(value, ref, atol=atol, rtol=rtol, max_nrms=max_nrms))
        for owner, (value, ref) in enumerate(zip(actual, expected))
    ]
    return dict(
        passed=all(owner["passed"] for owner in owners),
        elements=int(expected.size),
        owners=owners,
        atol=atol,
        rtol=rtol,
        max_nrms=max_nrms,
    )


def check(actual, expected):
    if set(actual) != set(expected):
        raise ValueError(
            f"source output names differ: missing={set(expected) - set(actual)}, extra={set(actual) - set(expected)}"
        )
    return {name: layer_measure(name, actual[name], value) for name, value in expected.items()}
