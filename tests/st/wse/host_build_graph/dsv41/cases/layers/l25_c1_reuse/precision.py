# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare L25 observations from Recipes replay. WSE kernel simulation uses its own checks."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import (
    GATE_WEIGHT,
    HC_COEFFICIENT,
    LAYER_OUTPUT,
    MOE_OUTPUT,
    QKV_BF16,
)
from tests.st.wse.host_build_graph.dsv41.cases.ffn import golden as ffn_golden
from tests.st.wse.host_build_graph.dsv41.cases.gate import golden as gate_golden

# CANN Recipes 2239704f, ops/ascendc/examples/:
# test_npu_hc_pre.py:39-79,234-243 (separate pre/post/comb outputs).
# test_npu_moe_gating_top_k.py:155-213 (384 experts, top-k 6).
# test_npu_kv_compress_epilog_v2.py:376-387 (512-wide MXFP8, BF16 scales).
COEFFICIENTS = {"attn_coefficients", "ffn_coefficients"}
MHC_OUTPUTS = COEFFICIENTS | {"ffn_pre"}
EXACT = {"window", "selected"}
MHC_DIFF = HC_COEFFICIENT.diff_thd
MHC_BAD_FRACTION = HC_COEFFICIENT.pct_thd
GATE_WEIGHT_TOLERANCE = (GATE_WEIGHT.atol, GATE_WEIGHT.rtol)

# Rules come from the shared table: recipes operator tests first, then the
# matching PyPTO-Lib layer/operator checks.
QKV_TOLERANCE = (QKV_BF16.atol, QKV_BF16.rtol, QKV_BF16.max_error_ratio)
PY_PTO_TOLERANCES = {
    "attn_norm": QKV_TOLERANCE,
    "qa": QKV_TOLERANCE,
    "qr": QKV_TOLERANCE,
    "attention": QKV_TOLERANCE,
    "attn_residual": (1e-2, 1e-2, 0.01),
    "ffn_norm": QKV_TOLERANCE,
    "dispatch_input": QKV_TOLERANCE,
}

# The MoE outputs follow the rule of the MoE output of PyPTO-Lib and the layer
# output the rule of the layer output there, as the L24 replay does. Expert
# observations use their standalone comparator instead.
PY_PTO_TOLERANCES.update(
    routed_output=(MOE_OUTPUT.atol, MOE_OUTPUT.rtol, MOE_OUTPUT.max_error_ratio),
    ffn_output=(MOE_OUTPUT.atol, MOE_OUTPUT.rtol, MOE_OUTPUT.max_error_ratio),
    layer_output=(LAYER_OUTPUT.atol, LAYER_OUTPUT.rtol, LAYER_OUTPUT.max_error_ratio),
)


def _compare_mhc(value, reference, delta):
    denom = np.maximum(np.maximum(np.abs(value), np.abs(reference)), (2.0**-14) / MHC_DIFF) + 1e-9
    relative_diff = np.where(delta < MHC_DIFF, delta, delta / denom)
    bad = int(np.count_nonzero(relative_diff > MHC_DIFF))
    return dict(
        passed=bad / value.size <= MHC_BAD_FRACTION,
        out_of_tolerance=bad,
        elements=value.size,
        max_relative_diff=float(relative_diff.max()),
    )


def compare_tensor(name, value, reference):
    if value is None:
        return {"pass": False, "reason": "missing observation"}
    if value.shape != reference.shape or value.dtype != reference.dtype:
        return {"pass": False, "reason": "shape/dtype mismatch", "actual": [list(value.shape), value.dtype.str]}

    if name.startswith("slot"):
        if name.endswith(("_hidden_codes", "_hidden_scales", "_output")):
            kind = {"codes": "codes", "scales": "scales", "output": "result"}[name.rsplit("_", 1)[-1]]
            result = ffn_golden.measure(value, reference, kind)
        else:
            result = gate_golden.measure(value, reference)
        return {"pass": result["passed"], **result}

    if name in EXACT:
        bad = int(np.count_nonzero(value != reference))
        return {"pass": bad == 0, "different_elements": bad}
    if not (np.isfinite(value).all() and np.isfinite(reference).all()):
        return {"pass": False, "reason": "non-finite values"}

    value, reference = value.astype(np.float32, copy=False), reference.astype(np.float32, copy=False)
    delta = np.abs(value - reference)
    max_abs = float(delta.max())

    if name in MHC_OUTPUTS:
        parts = {"pre": slice(0, 4)}
        if name in COEFFICIENTS:
            parts.update(post=slice(4, 8), comb=slice(8, 24))
        results = {
            key: _compare_mhc(value[..., cols], reference[..., cols], delta[..., cols]) for key, cols in parts.items()
        }
        return {
            "pass": all(result["passed"] for result in results.values()),
            "method": "cann_recipes_data_compare",
            "diff_thd": MHC_DIFF,
            "pct_thd": MHC_BAD_FRACTION,
            "max_abs": max_abs,
            "parts": results,
        }

    if name == "weights":
        atol, rtol = GATE_WEIGHT_TOLERANCE
        max_error_ratio = 0.0
        method = "cann_recipes_allclose"
    else:
        atol, rtol, max_error_ratio = PY_PTO_TOLERANCES[name]
        method = "pypto_ratio_allclose"

    bad = int(np.count_nonzero(delta > atol + rtol * np.abs(reference)))
    allowed = round(max_error_ratio * value.size)
    return {
        "pass": bad <= allowed,
        "method": method,
        "atol": atol,
        "rtol": rtol,
        "max_error_ratio": max_error_ratio,
        "max_abs": max_abs,
        "out_of_tolerance": bad,
        "allowed_out_of_tolerance": allowed,
        "elements": value.size,
    }


def compare_observations(actual, expected, *, names):
    actual, expected = dict(actual), dict(expected)
    if "selected" in actual and "selected" in expected and actual["selected"].shape == expected["selected"].shape:
        for side in (actual, expected):
            order = side["selected"].argsort(axis=1, kind="stable")
            for name in ("selected", "weights"):
                if name in side and side[name].shape == expected[name].shape:
                    side[name] = np.take_along_axis(side[name], order, axis=1)
    return {name: compare_tensor(name, actual.get(name), expected[name]) for name in names}


def compare_combine(actual, expected):
    """Require numeric equality at each boundary when the operands are identical.

    Positive and negative zero compare equal; the bits are not compared.
    """
    results = {}
    for name, reference in expected.items():
        value = actual[name]
        if value.shape != reference.shape or value.dtype != reference.dtype:
            results[name] = {"pass": False, "reason": "shape/dtype mismatch"}
        elif not (np.isfinite(value).all() and np.isfinite(reference).all()):
            results[name] = {"pass": False, "reason": "non-finite values"}
        else:
            different = int(np.count_nonzero(value != reference))
            results[name] = {
                "pass": different == 0,
                "different_elements": different,
                "elements": value.size,
                "max_abs": float(np.abs(value - reference).max()),
            }
    return results
