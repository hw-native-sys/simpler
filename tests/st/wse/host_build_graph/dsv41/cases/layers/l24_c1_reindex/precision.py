# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare the Recipes replay observations. WSE simulation uses its own checks."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances as rules
from tests.st.wse.host_build_graph.dsv41.cases.ffn.golden import measure
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse import precision as common

# Shared rules.  The L24 layer output follows PyPTO-Lib's c1a reindex layer
# `output`; cann-recipes-infer has no matching DecoderLayer numerical test.
EXACT = {"window", "selected", "index_q", "index_scale", "selected_positions"}
ALLCLOSE = {
    "index_weights": rules.INDEX_WEIGHTS,
    "sparse_attention": rules.SPARSE_ATTENTION,
    "attention": rules.WO,
    "routed_output": rules.MOE_OUTPUT,
    "ffn_output": rules.MOE_OUTPUT,
}


def first_difference(actual, expected, positions):
    if not positions.size:
        return None
    index = np.unravel_index(positions[0], actual.shape)
    return dict(index=list(map(int, index)), actual=actual[index].item(), expected=expected[index].item())


def comparison(actual, expected, bad, fraction, *, rule, **extra):
    failures = np.flatnonzero(bad)
    changed = np.flatnonzero(actual != expected)
    allowed = round(fraction * actual.size)
    return dict(
        pass_=bool(len(failures) <= allowed),
        elements=actual.size,
        different_elements=len(changed),
        out_of_tolerance=len(failures),
        allowed_out_of_tolerance=allowed,
        first_difference=first_difference(actual, expected, changed),
        first_out_of_tolerance=first_difference(actual, expected, failures),
        **rule._asdict(),
        **extra,
    )


def allclose_comparison(actual, expected, rule):
    delta = np.abs(actual - expected)
    bad = delta > rule.atol + rule.rtol * np.abs(expected)
    return comparison(actual, expected, bad, rule.max_error_ratio, rule=rule, max_abs=float(delta.max(initial=0)))


def reldiff_comparison(actual, expected, rule):
    delta = np.abs(actual - expected)
    denom = np.maximum(np.maximum(np.abs(actual), np.abs(expected)), 2**-14 / rule.diff_thd) + 1e-9
    error = np.where(delta < rule.diff_thd, delta, delta / denom)
    return comparison(
        actual, expected, error > rule.diff_thd, rule.pct_thd, rule=rule, max_abs=float(delta.max(initial=0))
    )


def compare_tensor(name, actual, expected):
    if actual is None or actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(pass_=False, reason="missing observation or shape/dtype mismatch")
    expert_value = name.startswith("slot") and name.endswith(("_output", "_hidden_codes", "_hidden_scales"))
    if name in EXACT or (name.startswith("slot") and not expert_value):
        return comparison(actual, expected, actual != expected, 0, rule=rules.EXACT)
    if expert_value:
        kind = dict(codes="codes", scales="scales", output="result")[name.rsplit("_", 1)[-1]]
        if kind == "result":
            rows = [measure(a, b, kind) for a, b in zip(actual, expected)]
            return dict(
                pass_=all(row["passed"] for row in rows),
                rows=rows,
                elements=actual.size,
                different_elements=int(np.count_nonzero(actual != expected)),
                out_of_tolerance=sum(row.get("bad", 0) for row in rows),
                method="ffn_result_per_row",
                source=rules.FFN_RESULT.source,
            )
        result = measure(actual, expected, kind)
        return dict(
            pass_=result["passed"],
            different_elements=int(np.count_nonzero(actual != expected)),
            out_of_tolerance=result["bad"],
            **result,
        )
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(pass_=False, reason="non-finite values")

    if name in ("attn_norm", "ffn_norm", "dispatch_input"):
        return reldiff_comparison(actual, expected, rules.HC_BF16)
    if name == "attn_residual":
        return reldiff_comparison(actual, expected, rules.ATTN_RESIDUAL)
    if name == "layer_output":
        return allclose_comparison(actual, expected, rules.LAYER_OUTPUT)
    if name in ALLCLOSE:
        return allclose_comparison(actual, expected, ALLCLOSE[name])

    result = common.compare_tensor(name, actual, expected)
    result["pass_"] = result.pop("pass")
    changed = np.flatnonzero(actual != expected)
    result["different_elements"] = len(changed)
    result["first_difference"] = first_difference(actual, expected, changed)
    return result


def compare_observations(actual, expected):
    actual, expected = dict(actual), dict(expected)
    if "selected" in actual and "selected" in expected and actual["selected"].shape == expected["selected"].shape:
        for side in (actual, expected):
            order = side["selected"].argsort(axis=1, kind="stable")
            for name in ("selected", "weights"):
                if name in side and side[name].shape == order.shape:
                    side[name] = np.take_along_axis(side[name], order, axis=1)
    return {name: compare_tensor(name, actual.get(name), value) for name, value in expected.items()}
