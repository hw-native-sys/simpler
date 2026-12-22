# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Recipes DSv4.1 expert reference on the existing FFN input shards."""

import json

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.expert_projection import down_rows, hidden_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import activations, rows, skew_sample, weights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import decode_fp8, mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import FFN_CODES, FFN_RESULT, FFN_SCALES

CASES = ("fixed_batch", "skew_empty", "tails", "all_empty", "remapped", "shared_layout")


def make_inputs(case):
    if case == "skew_empty":
        inputs = skew_sample(True)
    else:
        counts = (1, 7, 9, 8) if case == "tails" else (0, 0, 0, 0) if case == "all_empty" else (2, 3, 4, 8)
        external = activations(41112)
        shards = []
        for slot, count in enumerate(counts):
            route = rows(slot)[:count]
            if count:
                chip, token = np.asarray(route).T
                shards.append(quantize(external[chip, token], "ocp_e4m3"))
            else:
                shards.append((np.zeros((0, 5120), "u1"), np.zeros((0, 160), "u1")))
        inputs = dict(options=dict(seed=41112), shards=shards, expert_weights=weights)
    inputs["options"]["remapped"] = case == "remapped"
    if case == "shared_layout":
        matrix = np.empty((5120, 4608), "u1")
        scale = np.empty((80, 4608, 2), "u1")
        for part in range(2):
            for rank in range(36):
                w, s = weights(41112, 3, rank, part, 64, 5120)
                column = 2304 * part + 64 * rank
                matrix[:, column : column + 64] = w.T
                scale[:, column : column + 64] = s.reshape(64, 80, 2).transpose(1, 0, 2)
        inputs["shared_weights"] = (matrix, scale)
    return inputs


def expert_rows(inputs, slot, codes, scales):
    """Independent expert arithmetic over the encoded input accepted by WSE."""
    if not len(codes):
        return (np.zeros((0, 2304), "u1"), np.zeros((0, 72), "u1"), np.zeros((0, 5120), "f4"))
    seed = inputs["options"].get("seed", 41112)
    weight = inputs["expert_weights"]
    hidden_codes, hidden_scales = hidden_rows(
        seed, slot, mx_decode(codes, scales), weight, inputs.get("shared_weights")
    )
    result = down_rows(seed, slot, hidden_codes, hidden_scales, weight)
    return hidden_codes, hidden_scales, result


def reference(inputs):
    cap = 8 * max(1, (max(len(q) for q, _ in inputs["shards"]) + 7) // 8)
    expected = {}
    for slot, (q, s) in enumerate(inputs["shards"]):
        hidden_q = np.zeros((cap, 2304), "u1")
        hidden_s = np.zeros((cap, 72), "u1")
        result = np.zeros((cap, 5120), "f4")
        hq, hs, out = expert_rows(inputs, slot, q, s)
        hidden_q[: len(q)], hidden_s[: len(q)], result[: len(q)] = hq, hs, out
        expected[f"slot{slot}_expert_full_q"] = np.broadcast_to(hidden_q, (20, cap, 2304))
        expected[f"slot{slot}_expert_full_s"] = np.broadcast_to(hidden_s, (20, cap, 72))
        expected[f"slot{slot}_result"] = result[None]
    return expected


# Recipes test_npu_swiglu_group_quant.py (2239704f), MXFP8 round_scale path.
# PyPTO-Lib expert_routed.py / expert_shared.py (c795bd7c), BF16 output.
PRECISION_CHECK = "expert_precision"


def measure(actual, expected, kind):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(passed=False, elements=int(expected.size), reason="shape/dtype mismatch")
    size = int(expected.size)
    if kind == "codes":
        # The Recipes requantize check measures distance in signed byte order.
        rule = FFN_CODES
        distance = np.abs(actual.view("i1").astype("i2") - expected.view("i1").astype("i2"))
        distance[((actual & 0x7F) == 0) & ((expected & 0x7F) == 0)] = 0
        invalid = ~np.isfinite(decode_fp8(actual)) | ~np.isfinite(decode_fp8(expected))
        bad_mask, allowed = (distance > rule.atol) | invalid, int(rule.max_error_ratio * size)
    elif kind == "scales":
        rule = FFN_SCALES
        distance = np.abs(actual.astype("i2") - expected.astype("i2"))
        bad_mask, allowed = distance > rule.atol + rule.rtol * expected, round(rule.max_error_ratio * size)
    elif kind == "result":
        rule = FFN_RESULT
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            return dict(passed=False, elements=size, reason="non-finite values")
        delta = np.abs(actual - expected)
        distance = np.where(
            delta < rule.diff_thd,
            delta,
            delta / (np.maximum(np.maximum(abs(actual), abs(expected)), (2**-14) / rule.diff_thd) + 1e-9),
        )
        bad_mask, allowed = distance > rule.diff_thd, round(rule.pct_thd * size)
    elif kind == "exact":
        distance = (actual != expected).astype("u1")
        bad_mask, allowed = distance != 0, 0
    else:
        raise ValueError(f"unknown FFN precision rule: {kind}")
    bad = int(np.count_nonzero(bad_mask))
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        max_error=float(distance.max(initial=0)),
        first=list(map(int, np.argwhere(bad_mask)[0])) if bad else None,
    )


def check_precision(case, views):
    inputs = make_inputs(case)
    expected = reference(inputs)
    results = {}
    for name, reference_value in expected.items():
        if name not in views:
            results[name] = dict(passed=False, elements=int(reference_value.size), reason="missing output")
            continue
        actual = np.stack([value for _, value in sorted(views[name].items())])
        if actual.shape != reference_value.shape:
            results[name] = measure(actual, reference_value, "exact")
            continue
        slot = int(name[4])
        rows = len(inputs["shards"][slot][0])
        kind = "codes" if name.endswith("_q") else "scales" if name.endswith("_s") else "result"
        # Replicated Up views must each meet the budget independently.
        for block, (a, e) in enumerate(zip(actual, reference_value, strict=True)):
            results[f"{name}/{block}"] = measure(a[:rows], e[:rows], kind)
            results[f"{name}/{block}/padding"] = measure(a[rows:], e[rows:], "exact")
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    return (
        [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]],
        sum(result["elements"] for result in results.values()),
    )
