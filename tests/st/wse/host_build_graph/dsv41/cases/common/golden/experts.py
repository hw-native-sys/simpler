# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic experts operands shared by deployment and the independent reference."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16

from .quant import quantize


def activations(seed):
    return bf16(np.random.default_rng([seed, 111]).normal(0, 0.5, (2, 8, 5120)))


def rows(slot):
    # (originating EP rank, position). Routed slots have eight local and eight
    # remote request rows. Slot order is independent of the physical TP rank.
    return [(chip, (3 * t + slot) % 8) for chip in (range(1) if slot == 3 else range(2)) for t in range(8)]


def weights(seed, slot, rank, part, n, k, *, routed=None):
    rng = np.random.default_rng([seed, slot, rank, part, 116])
    if routed is None:
        routed = slot < 3
    if routed:
        codes = rng.integers(0, 16, (n, k), dtype="u1")
    else:
        codes = rng.integers(20, 104, (n, k), dtype="u1")
        codes |= rng.integers(0, 2, codes.shape, dtype="u1") << 7
    scales = rng.integers(119, 123, (n, k // 32), dtype="u1")
    if not routed and slot == 3:
        # Shared W8 uses 32x32 scale blocks, including the 16-column end tile.
        scales = np.repeat(scales[::32], 32, axis=0)[:n]
    return codes, scales


def route_capacity(routes):
    """Local Top-6 can add at most eight tokens to each routed slot; shared always has eight."""
    valid_bound = max([8] + [len(route) + 8 for route in routes[:3]])
    return ((valid_bound + 7) // 8) * 8


CASES = {
    "skew_empty": {
        "revised_experts": True,
        "down_receivers_only": True,
        "slot_rows": [
            [],
            [[0, 1]],
            [
                [0, 2],
                [0, 5],
                [0, 0],
                [0, 3],
                [0, 6],
                [0, 1],
                [0, 4],
                [0, 7],
                [1, 2],
                [1, 5],
                [1, 0],
                [1, 3],
                [1, 6],
                [1, 1],
                [1, 4],
            ],
            [[0, 3], [0, 6], [0, 1], [0, 4], [0, 7], [0, 2], [0, 5], [0, 0]],
        ],
        "compact_expert_weights": True,
        "step_budget": 5000000000,
    }
}


def skew_operands(case):
    options = dict(CASES[case])
    x = activations(options.get("seed", 41112))
    return options, x, weights, quantize(x, "ocp_e4m3")


def skew_sample(up):
    options, external, weights, _ = skew_operands("skew_empty")
    rng = np.random.default_rng(41115)
    shards = []
    for route in options["slot_rows"]:
        if up:
            a = np.array([external[r, t] for r, t in route], dtype="f4").reshape(len(route), 5120)
        else:
            a = bf16(rng.normal(size=(len(route), 2304)))
        shards.append(
            quantize(a, "ocp_e4m3") if len(route) else (np.empty(a.shape, "u1"), np.empty((0, a.shape[1] // 32), "u1"))
        )
    return dict(options=options, expert_weights=weights, shards=shards)
