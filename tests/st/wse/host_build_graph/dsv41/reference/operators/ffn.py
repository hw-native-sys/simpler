# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""FFN reference: FP32 projections feed FP32 activation without BF16 rounding."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.expert_projection import down_rows, hidden_rows
from tests.st.wse.host_build_graph.dsv41.reference.experts import activations, rows, skew_sample, weights
from tests.st.wse.host_build_graph.dsv41.reference.numerics import mx_decode
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize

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
    inputs["options"]["observe_sync"] = True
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


def reference(inputs):
    cap = 8 * max(1, (max(len(q) for q, _ in inputs["shards"]) + 7) // 8)
    expected = {}
    for slot, (q, s) in enumerate(inputs["shards"]):
        hidden_q = np.zeros((cap, 2304), "u1")
        hidden_s = np.zeros((cap, 72), "u1")
        result = np.zeros((cap, 5120), "f4")
        if len(q):
            hq, hs = hidden_rows(
                inputs["options"].get("seed", 41112),
                slot,
                mx_decode(q, s),
                inputs["expert_weights"],
                inputs.get("shared_weights"),
                projection_bf16=False,
            )
            hidden_q[: len(q)] = hq
            hidden_s[: len(q)] = hs
            result[: len(q)] = down_rows(inputs["options"].get("seed", 41112), slot, hq, hs, inputs["expert_weights"])
        expected[f"slot{slot}_expert_full_q"] = np.broadcast_to(hidden_q, (20, cap, 2304))
        expected[f"slot{slot}_expert_full_s"] = np.broadcast_to(hidden_s, (20, cap, 72))
        expected[f"slot{slot}_result"] = result[None]
    if inputs["options"].get("observe_sync"):
        counters = np.asarray([4, 4, 4, 4], "<u8").view("u1").reshape(1, 32)
        expected["ffn_sync"] = np.broadcast_to(counters, (120, 1, 32))
    return expected
