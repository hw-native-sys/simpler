# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU arithmetic used by the seven layer samples."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import (
    F4,
    bf16,
    encode_fp8,
    mx_decode,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import panel_dot


def dense_dot(left, weight):
    return left @ weight.T


def decoded_weight(weights, seed, slot, rank, part, width, k):
    codes, scales = weights(seed, slot, rank, part, width, k)
    if slot == 3:
        return mx_decode(codes, scales)
    return (
        F4[codes].reshape(width, k // 32, 32) * np.exp2(scales.astype("i4") - 127).astype("f4")[:, :, None]
    ).reshape(width, k)


def hidden_rows(seed, slot, inp, weights, shared_weights=None):
    # Routed FP4 uses MX_ACC; shared FP8 uses K128 panel sums before adding.
    project = panel_dot if slot == 3 else dense_dot
    codes, scales = [], []

    def weight(rank, part):
        if slot == 3 and shared_weights is not None:
            w, s = shared_weights
            n = part * 2304 + 64 * rank
            return mx_decode(w[:, n : n + 64].T, s[:, n : n + 64].transpose(1, 0, 2).reshape(64, 160))
        return decoded_weight(weights, seed, slot, rank, part, 64, 5120)

    # The seeded weight fixture has 36 consecutive 64-column blocks per projection.
    for j in range(36):
        gate = project(inp, weight(j, 0))
        up = project(inp, weight(j, 1))
        gate, up = bf16(gate), bf16(up)
        gate = np.minimum(gate, 10)
        up = np.clip(up, -10, 10)
        with np.errstate(over="ignore"):
            hidden = (gate / (1 + np.exp(-gate))) * up
        # Recipes adds positive zero before storing the FP32 activation for MX quantization.
        grouped = (hidden + np.float32(0)).reshape(len(inp), 2, 32)
        peak = np.maximum(abs(grouped).max(axis=-1), np.float32(1e-4))
        exponent = np.ceil(np.log2(peak.astype("f8") / 448)).astype("i4")
        codes.append(encode_fp8(grouped / np.exp2(exponent).astype("f4")[:, :, None]).reshape(len(inp), 64))
        scales.append((exponent + 127).astype("u1"))
    return np.concatenate(codes, axis=1), np.concatenate(scales, axis=1)


def down_rows(seed, slot, codes, scales, weights):
    hidden = mx_decode(codes, scales)
    # Reconstruct the logical matrix in the seeded fixture’s N16 column order.
    fixture_columns = np.diff(16 * (320 * np.arange(37) // 36))
    return np.concatenate(
        [
            bf16(dense_dot(hidden, decoded_weight(weights, seed, slot, j, 2, int(w), 2304)))
            for j, w in enumerate(fixture_columns)
        ],
        axis=1,
    )
