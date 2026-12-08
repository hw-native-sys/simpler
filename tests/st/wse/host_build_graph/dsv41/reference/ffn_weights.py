# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original expert weight byte packers, without deployment APIs."""

import numpy as np

EXPERT_UP = tuple(tuple(range(30 * r, 30 * r + 24)) for r in range(3)) + (
    tuple(range(90, 120)) + tuple(30 * r + lane for r in range(3) for lane in (24, 25)),
)

DOWN_GROUPS = tuple((root,) + tuple(block for block in range(80) if block != root) for root in (0, 30, 60)) + (
    (90,) + tuple(block for block in range(80, 120) if block != 90),
)

DOWN_WIDTHS = (64, 64, 64, 128)


def encode_weight(weight, slot):
    transposed = weight.T.copy()
    if slot < 3:
        return (transposed[:, ::2] | (transposed[:, 1::2] << 4)).tobytes()
    return transposed.tobytes()


def up_weight_bytes(seed, slot, rank, part, weights, shared_weights=None):
    if slot != 3:
        return routed_columns(seed, slot, rank, part, weights)
    width = 2304 // len(EXPERT_UP[slot])
    if shared_weights is not None:
        matrix, scale = shared_weights
        column = 2304 * part + width * rank
        w = matrix[:, column : column + width].T
        ws = scale[:, column : column + width].transpose(1, 0, 2).reshape(width, 160)
    else:
        w, ws = weights(seed, slot, rank, part, width, 5120)
    return encode_weight(w, slot), ws


def routed_columns(seed, slot, lane, part, weights):
    lo = lane * 96
    base, skip = divmod(lo, 64)
    panels = [weights(seed, slot, rank, part, 64, 5120) for rank in (base, base + 1)]
    w, s = (np.concatenate(arr)[skip : skip + 96] for arr in zip(*panels))
    return encode_weight(w, slot), s


def down_partition(revised):
    tiles = np.arange(37)
    if revised:
        return (160 * np.minimum(tiles, 32)).astype("<u4")
    return (16 * (320 * tiles // 36)).astype("<u4")


def down_weight_slice(seed, slot, start, end, weights):
    # Recover the original logical columns even when a new slice crosses old rank boundaries.
    old = down_partition(False)
    codes = []
    scales = []
    for j, (left, right) in enumerate(zip(old[:-1], old[1:])):
        lo, hi = max(start, int(left)), min(end, int(right))
        if lo >= hi:
            continue
        w, s = weights(seed, slot, j, 2, int(right - left), 2304)
        codes.append(w[lo - int(left) : hi - int(left)])
        scales.append(s[lo - int(left) : hi - int(left)])
    return np.concatenate(codes), np.concatenate(scales)


def down_weight_bytes(seed, slot, first, end, weights):
    w, scales = down_weight_slice(seed, slot, first, end, weights)
    return encode_weight(w, slot), scales
