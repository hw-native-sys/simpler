# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify K layout, candidate prefix and position IDs against independently reconstructed scores."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.numerics import F4, bf16


def bf_read(path):
    return (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4")


def dequant(codes, scales):
    nib = np.stack([codes & 15, codes >> 4], axis=-1)
    f = F4[nib].reshape(*codes.shape[:-1], 4, 32)
    return (f * np.exp2(scales.astype("i4") - 127).astype("f4")[..., None]).reshape(*codes.shape[:-1], 128)


def head_sum(terms):
    # Five pairwise FP32 levels before the final BF16 position score.
    while terms.shape[-1] > 1:
        terms = terms[..., ::2] + terms[..., 1::2]
    return bf16(terms[..., 0])


def position_scores(qk, w, mode):
    positive = np.maximum(bf16(qk), 0)
    if mode != "bf16_head_fma":
        return head_sum(positive * w)
    w = bf16(w)
    score = np.zeros(positive.shape[:-1], dtype=np.float32)
    for head in range(positive.shape[-1]):
        score = bf16(score + positive[..., head] * w[..., head])
    return score


def validate_top(ids, scores, valid):
    valid = np.asarray(valid, dtype=np.int32)
    k = min(len(ids), len(valid))
    if np.any(ids[k:] != -1):
        return False
    chosen = ids[:k]
    if len(set(chosen)) != k or not set(chosen) <= set(valid):
        return False
    if not k:
        return True
    threshold = np.partition(scores[valid], -k)[-k]
    return set(valid[scores[valid] > threshold]) <= set(chosen) and np.all(scores[chosen] >= threshold)


def main_cache_encoding(row):
    bits = (row.view("<u4") >> 16).astype("<u2").reshape(-1, 16)
    em = np.max(bits >> 7 & 255, axis=1).astype("i4")
    fields = np.maximum(em - 2, 0)
    scales = (fields << 7).astype("<u2")
    inv = ((0x7F00 - scales.astype("<u4")) << 16).view("<f4")
    data = row.reshape(-1, 16) * inv[:, None]
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype="f4")
    dist = np.abs(np.abs(data[:, :, None]) - levels)
    # Prefer even code at ties.
    ordered = [0, 2, 4, 6, 1, 3, 5, 7]
    codes = np.asarray(ordered, dtype="u1")[np.argmin(dist[:, :, ordered], axis=2)]
    codes |= np.signbit(data).astype("u1") << 3
    codes[em == 0] = 0
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes() + scales.tobytes()
