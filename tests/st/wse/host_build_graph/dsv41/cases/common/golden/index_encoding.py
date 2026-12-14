# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np


def fp4_pack(x, branch=None):
    grouped = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.maximum(np.max(abs(grouped), axis=-1), np.float32(6 * np.finfo("f4").tiny))
    exponent = np.ceil(np.log2(peak.astype("f8") / 6)).astype("i4")
    if branch == "q":
        exponent = np.where(np.all(grouped == 0, axis=-1), 0, exponent)
    reduced = grouped / np.exp2(exponent).astype("f4")[..., None]
    if branch in ("q", "k"):
        cutoffs = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype="f4")
        n = np.searchsorted(cutoffs, np.abs(reduced), side="right" if branch == "q" else "left").astype("u1")
        n = (n | ((reduced < 0).astype("u1") << 3)).reshape(x.shape)
        return np.concatenate((n[..., ::2] | (n[..., 1::2] << 4), (exponent + 127).astype("u1")), axis=-1)
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], "f4")
    distance = np.abs(np.abs(reduced[..., None]) - levels)
    # An exact midpoint selects the even E2M1 code.
    even = np.argmin(distance[..., ::2], axis=-1) * 2
    odd = np.argmin(distance[..., 1::2], axis=-1) * 2 + 1
    e = np.take_along_axis(distance, even[..., None], axis=-1)[..., 0]
    o = np.take_along_axis(distance, odd[..., None], axis=-1)[..., 0]
    n = (np.where(e <= o, even, odd) | (np.signbit(reduced) << 3)).astype("u1").reshape(x.shape)
    return np.concatenate((n[..., ::2] | (n[..., 1::2] << 4), (exponent + 127).astype("u1")), axis=-1)


def query_rotation(raw, cs, mode):
    out = raw.copy()
    if mode == "qw_split_k_adjacent":
        tail = raw[:, 64:]
        partner = np.concatenate((-tail[:, 32:], tail[:, :32]), axis=1)
        cos = np.repeat(cs[:, :, 0], 2, axis=1)
        sin = np.repeat(cs[:, :, 1], 2, axis=1)
        out[:, 64:] = ((tail * cos).astype("f8") + partner.astype("f8") * sin).astype("f4")
    else:
        left, right = raw[:, 64::2], raw[:, 65::2]
        out[:, 64::2] = left * cs[:, :, 0] - right * cs[:, :, 1]
        out[:, 65::2] = right * cs[:, :, 0] + left * cs[:, :, 1]
    return out
