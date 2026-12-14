# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent fixture reference. BF16 input/output, FP32 mul/add boundaries.
QR FP8 scaling is injected fixture policy; no end-to-end CANN equivalence claim.
"""

import numpy as np


def bf16(x):
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def unbf16(x):
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def sylvester(n):
    if n < 1 or n & (n - 1):
        raise ValueError("power of two required")
    h = np.ones((1, 1), np.float32)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def fp8_levels():
    b = np.arange(127, dtype=np.uint8)
    e = b >> 3
    m = b & 7
    return np.where(
        e == 0, m.astype(np.float32) * 2**-9, (1 + m.astype(np.float32) / 8) * np.exp2(e.astype(np.float32) - 7)
    ).astype(np.float32)


def encode_nearest(x, levels):
    v = np.asarray(x, np.float32)
    d = np.abs(np.abs(v)[..., None] - levels)
    # IEEE ties select the even code.
    minimum = d.min(axis=-1, keepdims=True)
    ties = d == minimum
    even = ties & ((np.arange(len(levels)) & 1) == 0)
    idx = np.where(even.any(axis=-1), even.argmax(axis=-1), ties.argmax(axis=-1)).astype(np.uint8)
    return idx | ((np.signbit(v).astype(np.uint8)) * 128)


def quant_fp8(x, maximum=448.0, zero_scale=1.0):
    a = np.asarray(x, np.float32).reshape(-1, 32)
    mx = np.abs(a).max(axis=1)
    divided = (mx * np.float32(1 / maximum)).astype(np.float32)
    sf = np.exp2(np.ceil(np.log2(np.maximum(divided, np.float32(2**-126))))).astype(np.float32)
    sf = np.where(mx == 0, np.float32(zero_scale), sf).astype(np.float32)
    scales = ((sf.view(np.uint32) >> 23) & 255).astype(np.uint8)
    return encode_nearest((a / sf[:, None]).astype(np.float32), fp8_levels()).reshape(np.asarray(x).shape), scales


def decode_fp8(p, s):
    p = np.asarray(p, np.uint8)
    v = fp8_levels()[p & 127] * np.where(p & 128, -1.0, 1.0)
    return (
        (v.reshape(-1, 32) * np.exp2(np.asarray(s, np.float32).reshape(-1, 1) - 127))
        .reshape(p.shape)
        .astype(np.float32)
    )


def quant_fp4(x, standalone=True):
    a = np.asarray(x, np.float32).reshape(-1, 32)
    mx = np.abs(a).max(axis=1)
    bits = mx.view(np.uint32)
    sb = (
        (bits & 0x7F800000)
        - np.uint32(0x01000000)
        + np.where((bits & 0x7FFFFF) > 0x400000, np.uint32(0x800000), np.uint32(0))
    )
    sb = np.maximum(sb.view(np.int32), np.int32(0x800000)).astype(np.uint32)
    if standalone:
        sb = np.where(mx == 0, np.uint32(0x3F800000), sb)
    sf = sb.view(np.float32)
    v = (a / sf[:, None]).astype(np.float32)
    if standalone:
        v = np.where(a == 0, np.float32(0), v)
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    codes = encode_nearest(v, levels)
    codes = (codes & 7) | ((codes >> 4) & 8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed, ((sb >> 23) & 255).astype(np.uint8)


def records(x, standalone):
    a = np.asarray(x, np.float32)
    p, s = quant_fp4(a, standalone)
    return np.concatenate([p.reshape(a.shape[0], -1), s.reshape(a.shape[0], -1)], axis=1).astype(np.uint8)


def rope(x, sine, cosine):
    a = np.array(x, np.float32, copy=True)
    e = a[:, 64::2].copy()
    o = a[:, 65::2].copy()
    a[:, 64::2] = (e * cosine[:, ::2]).astype(np.float32) - (o * sine[:, ::2]).astype(np.float32)
    a[:, 65::2] = (e * sine[:, 1::2]).astype(np.float32) + (o * cosine[:, 1::2]).astype(np.float32)
    return bf16(a)
