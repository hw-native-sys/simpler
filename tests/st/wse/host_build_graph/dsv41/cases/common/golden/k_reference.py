# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent K component reference; reduced inputs are host fixtures, not SUM proof."""

import numpy as np


def bf16_bits(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def decode(x):
    return (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16(x):
    return decode(bf16_bits(x))


def sylvester(n=128):
    h = np.ones((1, 1), np.float32)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    if len(h) != n:
        raise ValueError("power-of-two order required")
    return h


def wk_partial(x, w):
    x = bf16(x)
    w = bf16(w)
    result = np.zeros((len(x), len(w)), np.float32)
    for k in range(x.shape[1]):
        result = np.float32(result + np.float32(x[:, k, None] * w[None, :, k]))
    return result


def fp32_adjacent_tree_sum(values):
    """Explicit FP32 adjacent-pair tree, a requested design, not current ISA SUM."""
    stage = np.asarray(values, dtype=np.float32)
    size = stage.shape[-1]
    if size < 1 or size & (size - 1):
        raise ValueError("power-of-two reduction length required")
    while stage.shape[-1] > 1:
        stage = np.float32(stage[..., ::2] + stage[..., 1::2])
    return stage[..., 0]


def four_pe_norm_sum(square):
    """Four contiguous 32-channel subtrees plus (s0+s1)+(s2+s3)."""
    square = np.asarray(square, dtype=np.float32)
    if square.shape[-1] != 128:
        raise ValueError("K Norm requires 128 channels")
    partials = fp32_adjacent_tree_sum(square.reshape(*square.shape[:-1], 4, 32))
    return fp32_adjacent_tree_sum(partials)


def norm_tree_fixture():
    """Order-sensitive BF16 inputs and distinct per-channel/PE RoPE parameters."""
    reduced = np.ones((3, 128), np.float32)
    reduced[0, 0] = 4096
    reduced[1, 32] = 4096
    reduced[2, 96] = 4096
    # Cover signs and PE boundaries without removing the 2**24 + small terms witness.
    reduced[:, 1::2] *= -1
    gamma = bf16(np.linspace(0.5, 1.5, 128, dtype=np.float32))
    angles = np.arange(192, dtype=np.float32).reshape(3, 64) * np.float32(0.037)
    return reduced, gamma, np.sin(angles).astype(np.float32), np.cos(angles).astype(np.float32)


def postprocess(reduced, gamma, sine, cosine, ht, epsilon=1e-6, scale=1 / np.sqrt(128)):
    """Four-PE tree design reference, including FP32/BF16 operation boundaries.

    The requested reduction order is pending pto-spec #438; this does not claim
    equivalence to the currently specified sequential TROWSUM implementation.
    """
    x = bf16(reduced)
    gamma = bf16(gamma)
    square = np.float32(x * x)
    sums = four_pe_norm_sum(square)
    denom = np.float32(np.float32(sums / np.float32(128)) + np.float32(epsilon))
    rms = np.float32(1 / np.sqrt(denom))
    norm = bf16(np.float32(np.float32(x * rms[:, None]) * gamma))
    rope = norm.copy()
    e = norm[:, 64::2]
    o = norm[:, 65::2]
    rope[:, 64::2] = bf16(np.float32(np.float32(e * cosine[:, ::2]) - np.float32(o * sine[:, ::2])))
    rope[:, 65::2] = bf16(np.float32(np.float32(e * sine[:, 1::2]) + np.float32(o * cosine[:, 1::2])))
    cube = np.zeros_like(rope)
    for k in range(128):
        cube = np.float32(cube + np.float32(rope[:, k, None] * ht[None, :, k]))
    return norm, rope, cube, bf16(np.float32(cube * np.float32(scale)))


def quantize_k(x, standalone=True):
    x = bf16(x)
    records = np.zeros((len(x), 68), np.uint8)
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    for row in range(len(x)):
        for g in range(4):
            v = x[row, g * 32 : (g + 1) * 32]
            a = np.max(np.abs(v))
            a = np.maximum(a, np.float32(6 * np.float32(2.0**-126)))
            f = np.float32(a * np.float32(1 / 6))
            u = f.view(np.uint32)
            e = int(u >> 23) + int((u & 0x7FFFFF) != 0)
            records[row, 64 + g] = e
            inv = np.array(np.uint32((254 - e) << 23)).view(np.float32)
            if standalone and e == 254:
                inv = np.float32(2.0**-127)
            z = np.float32(v * inv)
            codes = np.empty(32, np.uint8)
            for i, value in enumerate(z):
                distance = np.abs(levels - np.abs(value))
                candidates = np.flatnonzero(distance == distance.min())
                code = (
                    int(candidates[0])
                    if standalone
                    else int(next((c for c in candidates if c % 2 == 0), candidates[0]))
                )
                sign = int(v[i] < 0) if standalone else int(np.signbit(value))
                codes[i] = code + 8 * sign
            records[row, g * 16 : (g + 1) * 16] = codes[::2] | (codes[1::2] << 4)
    return records
