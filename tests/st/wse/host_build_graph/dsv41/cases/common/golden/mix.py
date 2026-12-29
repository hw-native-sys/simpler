# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from .numerics import bf16


def owner_norm(y, gamma):
    """HC Norm sums two 32-lane halves per owner, then the 80 owners in rank order."""
    halves = (y * y).reshape(8, 80, 2, 32)
    sums = np.add.accumulate(halves, axis=-1)[..., -1]
    total = np.add.accumulate(sums[:, :, 0] + sums[:, :, 1], axis=1)[:, -1:]
    inverse = np.float32(1) / np.sqrt(total * np.float32(1 / 5120) + np.float32(1e-20))
    return bf16((y * inverse) * gamma)


def hc_results(x, pre, fn, gamma, scale, bias, hf32=True, *, attention_cube=None):
    y = bf16((x * pre[:, :, None]).sum(1))
    norm = bf16((y / np.sqrt((y * y).mean(1, keepdims=True) + np.float32(1e-20))) * gamma)
    if attention_cube is not None:
        coeff = attention_coefficients(x, fn, scale, bias, attention_cube)
        return dict(y=y, norm=norm, coefficients=coeff)
    # Scalar reference with a power-of-two step, independent of the bit-mask
    # used by the application when packing the arch35 matrix input.
    exponent = np.frexp(fn)[1]
    step = np.exp2(np.maximum(exponent - 1, -126) - 10, dtype=np.float64)
    if hf32:
        fn = np.copysign(np.floor(np.abs(fn) / step + 0.5) * step, fn).astype(np.float32)
    # Downstream mixed coefficients use the original four streams, while the
    # attention input uses the previous sublayer's pre_mix.
    flat = x.reshape(8, 20480)
    rsqrt = 1 / np.sqrt((flat * flat).mean(axis=-1, keepdims=True) + np.float32(1e-20))
    v = (flat @ fn.reshape(24, -1).T) * rsqrt
    next_pre = 1 / (1 + np.exp(-(v[:, :4] * scale[0] + bias[:4]))) + 1e-6
    post = 2 / (1 + np.exp(-(v[:, 4:8] * scale[1] + bias[4:8])))
    mat = (v[:, 8:] * scale[2] + bias[8:]).reshape(8, 4, 4)
    mat = np.exp(mat - mat.max(2, keepdims=True))
    mat = mat / mat.sum(2, keepdims=True) + 1e-6
    mat /= mat.sum(1, keepdims=True) + 1e-6
    for _ in range(19):
        mat /= mat.sum(2, keepdims=True) + 1e-6
        mat /= mat.sum(1, keepdims=True) + 1e-6
    coeff = np.concatenate((next_pre, post, mat.reshape(8, 16)), axis=1)
    return dict(y=y, norm=norm, coefficients=coeff)


def attention_coefficients(x, fn, scales, bias, cube):
    """Evaluate the 80 contiguous K64 owners in FP32 reduction order."""
    # The projection consumes HF32 weights; a Cube owner uses a high BF16 and a residual BF16.
    step = np.exp2(np.maximum(np.frexp(fn)[1] - 1, -126).astype("f8") - 10)
    weights = np.copysign(np.floor(np.abs(fn) / step + 0.5) * step, fn).astype("f4")
    high = (weights.view("<u4") & np.uint32(0xFFFF0000)).view("<f4")
    low = weights - high

    def sum_lanes(values):
        return np.add.accumulate(values, axis=-1)[..., -1]

    total = np.zeros((8, 24), "f4")
    sum_square = np.zeros((8, 1), "f4")
    for first in range(0, 5120, 64):
        k = slice(first, first + 64)
        subtotal = np.zeros_like(total)
        for stream in range(4):
            values = x[:, stream, None, k]
            if cube:
                hi = sum_lanes(values * high[None, :, stream, k])
                lo = sum_lanes(values * low[None, :, stream, k])
                subtotal += hi + lo
            else:
                terms = values * weights[None, :, stream, k]
                subtotal += sum_lanes(terms[:, :, :32])
                subtotal += sum_lanes(terms[:, :, 32:])
        total += subtotal
        sq = x[:, :, k] ** 2
        terms = (sq[:, 0] + sq[:, 1]) + (sq[:, 2] + sq[:, 3])
        sum_square[:, 0] += sum_lanes(terms[:, :32]) + sum_lanes(terms[:, 32:])

    inv = np.float32(1) / np.sqrt(sum_square * np.float32(1 / 20480) + np.float32(1e-20))
    scale = scales[[0] * 4 + [1] * 4 + [2] * 16]
    # The scalar coefficient epilogue fuses the final multiply and bias add.
    logits = ((total * inv).astype("f8") * scale.astype("f8") + bias.astype("f8")).astype("f4")

    def exp(values):
        return np.exp(values.astype("f8")).astype("f4")

    result = logits.copy()
    result[:, :8] = np.array([1] * 4 + [2] * 4, "f4") / (np.float32(1) + exp(-logits[:, :8]))
    result[:, :4] += np.float32(1e-6)
    matrix = result[:, 8:].reshape(8, 4, 4)
    matrix[:] = exp(matrix - matrix.max(axis=2, keepdims=True))
    matrix[:] = matrix / sum_lanes(matrix)[:, :, None] + np.float32(1e-6)
    for iteration in range(20):
        if iteration:
            matrix[:] = matrix / (sum_lanes(matrix)[:, :, None] + np.float32(1e-6))
        matrix[:] = matrix / (sum_lanes(matrix.transpose(0, 2, 1))[:, None, :] + np.float32(1e-6))
    return result
