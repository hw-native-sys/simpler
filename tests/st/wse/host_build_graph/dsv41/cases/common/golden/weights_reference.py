# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Explicit BF16 boundaries and rank-ordered FP32 weights reference."""

import numpy as np


def bf16_bits(value):
    u = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")


def from_bf16(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def project_partial(x, w):
    x = from_bf16(x)
    w = from_bf16(w)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[0] or w.shape[1] != 32:
        raise ValueError("expected X[M,Kslice] and W[Kslice,32]")
    out = np.zeros((x.shape[0], 32), np.float32)
    # Float64 computes exact BF16 product + FP32 accumulator before FP32 RNE.
    for k in range(x.shape[1]):
        out = (out.astype(np.float64) + x[:, k, None].astype(np.float64) * w[k].astype(np.float64)).astype(np.float32)
    return out


def sum_partials(partials):
    parts = list(partials)
    if not parts:
        raise ValueError("empty reduction")
    out = np.asarray(parts[0], np.float32).copy()
    for p in parts[1:]:
        if np.shape(p) != out.shape:
            raise ValueError("partial shape mismatch")
        out = np.add(out, np.asarray(p, np.float32), dtype=np.float32)
    return out


def postprocess(summed, alpha=1 / 64):
    return from_bf16(bf16_bits(np.multiply(np.asarray(summed, np.float32), np.float32(alpha), dtype=np.float32)))
