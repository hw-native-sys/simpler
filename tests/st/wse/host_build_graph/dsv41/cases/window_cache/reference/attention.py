# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Window-cache subset of the original DSv4.1 attention reference."""

import numpy as np

from .numerics import bf16, mx_quantize


def read_bf16(path, shape):
    return (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)


def rotate(values, cos, sin):
    result = values.copy()
    shape = (8,) + (1,) * (values.ndim - 2) + (32,)
    a, b = values[..., 448::2], values[..., 449::2]
    result[..., 448::2] = bf16(a * cos.reshape(shape) - b * sin.reshape(shape))
    result[..., 449::2] = bf16(b * cos.reshape(shape) + a * sin.reshape(shape))
    return result


def update_window(kv, gamma, cos, sin, initial, slots, *, norm_eps=1e-20):
    v = bf16(kv)
    v = bf16(v / np.sqrt((v * v).mean(axis=1, keepdims=True) + np.float32(norm_eps)) * gamma)
    codes, scale = mx_quantize(rotate(v, cos, sin))
    records = np.concatenate((codes, (scale.astype("<u2") << 7).view("u1")), axis=1)
    result = initial.copy()
    result[slots] = records
    return result
