# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from .numerics import mx_decode


def project_kv(activation, codes, scales):
    weight = mx_decode(codes, scales)
    result = np.zeros((len(activation), len(weight)), dtype="<f4")
    for start in range(0, activation.shape[1], 128):
        k = slice(start, start + 128)
        result += panel_dot(activation[:, k], weight[:, k])
    return result

def panel_dot(left, weight):
    """Local MX Cube. Operands are already decoded; weights are [N,K]."""
    if left.ndim != 2 or weight.ndim != 2 or left.shape[1] != weight.shape[1]:
        raise ValueError("incompatible projection operands")
    right = np.ascontiguousarray(weight.T, dtype=np.float32)
    total = np.zeros((len(left), len(weight)), dtype=np.float32)
    for start in range(0, left.shape[1], 128):
        panel = np.zeros_like(total)
        for k in range(start, min(start + 128, left.shape[1])):
            panel += left[:, k, None] * right[k]
        total += panel
    return total
