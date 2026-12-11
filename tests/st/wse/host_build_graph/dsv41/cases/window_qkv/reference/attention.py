# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from .numerics import bf16, mx_decode
from .projection import project_kv
from .quant import quantize


def rotate(values, cos, sin):
    result = values.copy()
    shape = (8,) + (1,) * (values.ndim - 2) + (32,)
    a, b = values[..., 448::2], values[..., 449::2]
    result[..., 448::2] = bf16(a * cos.reshape(shape) - b * sin.reshape(shape))
    result[..., 449::2] = bf16(b * cos.reshape(shape) + a * sin.reshape(shape))
    return result

def window_qkv(qr, hidden, wqb, wqb_scale, wkv, wkv_scale, cos, sin):
    q_activation = mx_decode(*quantize(qr, "ocp_e4m3")).astype("f8")
    q = np.empty((len(qr), len(wqb) // 512, 512), dtype="<f4")
    for head in range(q.shape[1]):
        n = slice(512 * head, 512 * (head + 1))
        weight = mx_decode(wqb[n], wqb_scale[n]).astype("f8")
        q[:, head] = bf16(q_activation @ weight.T)
    codes, scales = quantize(hidden, "ocp_e4m3")
    kv = project_kv(mx_decode(codes, scales), wkv, wkv_scale)
    return dict(query=rotate(q, bf16(cos), bf16(sin)), kv_sum=kv, kv_projection=bf16(kv),
                kv_codes=codes, kv_scales=scales)
