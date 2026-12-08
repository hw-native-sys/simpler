# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Finite BF16 operand encoding for the fixed recipe's standard dynamic MX call."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16, encode_fp8, mx_quantize


def quantize(x, mode):
    if mode != "ocp_e4m3":
        return mx_quantize(x)
    x = bf16(x)
    if x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("the standard MX reference requires finite BF16 groups of 32")
    grouped = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.max(np.abs(grouped), axis=-1)
    fields = (peak.view("<u4") >> 23).astype("i4")
    scale = np.maximum(fields - 8, 0).astype("u1")
    reciprocal = np.where(scale > 0, np.exp2(127 - scale.astype("i4")), 0).astype("f4")
    return encode_fp8(grouped * reciprocal[..., None]).reshape(x.shape), scale


def mode(scene, key="mx_mode"):
    return scene.get("application_meta", {}).get(key, scene["config"].get(key))
