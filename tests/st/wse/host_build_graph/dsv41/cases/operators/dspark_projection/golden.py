# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16


def project(f, n, w, gamma):
    # A BF16 product fits in FP32. Accumulate in K order across all 240 panels
    # so host BLAS tiling cannot flip a later E4M3 rounding decision.
    raw = np.zeros((n, 5120), np.float32)
    for col, weight in zip(bf16(f[:n]).T, bf16(w), strict=True):
        raw += col[:, None] * weight
    raw = bf16(raw)
    squares = (raw * raw).reshape(n, 80, 2, 32)
    partials = np.add.accumulate(squares[:, :, 0] + squares[:, :, 1], axis=-1)[:, :, -1].copy()
    # AllReduce folds the last 16 ranks first, then halves the active set.
    for half in (64, 32, 16, 8, 4, 2, 1):
        extra = partials.shape[1] - half
        partials[:, :extra] += partials[:, half:]
        partials = partials[:, :half]
    out = np.zeros((8, 5120), np.float32)
    out[:n] = bf16(raw / np.sqrt(partials / 5120 + RMS_NORM_EPS) * bf16(gamma))
    return out
