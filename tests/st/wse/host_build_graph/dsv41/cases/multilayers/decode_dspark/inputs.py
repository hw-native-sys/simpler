# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed synthetic inputs for seven accepted candidates and one bonus token."""

import numpy as np

from ...common.golden.cann_hc import RMS_NORM_EPS
from ...common.golden.numerics import bf16

PREDICTIONS = (17, 42, 8, 29, 6, 33, 90, 129279)


def target():
    ids = np.array([76, 17, 42, 8, 29, 6, 33, 90], np.int32)
    rng = np.random.default_rng(41080)
    table = np.zeros((129280, 5120), np.uint16)
    vectors = bf16(rng.standard_normal((8, 4, 5120), dtype=np.float32)[:, 0])
    table[ids] = (vectors.view(np.uint32) >> 16).astype(np.uint16)
    gamma = bf16(rng.uniform(0.875, 1.125, 5120))
    return ids, table, gamma


def classifier(x, pre_mix, gamma, *, first_mismatch):
    """Fit eight distinct vocabulary prototypes to the independent CPU recurrence."""
    h = bf16(np.sum(x * pre_mix[:, :, None], axis=1, dtype=np.float32)) * gamma
    rows = bf16(h / np.sqrt(np.mean(h * h, axis=1, keepdims=True) + RMS_NORM_EPS))
    weight = np.zeros((129280, 5120), np.uint16)
    indices = list(PREDICTIONS)
    if first_mismatch:
        indices[0], indices[-1] = indices[-1], indices[0]
    weight[indices] = (rows.view(np.uint32) >> 16).astype(np.uint16)
    return weight
