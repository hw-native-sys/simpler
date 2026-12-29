# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference for the DSv4.1 sqrtsoftplus Gate.

Adapted from cann-recipes-infer 2239704f, ops/ascendc/examples/
test_npu_moe_gating_top_k.py (softplus and moe_gating_top_k_numpy, norm_type=2).
Copyright (c) 2025 Huawei Technologies Co., Ltd. See CANN-LICENSE.
"""

import numpy as np

from .numerics import bf16


def select_from_logits(logits, bias, *, upstream=False):
    top_k = {128: 3, 384: 6}[logits.shape[-1]]
    # CANN uses log(1 + exp(x)); WSE preserves small probabilities with log1p.
    softplus = np.log(1 + np.exp(logits)) if upstream else np.logaddexp(np.float32(0), logits)
    scores = np.sqrt(softplus)
    ids = np.argsort(-(scores + bias), axis=-1, kind="stable")[:, :top_k].astype("<i4")
    weights = np.take_along_axis(scores, ids, axis=-1)
    weights /= weights.sum(axis=-1, keepdims=True) + np.float32(1e-20)
    weights *= np.float32(1.5)
    return ids, weights


def gate_reference(hidden, weight, bias):
    return select_from_logits(bf16(hidden) @ bf16(weight).T, bias)
