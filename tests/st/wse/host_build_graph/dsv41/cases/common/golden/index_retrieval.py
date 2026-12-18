# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical retrieval inputs and score references shared by C1 and C2."""

import numpy as np

from .index_search import dequant, position_scores


def logical_inputs(inputs):
    return dict(
        pool=inputs["pool"],
        table=inputs["table"],
        latent=inputs["latent"],
        scan_weights=inputs["scan_weights"],
        query_codes=inputs["query_codes"],
        start=inputs["start"],
        ratio=inputs["ratio"],
        history=inputs["history"],
        index_projection=inputs.get("index_projection"),
    )


def compute_scores(logical, caches, *, bf16_accumulation=False):
    """Independent Recipes FP32 Lightning Indexer scoring: ReLU(K @ Q^T) @ w."""
    split = logical["history"][0]
    q = logical["query_codes"].reshape(8, 32, 68)
    decoded_q = dequant(q[..., :64], q[..., 64:])
    w = logical["scan_weights"]
    per_query = []
    for t in range(8):
        visible = (logical["start"] + t + 1) // logical["ratio"]
        pos = np.arange(visible)
        phys = 128 * split[pos // 128] + pos % 128
        key_val = dequant(caches["split_k"][phys], caches["split_s"][phys])
        qk = key_val @ decoded_q[t].T
        scores = position_scores(qk, w[t]) if bf16_accumulation else np.maximum(qk, np.float32(0.0)) @ w[t]
        per_query.append(scores.astype(np.float32))
    return per_query
