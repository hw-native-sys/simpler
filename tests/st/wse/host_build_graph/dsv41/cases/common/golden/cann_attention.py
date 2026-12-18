# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU logical-record specialization of CANN compute_attention_no_flash.

cann-recipes-infer 2239704f, ops/pypto_python/example/
test_sparse_compressed_flash_attention_pypto.py; see CANN-LICENSE.
The caller resolves physical page slots. Accumulation is FP32, with the
normalized probabilities rounded to the BF16 input type before PV.
"""

import numpy as np

from .numerics import bf16


def attention_rows(query, keys, sink):
    """Evaluate one token against all selected window and compressed records."""
    if len(keys) == 0:
        return np.zeros_like(query)
    logits = (query @ keys.T) * np.float32(query.shape[-1] ** -0.5)
    peak = logits.max(axis=-1, keepdims=True)
    mass = np.exp(logits - peak)
    denominator = mass.sum(axis=-1, keepdims=True) + np.exp(sink[:, None] - peak)
    return bf16(bf16(mass / denominator) @ keys)


def window_attention(query, window, slots, sink):
    return np.stack([attention_rows(q, window[row[row >= 0]], sink) for q, row in zip(query, slots)])
