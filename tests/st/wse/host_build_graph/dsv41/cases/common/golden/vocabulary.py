# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full vocabulary, seed 41125. The seed per shard preserves the signed input."""

import numpy as np


def _bits(x):
    word = x.astype("<f4").view("<u4")
    return ((word + 0x7FFF + ((word >> 16) & 1)) >> 16).astype("<u2")


def _expand(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def make_inputs(case):
    seed = 41125
    x = _bits(np.random.default_rng(seed).normal(0, 0.5, (8, 5120)))
    weight = np.empty((129280, 5120), "<u2")
    # Reproduce the fixture's RNG stream boundaries. The resulting logical
    # weight tensor is independent of the 120 N16 projection owners.
    streams = 144
    for stream in range(streams):
        first = (8080 * stream // streams) * 16
        end = (8080 * (stream + 1) // streams) * 16
        rng = np.random.default_rng([seed, stream, 125])
        weight[first:end] = _bits(rng.uniform(-0.015625, 0.015625, (end - first, 5120)))
    return dict(x=x, w=weight)


def reference(inputs):
    x = _expand(inputs["x"])
    weight = inputs["w"]
    result = np.empty((8, len(weight)), "<f4")
    for start in range(0, len(weight), 896):
        rows = _expand(weight[start : start + 896])
        result[:, start : start + len(rows)] = _expand(_bits(x @ rows.T))
    return x, result
