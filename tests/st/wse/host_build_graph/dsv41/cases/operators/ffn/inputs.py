# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Inputs for the ffn operator."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import activations, rows, skew_sample, weights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import quantize

CASES = ("fixed_batch", "skew_empty", "tails", "all_empty", "remapped", "shared_layout")


def make_inputs(case):
    if case == "skew_empty":
        inputs = skew_sample(True)
    else:
        counts = (1, 7, 9, 8) if case == "tails" else (0, 0, 0, 0) if case == "all_empty" else (2, 3, 4, 8)
        external = activations(41112)
        shards = []
        for slot, count in enumerate(counts):
            route = rows(slot)[:count]
            if count:
                chip, token = np.asarray(route).T
                shards.append(quantize(external[chip, token], "ocp_e4m3"))
            else:
                shards.append((np.zeros((0, 5120), "u1"), np.zeros((0, 160), "u1")))
        inputs = dict(options=dict(seed=41112), shards=shards, expert_weights=weights)
    inputs["options"]["remapped"] = case == "remapped"
    if case == "shared_layout":
        matrix = np.empty((5120, 4608), "u1")
        scale = np.empty((80, 4608, 2), "u1")
        for part in range(2):
            for rank in range(36):
                w, s = weights(41112, 3, rank, part, 64, 5120)
                column = 2304 * part + 64 * rank
                matrix[:, column : column + 64] = w.T
                scale[:, column : column + 64] = s.reshape(64, 80, 2).transpose(1, 0, 2)
        inputs["shared_weights"] = (matrix, scale)
    return inputs
