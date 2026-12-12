# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C1 fixture generation and independent full-K projection/RMSNorm."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.indexer import operands
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.operators.common.deployment import CORES

ROWS, HIDDEN, CHANNELS, SHARD_K = 8, 5120, 512, 64
WORK_CORES = HIDDEN // SHARD_K
QUERY_SHARDS, QUERY_ROW_BYTES = 128, 17


def make_inputs(case):
    members = list(range(WORK_CORES))
    if case == "fixed_batch":
        fixed_x, _, _, weight, _, gamma, _, _ = operands(41012)
        seeds = (41012,)
    else:
        rng = np.random.default_rng(41020)
        weight = rng.uniform(-0.02, 0.02, (CHANNELS, HIDDEN))
        weight[:2] = 0
        weight[0, ::SHARD_K] = 0.015625
        weight[1, SHARD_K - 1 :: SHARD_K] = -0.015625
        weight = bf16(weight)
        gamma = bf16(rng.uniform(0.75, 1.25, CHANNELS))
        seeds = (41012, 41032)
        if case == "permuted_two_batches":
            members = [(11 + 29 * rank) % CORES for rank in range(WORK_CORES)]

    batches = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        generated_x = rng.normal(size=(ROWS, HIDDEN))
        x = fixed_x if case == "fixed_batch" else bf16(generated_x)
        query = rng.integers(0, 256, (ROWS, QUERY_SHARDS, QUERY_ROW_BYTES), dtype="u1")
        query[:, :, -1] = rng.integers(116, 121, (ROWS, QUERY_SHARDS), dtype="u1")
        batches.append((x, query))
    return dict(wk=weight, gamma=gamma, members=members, batches=batches)


def reference(inputs):
    weight = inputs["wk"].astype("f8")
    expected = {}
    for batch, (x, query) in enumerate(inputs["batches"]):
        suffix = f"_{batch}" if len(inputs["batches"]) > 1 else ""
        projected = (x.astype("f8") @ weight.T).astype("<f4")
        normalized = norm(projected, inputs["gamma"])
        expected["latent" + suffix] = projected[:, None, :]
        expected["latent_out" + suffix] = np.broadcast_to(normalized, (WORK_CORES, ROWS, CHANNELS))
        expected["q_gather" + suffix] = np.broadcast_to(
            query.reshape(ROWS, -1), (WORK_CORES, ROWS, QUERY_SHARDS * QUERY_ROW_BYTES)
        )
    return expected
