# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.sparse_inputs import make_sample


def make_inputs(case):
    inputs = make_sample("c1")
    if case == "score_rounding_top512":
        recheck = retrieval.rounding_recheck_sample()
        table = recheck["combined_pages"]
        rows = 128 * len(table)
        pool = inputs["pool"]
        inputs.update(
            start=recheck["start"],
            ratio=recheck["ratio"],
            query=recheck["query_codes"],
            weight=recheck["scan_weights"],
            combined=recheck["combined_k"],
            combined_pages=table,
            blocks=recheck["candidate_blocks"],
            table=table,
            pool=np.tile(pool, ((rows + len(pool) - 1) // len(pool), 1))[:rows],
            check_order=True,
        )
        return inputs
    # Different visible subsets per token, including an empty history.
    inputs["blocks"] = [[], [0], [1], [0, 1], [1], [0], [1], [0, 1]]
    rng = np.random.default_rng(4124)
    q = rng.integers(0, 256, (8, 32, 68), dtype="u1")
    q[..., 64:] = 124
    k = rng.integers(0, 256, (16, 544), dtype="u1")
    k[:, 512:] = 125
    inputs.update(query=q, weight=rng.uniform(0.01, 0.05, (8, 32)).astype("<f4"), combined=k)
    inputs.update(ratio=1, start=8, combined_pages=np.array([0], "<u4"))
    return retrieval.with_history(inputs, case, 1, True)


def reindex_position_scores(qk, weights):
    """Match the scalar reindex kernel's FP32 sum before each BF16 conversion."""
    positive = np.maximum(bf16(qk), 0)
    weights = bf16(weights)
    score = np.zeros(positive.shape[:-1], dtype=np.float32)
    for head in range(positive.shape[-1]):
        score = bf16(score + positive[..., head] * weights[..., head])
    return score


def selection_reference(inputs, views):
    return retrieval.check_selection(
        inputs, views, 1, True, ordered=inputs.get("check_order", False), score_positions=reindex_position_scores
    )


reference = selection_reference
