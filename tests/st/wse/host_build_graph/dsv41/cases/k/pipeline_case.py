# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Small public eight-core WK/SUM/K case with independent logical reference."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.k_reference import (
    bf16_bits,
    decode,
    postprocess,
    quantize_k,
    sylvester,
    wk_partial,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import sum_partials


def make_inputs(case):
    if case not in ("pipeline", "pipeline_cann"):
        raise ValueError("unknown K pipeline case " + case)
    rng = np.random.default_rng(119)
    rows = 8
    hadamard = sylvester()[:, rng.permutation(128)] * rng.choice([-1, 1], 128)[:, None]
    angles = np.arange(rows * 64, dtype=np.float32).reshape(rows, 64) * np.float32(0.03)
    return dict(
        x=bf16_bits(rng.normal(size=(rows, 512)) * 0.1),
        wk=bf16_bits(rng.normal(size=(128, 512)) * 0.1),
        gamma=bf16_bits(rng.uniform(0.7, 1.3, 128)),
        sine=np.sin(angles).astype("<f4"),
        cosine=np.cos(angles).astype("<f4"),
        ht=bf16_bits(hadamard.T.copy()),
        quant_mode=int(case == "pipeline_cann"),
    )


def _binomial_reduce(partials, owner_rank):
    order = [owner_rank] + [r for r in range(len(partials)) if r != owner_rank]
    values = [np.asarray(partials[r], np.float32).copy() for r in order]
    step = 1
    while step < len(values):
        for i in range(0, len(values), 2 * step):
            if i + step < len(values):
                values[i] = np.add(values[i], values[i + step], dtype=np.float32)
        step *= 2
    return values[0]


def reference(inputs, *, owner_rank=None):
    partials = [
        wk_partial(
            decode(inputs["x"])[:, rank * 64 : (rank + 1) * 64], decode(inputs["wk"])[:, rank * 64 : (rank + 1) * 64]
        )
        for rank in range(8)
    ]
    reduced = sum_partials(partials) if owner_rank is None else _binomial_reduce(partials, owner_rank)
    _, rope, _, output = postprocess(
        reduced, decode(inputs["gamma"]), inputs["sine"], inputs["cosine"], decode(inputs["ht"])
    )
    records = quantize_k(output)
    return dict(
        k_pipeline_partial=reduced[None],
        k_pipeline_rope=rope[None],
        k_pipeline_output=output[None],
        k_pipeline_records=records[None],
    )
