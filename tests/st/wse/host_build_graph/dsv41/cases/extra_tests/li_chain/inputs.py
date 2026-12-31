# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic primary inputs for the device LI composition."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import bf16_bits
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import k_sylvester as sylvester
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q.inputs import make_deployment_inputs
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import default_plan
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import make_q_inputs as q_make_inputs


def make_inputs(case="li_chain"):
    if case not in ("li_chain", "li_chain_bound"):
        raise ValueError("unknown LI frontend case " + case)
    seed = 20261127
    rng = np.random.default_rng(seed)
    plan = default_plan(
        query_count=1,
        qr_width=1280,
        heads=32,
        qr_cores=tuple(range(10)),
        qb_cores=tuple(range(16, 48)),
        k_token_owners=(64,),
        li_receivers=((72, 73, 74),),
    )
    q_inputs = make_deployment_inputs(q_make_inputs("q_small", dict(plan=plan.to_dict(), seed=seed, quant_mode=0)), 80)
    weight_inputs = [
        dict(
            x=bf16_bits(rng.integers(-4, 5, (8, 64)).astype(np.float32) / 8),
            w=bf16_bits(rng.integers(-4, 5, (64, 32)).astype(np.float32) / 8),
        )
        for _ in range(80)
    ]
    angles = np.arange(8 * 64, dtype=np.float32).reshape(8, 64) * np.float32(0.037)
    k_inputs = dict(
        x=bf16_bits(rng.integers(-4, 5, (8, 512)).astype(np.float32) / 8),
        wk=bf16_bits(rng.integers(-4, 5, (128, 512)).astype(np.float32) / 8),
        gamma=bf16_bits(np.linspace(0.7, 1.3, 128, dtype=np.float32)),
        sine=np.sin(angles).astype(np.float32),
        cosine=np.cos(angles).astype(np.float32),
        ht=bf16_bits(sylvester().T.copy()),
        quant_mode=0,
    )
    return dict(q_inputs=q_inputs, weight_inputs=weight_inputs, k_inputs=k_inputs, seed=seed, case=case)
