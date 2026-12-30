# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original single-token QA normalization and Indexer Q case."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.qa_norm.token0.golden import reference
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q.inputs import make_deployment_inputs
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import default_plan
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import make_q_inputs as q_inputs

INTERFACE_VERSION = 2
cases = ("token0",)
RESIDENT_CORES = 16


def make_inputs(case):
    if case not in cases:
        raise ValueError("unknown composition case: " + case)
    plan = default_plan(
        query_count=1,
        qr_width=1280,
        heads=1,
        qr_cores=tuple(range(10)),
        qb_cores=(10, 11),
        wk_cores=tuple(range(8)),
        k_token_owners=(0,),
        weights_owner=0,
        li_receivers=((12, 13),),
    )
    inputs = make_deployment_inputs(q_inputs("q_small", {"plan": plan.to_dict()}), RESIDENT_CORES)
    inputs["resident_cores"] = RESIDENT_CORES
    inputs["gather_kernel_id"] = 1
    inputs["producer_qa"] = np.full((8, 1280), 0x3F80, dtype="<u2")
    inputs["producer_gamma"] = inputs["qr"][0].copy()
    size = plan.exchanges()[0].source_bytes
    inputs["sources"][:, 64 : 64 + size] = 0xA5
    return inputs


def example(case, run, compare):
    inputs = make_inputs(case)
    actual = run(inputs)
    expected = reference(inputs)
    names = {name for _, name in expected}
    assert set(actual) == names
    for name in sorted(names):
        shape = (1, {"qb_input_payload": 1280, "qb_input_scale": 40}.get(name, -1))
        shards = [
            np.frombuffer(data, np.uint8).reshape(shape)
            for (_, tensor), data in sorted(expected.items())
            if tensor == name
        ]
        compare(actual[name], np.stack(shards), exact=True)
