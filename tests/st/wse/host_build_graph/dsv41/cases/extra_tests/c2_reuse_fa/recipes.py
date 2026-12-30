# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay C2 reuse with the production mixed-quant sparse MLA operator."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import attention as reuse_mla
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import c2_main

from . import golden


def prepare(case):
    data = golden.logical_inputs(golden.make_inputs(case))
    return data, golden.logical_reference(data)


def attention(engine, inputs):
    indices = np.full((len(inputs["q"]), 512), -1, dtype="<i4")
    for token, row in enumerate(inputs["ids"]):
        indices[token, : len(row)] = row
    actual, _ = reuse_mla.execute(engine, dict(inputs, ids=indices))
    return actual["attention"]


def execute(engine, inputs):
    return dict(attention=attention(engine, inputs).reshape(16, 32, 512))


def measure(inputs, actual, expected):
    return dict(attention=tolerances.measure(actual["attention"], expected["attention"], tolerances.SPARSE_ATTENTION))


if __name__ == "__main__":
    raise SystemExit(c2_main("c2_reuse_fa", ("fixed_batch",), prepare, execute, measure))
