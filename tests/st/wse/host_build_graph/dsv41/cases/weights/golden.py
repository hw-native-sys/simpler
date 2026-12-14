# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent expected bytes for real 80-core outputs."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import (
    bf16_bits,
    postprocess,
    project_partial,
    sum_partials,
)


def inputs():
    r = np.arange(256, dtype=np.float32).reshape(8, 32)
    return [(((-1 if rank % 2 else 1) * (rank + 1)) + (r % 17 - 8) / 32).astype("<f4") for rank in range(80)]


def projection_inputs():
    rng = np.random.default_rng(20261125)
    result = []
    for rank in range(80):
        x = bf16_bits(rng.integers(-4, 5, (8, 64)).astype(np.float32) / 8)
        w = bf16_bits(rng.integers(-4, 5, (64, 32)).astype(np.float32) / 8)
        result.append(dict(x=x, w=w))
    return result


def golden(mode, fixtures):
    partials = (project_partial(v["x"], v["w"]) for v in fixtures) if mode == "projection_pipeline" else fixtures
    return postprocess(sum_partials(partials))[None, ...]
