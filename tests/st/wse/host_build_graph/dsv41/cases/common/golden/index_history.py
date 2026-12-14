# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Persistent split and combined index caches with independently permuted physical pages."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16


def fixture(seed, ratio, start):
    rng = np.random.default_rng([seed, 20, ratio])
    rows = (start + 8) // ratio
    pages = max(1, (rows + 127) // 128)
    split = rng.permutation(pages).astype("<u4")
    combined = rng.permutation(pages).astype("<u4")
    wk = bf16(rng.uniform(-0.035, 0.035, (128, 512)))
    gamma = bf16(rng.uniform(0.75, 1.25, 128))
    angle = rng.uniform(-2, 2, (8, 32))
    cs = bf16(np.stack((np.cos(angle), np.sin(angle)), axis=-1))
    hist = rng.integers(0, 256, (start // ratio, 64), dtype="u1")
    hs = rng.integers(122, 128, (len(hist), 4), dtype="u1")
    return split, combined, wk, gamma, cs, hist, hs
