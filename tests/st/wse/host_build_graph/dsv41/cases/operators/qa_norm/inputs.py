# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent CPU reference and logical comparisons for qa_norm."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import qr_fixture
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16

CASES = ("fixed_batch", "random", "boundary")


def regression_inputs(case):
    if case == "boundary":
        # Unit QA makes QR equal to Gamma, exposing the MX32 conversion boundaries.
        groups = np.zeros((40, 32), dtype="<f4")
        groups[1::4, :6] = [1, 1.0625, 1.1875, -1.0625, -1.1875, -0.0]  # ties
        groups[2::4, :5] = [1.9921875, 0.5, -0.5, 0.00048828125, -0.00048828125]  # clipping
        groups[3::4, :5] = [2, 1.9921875, -2, 2.0**-124, -(2.0**-124)]  # scale step and underflow
        groups[0, :2] = [2.0**-122, -(2.0**-122)]  # zero E8M0 scale for a nonzero peak
        return np.ones((8, 1280), dtype="<f4"), bf16(groups.ravel())

    rng = np.random.default_rng(41)
    qa = rng.normal(size=(8, 1280)).astype("<f4")
    gamma = rng.uniform(-2, 2, size=1280).astype("<f4")
    qa[0, -1] = 128
    qa[3] = 0
    return bf16(qa), bf16(gamma)


def make_inputs(case):
    if case not in CASES:
        raise ValueError(f"unknown qa_norm case: {case}")
    if case == "fixed_batch":
        gamma, qa = qr_fixture(41080)
        qa = np.where(qa < 0, -1.0, 1.0).astype("f4") * np.exp2(np.arange(8, dtype="f4")[:, None] - 4)
    else:
        qa, gamma = regression_inputs(case)
    return dict(qa=qa, gamma=gamma)
