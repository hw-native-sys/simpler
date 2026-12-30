# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for hc_qa."""

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import fixture

HC_PRE_RMS_EPS = 1e-20
STANDALONE_RMS_EPS = 1e-6
HC_EPS = 1e-6


def make_inputs(case):
    operands = fixture(41080)
    if case == "boundary":
        x, pre, _, gamma, *_ = operands
        x[:3] = 0
        pre[:3] = [1, 0, 0, 0]
        # Unit Y exposes the Gamma values at the MX rounding and scale boundaries.
        x[1, 0] = 1
        groups = gamma.reshape(-1, 32)
        groups[0, :] = 0
        groups[0, :2] = [2.0**-122, -(2.0**-122)]
        groups[1, :6] = [1, 1.0625, 1.1875, -1.0625, -1.1875, -0.0]
        groups[2, :5] = [1.9921875, 0.5, -0.5, 0.00048828125, -0.00048828125]
        groups[3, :3] = [2, 1.9921875, -2]
        # Different magnitudes in the first and last shard test the global denominator.
        x[2, 0, 4] = 1
        x[2, 0, -1] = 128
    return operands, case
