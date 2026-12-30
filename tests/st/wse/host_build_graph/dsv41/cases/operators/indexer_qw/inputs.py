# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import midpoint_row
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import encode_fp8


def make_inputs(case):
    inputs = sample(1)
    if case == "query_midpoints":
        inputs["observe_rope"] = True
        target = midpoint_row()
        base = target.copy()
        base[7:21] = np.tile(target[:7], 2)
        adjustment = target - base
        inputs["qr"][:] = 0
        inputs["qr"][:, 0] = inputs["qr"][:, 32] = encode_fp8(np.ones(8, "f4"))
        inputs["qs"][:] = 127
        inputs["cs"][:] = 0
        inputs["cs"][:, :, 0] = 1
        for head, (codes, scales) in enumerate(inputs["qweights"]):
            codes[:] = 0
            scales[:] = 127
            sign = 0 if head == 0 else (-1 if head % 2 == 0 else 1)
            codes[:, 0] = encode_fp8(sign * np.tile(base, 4))
            # This second FP8 dot term moves the result by one BF16 ULP.
            codes[:, 32] = encode_fp8(np.ldexp(sign * np.tile(adjustment, 4), 8))
            scales[:, 1] = 119
    return inputs
