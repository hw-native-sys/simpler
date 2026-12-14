# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import latent, qw_outputs, sample


def make_inputs(case):
    inputs = sample(1)
    if case == "query_midpoints":
        from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import encode_fp8  # noqa: PLC0415

        # Two disjoint K32 groups generate each midpoint and its adjacent FP32 ULP.
        edges = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], "f4")
        values = np.r_[edges, edges, edges, [6.0, 0.0, -0.0], np.zeros(8)].astype("f4")
        base = np.tile(values, 4)
        adjustment = np.r_[
            np.zeros(7, "f4"),
            np.nextafter(edges, 0.0) - edges,
            np.nextafter(edges, np.float32(8)) - edges,
            np.zeros(11, "f4"),
        ]
        adjust = np.tile(adjustment, 4)
        inputs["qr"][:] = 0
        inputs["qr"][:, 0] = encode_fp8(np.ones(8, "f4"))
        inputs["qr"][:, 32] = inputs["qr"][:, 0]
        inputs["qs"][:] = 127
        inputs["cs"][:] = 0
        inputs["cs"][:, :, 0] = 1
        for head, (codes, scales) in enumerate(inputs["qweights"]):
            codes[:] = 0
            scales[:] = 127
            scale = 0 if head == 0 else (-1 if head % 2 else 1)
            codes[:, 0] = encode_fp8(scale * base)
            codes[:, 32] = encode_fp8(np.ldexp(scale * adjust, 25))
            scales[:, 1] = 102
    pooled, _ = latent(inputs)
    inputs["latent"] = pooled
    return inputs


def reference(inputs):
    return qw_outputs(inputs, "c1")
