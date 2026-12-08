# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.cann_hc import ffn_reference
from tests.st.wse.host_build_graph.dsv41.reference.generated_inputs import generated


def make_inputs(case):
    root = generated("hc")
    pre, post = root / "ffn-hc-950", root / "mhc-post-a3"
    coeff = np.concatenate(
        [np.fromfile(f, "<f4").reshape(8, -1) for f in (pre / "pre_mix.bin", post / "post.bin", post / "comb.bin")],
        axis=1,
    )
    return dict(
        native_root=str(root),
        attention=np.fromfile(post / "att.bin", "<u2").reshape(8, 5120),
        residual=np.fromfile(post / "x.bin", "<u2").reshape(8, 4, 5120),
        coeff=coeff,
    )


def reference(inputs):
    coeff = inputs["coeff"]
    x = (inputs["residual"].astype("<u4") << 16).view("<f4")
    att = (inputs["attention"].astype("<u4") << 16).view("<f4")
    z, ref = ffn_reference(x, att, coeff, inputs["native_root"])
    return dict(
        post_z=z.reshape(32, 80, 64).transpose(1, 0, 2),
        xffn=ref["norm"].reshape(8, 80, 64).transpose(1, 0, 2),
        ffn_coeff=np.broadcast_to(ref["coefficients"], (80, 8, 24)),
    )
