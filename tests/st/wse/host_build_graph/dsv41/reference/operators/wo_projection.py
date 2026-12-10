# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.attention import grouped_wo
from tests.st.wse.host_build_graph.dsv41.reference.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16, mx_decode
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize


def make_inputs(case):
    root = generated("wo")
    rng = np.random.default_rng(4197)
    codes, scales = quantize(bf16(rng.normal(size=(8, 64, 512))), "ocp_e4m3")
    if case == "native_grouped_projection":
        codes = np.fromfile(root / "D99/x.bin", "u1").reshape(8, 64, 512)
        scales = np.fromfile(root / "D99/x_scale.bin", "u1").reshape(8, 64, 16)

    def file(name, shape):
        return np.memmap(root / name, mode="r", dtype="u1", shape=shape)

    return dict(
        codes=codes,
        scales=scales,
        wa=file("D99/w_nz.bin", (8, 32, 4096, 32)),
        sa=file("D99/w_scale.bin", (8, 64, 1024, 2)),
        wb=file("D102/w_nz.bin", (160, 8192, 32)),
        sb=file("D102/w_scale.bin", (128, 5120, 2)),
    )


def reference(inputs, *, state=None):
    x = mx_decode(inputs["codes"], inputs["scales"]).reshape(8, 8, 4096)
    value, _ = grouped_wo(x, inputs["wa"], inputs["sa"], inputs["wb"], inputs["sb"], widths=(128,) * 8, state=state)
    return dict(attention_out=value.reshape(8, 80, 64).transpose(1, 0, 2))
