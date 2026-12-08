# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.attention import rotate
from tests.st.wse.host_build_graph.dsv41.reference.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16_bytes
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize
from tests.st.wse.host_build_graph.dsv41.reference.values import Tensor


def make_inputs(case):
    root = generated("wo")
    rng = np.random.default_rng(4196)
    values = rng.normal(size=(8, 64, 512))
    values[0, 0, :32] = 0
    values[7, 63, 32] = np.nan
    values[7, 63, 64] = np.inf
    bits = np.frombuffer(bf16_bytes(values), "<u2").reshape(8, 64, 512)
    return dict(fa=Tensor(("token", "head", "feature"), bits, "bf16"), capture_root=str(root))


def reference(inputs):
    root = Path(inputs["capture_root"]) / "D96"
    cos, sin = [np.fromfile(root / (name + ".bin"), "<f4").reshape(8, 64)[:, ::2] for name in ("cos", "sin")]
    values = (inputs["fa"].data.astype("<u4") << 16).view("<f4")
    groups = rotate(values, cos, sin).reshape(8, 64, 16, 32)
    finite = np.isfinite(groups).all(axis=-1, keepdims=True)
    q, s = quantize(np.where(finite, groups, 0), "ocp_e4m3")
    q = np.where(finite, q, np.uint8(0x7F)).reshape(values.shape)
    s = np.where(finite, s, np.uint8(255)).reshape(8, 64, 16)

    def gathered(x):
        by_group = x.reshape(8, 8, 8, -1).transpose(1, 0, 2, 3).reshape(8, 8, -1)
        return np.repeat(by_group, 8, axis=0)

    return dict(codes=gathered(q), scales=gathered(s))
