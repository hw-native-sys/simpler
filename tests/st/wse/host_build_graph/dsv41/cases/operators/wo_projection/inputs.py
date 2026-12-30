# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone wo_projection samples."""

import numpy as np

from ...common.golden.attention import wo_capture
from ...common.golden.backbone import generated
from ...common.golden.numerics import bf16, quantize


def make_inputs(case):
    root = generated("wo")
    rng = np.random.default_rng(4197)
    codes, scales = quantize(bf16(rng.normal(size=(8, 64, 512))), "ocp_e4m3")
    if case == "native_grouped_projection":
        codes = np.fromfile(root / "D99/x.bin", "u1").reshape(8, 64, 512)
        scales = np.fromfile(root / "D99/x_scale.bin", "u1").reshape(8, 64, 16)

    return dict(codes=codes, scales=scales, **wo_capture(root))


cases = ("fixed_batch", "native_grouped_projection")
