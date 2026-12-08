# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU adaptation of CANN _hc_post_cpu and _hc_pre_v2 (commit 2239704f).

The existing hc_results computes the same sigmoid, 20 Sinkhorn iterations,
pre-mix reduction and RMS norm. CANN truncates fn before the projection.
The WSE TileOp weight contract uses nearest HF32, with ties away from zero.
"""

from pathlib import Path

import numpy as np

from .attention import read_bf16
from .mix import hc_results
from .numerics import bf16


def hf32(fn, *, upstream):
    # Quantize magnitudes on their binary exponent grid, independently of the
    # device packer's integer bit mask. All qualification weights are finite.
    step = np.exp2(np.maximum(np.frexp(fn)[1] - 1, -126).astype("f8") - 10)
    units = np.abs(fn) / step
    rounded = np.floor(units if upstream else units + 0.5)
    return np.copysign(rounded * step, fn).astype("<f4")


def ffn_reference(x, attention, coeff, root, *, upstream=False):
    combination = coeff[:, 8:].reshape(8, 4, 4)
    mixed = np.sum(x[:, :, None, :] * combination[..., None], axis=1)
    z = bf16(mixed + attention[:, None, :] * coeff[:, 4:8, None])
    pre = Path(root) / "ffn-hc-950"
    fn = np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120)
    effective = hf32(fn, upstream=upstream)
    reference = hc_results(
        z,
        coeff[:, :4],
        effective,
        read_bf16(Path(root) / "norm-a3-D105/gamma.bin", 5120),
        np.fromfile(pre / "scales.bin", "<f4"),
        np.fromfile(pre / "base.bin", "<f4"),
        hf32=False,
    )
    return z, reference
