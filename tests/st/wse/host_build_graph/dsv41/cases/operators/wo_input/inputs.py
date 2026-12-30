# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone wo_input samples."""

import numpy as np

from ...common.golden.backbone import generated
from ...common.golden.numerics import bf16
from ...common.test_support.inputs import Tensor


def make_inputs(case):
    if case != "fixed_batch":
        raise ValueError(f"unknown wo_input case: {case}")
    rng = np.random.default_rng(4196)
    values = rng.normal(size=(8, 64, 512))
    values[0, 0, :32] = 0
    values[7, 63, 32] = np.nan
    values[7, 63, 64] = np.inf

    # D96 stores inverse sine. The device consumes forward coefficients.
    rope = generated("wo") / "D96"
    cosine, inverse_sine = (np.fromfile(rope / f"{name}.bin", "<f4").reshape(8, 64)[:, ::2] for name in ("cos", "sin"))
    rotation = bf16(np.stack((cosine, -inverse_sine), axis=-1))

    # Token 0 alternates quarter turns and identity across adjacent channel pairs.
    rotation[0, ::2] = (0, 1)
    rotation[0, 1::2] = (1, 0)
    pair_values = np.arange(32) % 4
    values[0, 0, 447] = -7
    values[0, 0, 448::2] = 1 + pair_values
    values[0, 0, 449::2] = 2 + pair_values
    values[0, 0, 480:] *= 16
    values[0, 0, 480:482] = (17, 19)  # MX32 nearest-even midpoints.

    return dict(
        attention=Tensor(("token", "half", "head", "dim"), bf16(values).reshape(8, 2, 32, 512), "bf16"),
        rotation=Tensor(("token", "pair", "component"), rotation, "fp32"),
    )
