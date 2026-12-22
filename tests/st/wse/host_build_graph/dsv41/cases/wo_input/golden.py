# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference for inverse RoPE and the MX32 input to WO-A."""

import numpy as np

from ..common.golden.attention import rotate
from ..common.golden.generated_inputs import generated
from ..common.golden.numerics import bf16
from ..common.golden.quant import quantize
from ..common.inputs import Tensor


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


def logical_inputs(inputs):
    rotation = inputs["rotation"].data
    return dict(fa=inputs["attention"].data.reshape(8, 64, 512), cos=rotation[..., 0], sin=-rotation[..., 1])


def rotated(fa, cos, sin):
    """BF16 values after the inverse rotation of the last 64 channels of each head."""
    return rotate(fa, bf16(cos), bf16(sin))


def finite_groups(values):
    """Mask of the MX32 groups whose 32 values are all finite, shape (..., groups)."""
    return np.isfinite(values.reshape(*values.shape[:-1], -1, 32)).all(axis=-1)


def compute(fa, cos, sin):
    """Return logical FP8 bytes and E8M0 scales after inverse RoPE and MX32."""
    values = rotated(fa, cos, sin)
    groups = values.reshape(*values.shape[:-1], -1, 32)
    finite = np.isfinite(groups).all(axis=-1, keepdims=True)
    codes, scales = quantize(np.where(finite, groups, 0), "ocp_e4m3")
    codes = np.where(finite, codes, np.uint8(0x7F)).reshape(values.shape)
    scales = np.where(finite, scales, np.uint8(0xFF)).reshape(*values.shape[:-1], -1)
    return codes, scales


def reference(inputs):
    """Adapt logical FP8 and scale tensors to the WSE replicated output views."""
    codes, scales = compute(**logical_inputs(inputs))

    def gathered(x):
        by_group = x.reshape(8, 8, 8, -1).transpose(1, 0, 2, 3).reshape(8, 8, -1)
        return np.repeat(by_group, 8, axis=0)

    return dict(codes=gathered(codes), scales=gathered(scales))
