# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU adaptation of CANN _hc_post_cpu and _hc_pre_v2 (commit 2239704f).

Project with the WSE TileOp weight encoding, which rounds to nearest HF32
with ties away from zero.
"""

import numpy as np

from .numerics import bf16, rms_norm

RMS_NORM_EPS = 1e-20


def hf32(fn):
    # Quantize magnitudes on their binary exponent grid, independently of the
    # device packer's integer bit mask. All qualification weights are finite.
    step = np.exp2(np.maximum(np.frexp(fn)[1] - 1, -126).astype("f8") - 10)
    units = np.abs(fn) / step
    rounded = np.floor(units + 0.5)
    return np.copysign(rounded * step, fn).astype("<f4")


def _hc_pre(x, pre, fn, scale, bias, *, norm_eps, hc_eps, reciprocal_rms, cube_projection=False):
    flat = bf16(x).reshape(len(x), -1)
    weight = hf32(fn).reshape(len(fn), -1)
    if cube_projection:
        # Model the A5 reduction in K16 fragments. Rounding only once after
        # the full projection can change the next layer's MXFP8 input codes.
        lhs = flat.reshape(len(flat), -1, 16)
        rhs = weight.reshape(len(weight), -1, 16)
        fragments = np.einsum("ilk,jlk->lij", lhs, rhs, dtype=np.float64)
        mix = np.add.accumulate(fragments.astype(np.float32), axis=0)[-1]
    else:
        mix = (flat.astype(np.float64) @ weight.astype(np.float64).T).astype(np.float32)
    rms = np.sqrt(np.mean(flat * flat, axis=1, keepdims=True) + np.float32(norm_eps))
    if reciprocal_rms:
        mix *= np.float32(1) / rms
    else:
        mix /= rms
    streams = x.shape[1]
    keys = (streams, 2 * streams)
    pre_logits, post_logits, comb_logits = np.split(mix, keys, axis=1)
    pre_bias, post_bias, comb_bias = np.split(bias, keys)
    y = bf16(np.sum(x * np.asarray(pre, dtype=np.float32)[:, :, None], axis=1))
    eps = np.float32(hc_eps)

    def sigmoid(values):
        return np.float32(1) / (np.float32(1) + np.exp(-values))

    next_pre = sigmoid(pre_logits * scale[0] + pre_bias) + eps
    post = np.float32(2) * sigmoid(post_logits * scale[1] + post_bias)
    comb = (comb_logits * scale[2] + comb_bias).reshape(len(x), streams, streams)
    comb = np.exp(comb - comb.max(axis=-1, keepdims=True))
    comb = comb / comb.sum(axis=-1, keepdims=True) + eps
    comb /= comb.sum(axis=-2, keepdims=True) + eps
    for _ in range(19):
        comb /= comb.sum(axis=-1, keepdims=True) + eps
        comb /= comb.sum(axis=-2, keepdims=True) + eps
    coeff = np.concatenate((next_pre, post, comb.reshape(len(x), -1)), axis=1)
    return dict(y=y, coefficients=coeff)


def hc_pre(x, pre, fn, scale, bias, *, norm_eps=1e-6, hc_eps=1e-6, cube_projection=False):
    """Return the BF16 pre-mix and FP32 coefficients from Recipes HcPreV2."""
    return _hc_pre(
        x, pre, fn, scale, bias, norm_eps=norm_eps, hc_eps=hc_eps, reciprocal_rms=True, cube_projection=cube_projection
    )


def hc_pre_rms(x, pre, fn, gamma, scale, bias, *, norm_eps=1e-6, hc_eps=1e-6):
    """Pinned HcPreV2 followed by the layer's RMSNorm."""
    result = _hc_pre(x, pre, fn, scale, bias, norm_eps=norm_eps, hc_eps=hc_eps, reciprocal_rms=False)
    return dict(result, norm=rms_norm(result["y"], gamma, norm_eps))


def recipes_rms_norm(x, gamma, eps=1e-6):
    """Reference for Recipes' standalone npu_rms_norm on BF16 activations."""
    x = bf16(x)
    squares = np.square(x, dtype=np.float64)
    mean_square = squares.mean(axis=-1, keepdims=True)
    rstd = (1.0 / np.sqrt(mean_square + np.float32(eps))).astype(np.float32)
    return bf16((x * rstd) * gamma)


def hc_post(x, residual, coeff, *, fused_updates=False):
    """Map source stream i to destination j using comb[i, j]."""
    tokens, streams, _ = residual.shape
    post = coeff[:, streams : 2 * streams]
    comb = coeff[:, 2 * streams :].reshape(tokens, streams, streams)
    if fused_updates:
        # Recipes starts with the sublayer output and rounds once per residual update.
        mixed = x[:, None, :] * post[..., None]
        for i in range(streams):
            mixed = (residual[:, i : i + 1].astype(np.float64) * comb[:, i, :, None] + mixed).astype(np.float32)
        return bf16(mixed)
    mixed = np.sum(residual[:, :, None, :] * comb[..., None], axis=1)
    return bf16(mixed + x[:, None, :] * post[..., None])
