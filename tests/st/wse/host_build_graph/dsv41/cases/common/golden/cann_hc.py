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

from pathlib import Path

import numpy as np

from .attention import read_bf16
from .numerics import bf16, rms_norm

RMS_NORM_EPS = 1e-20


def hf32(fn):
    # Quantize magnitudes on their binary exponent grid, independently of the
    # device packer's integer bit mask. All qualification weights are finite.
    step = np.exp2(np.maximum(np.frexp(fn)[1] - 1, -126).astype("f8") - 10)
    units = np.abs(fn) / step
    rounded = np.floor(units + 0.5)
    return np.copysign(rounded * step, fn).astype("<f4")


def hc_pre(x, pre, fn, scale, bias, *, norm_eps=1e-6, hc_eps=1e-6):
    """Return the BF16 pre-mix and FP32 coefficients from HcPreV2."""
    flat = bf16(x).reshape(len(x), -1)
    weight = hf32(fn).reshape(len(fn), -1)
    # Accumulate the long dot without host FP32 BLAS reduction-order error.
    # The mHC coefficient epilogue still consumes one FP32 projection result.
    mix = (flat.astype(np.float64) @ weight.astype(np.float64).T).astype(np.float32)
    mean_square = np.mean(flat * flat, axis=1, keepdims=True)
    rstd = np.float32(1) / np.sqrt(mean_square + np.float32(norm_eps))
    mix *= rstd
    streams = x.shape[1]
    keys = (streams, 2 * streams)
    pre_logits, post_logits, comb_logits = np.split(mix, keys, axis=1)
    pre_bias, post_bias, comb_bias = np.split(bias, keys)
    y = bf16(np.sum(x * np.asarray(pre, dtype=np.float32)[:, :, None], axis=1))
    eps = np.float32(hc_eps)

    def exp(values):
        # FP32 SIMD exp varies across hosts. Round once before the FP32
        # sigmoid and Sinkhorn updates so MXFP8 inputs stay reproducible.
        return np.exp(values.astype(np.float64)).astype(np.float32)

    def sigmoid(values):
        return np.float32(1) / (np.float32(1) + exp(-values))

    next_pre = sigmoid(pre_logits * scale[0] + pre_bias) + eps
    post = np.float32(2) * sigmoid(post_logits * scale[1] + post_bias)
    comb = (comb_logits * scale[2] + comb_bias).reshape(len(x), streams, streams)
    comb = exp(comb - comb.max(axis=-1, keepdims=True))
    comb = comb / comb.sum(axis=-1, keepdims=True) + eps
    comb /= comb.sum(axis=-2, keepdims=True) + eps
    for _ in range(19):
        comb /= comb.sum(axis=-1, keepdims=True) + eps
        comb /= comb.sum(axis=-2, keepdims=True) + eps
    coeff = np.concatenate((next_pre, post, comb.reshape(len(x), -1)), axis=1)
    return dict(y=y, coefficients=coeff)


def hc_pre_rms(x, pre, fn, gamma, scale, bias, *, norm_eps=1e-6, hc_eps=1e-6):
    """Pinned HcPreV2 followed by the layer's existing RMSNorm reference."""
    result = hc_pre(x, pre, fn, scale, bias, norm_eps=norm_eps, hc_eps=hc_eps)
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


def ffn_reference(x, attention, coeff, root, *, norm_eps, hc_eps):
    z = hc_post(attention, x, coeff, fused_updates=True)
    pre = Path(root) / "ffn-hc-950"
    reference = hc_pre_rms(
        z,
        coeff[:, :4],
        np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120),
        read_bf16(Path(root) / "norm-a3-D105/gamma.bin", 5120),
        np.fromfile(pre / "scales.bin", "<f4"),
        np.fromfile(pre / "base.bin", "<f4"),
        norm_eps=norm_eps,
        hc_eps=hc_eps,
    )
    return z, reference
