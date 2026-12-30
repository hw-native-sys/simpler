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

import hashlib
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, rms_norm

RMS_NORM_EPS = 1e-20


def hf32(fn):
    # Quantize magnitudes on their binary exponent grid, independently of the
    # device packer's integer bit mask. All qualification weights are finite.
    step = np.exp2(np.maximum(np.frexp(fn)[1] - 1, -126).astype("f8") - 10)
    units = np.abs(fn) / step
    rounded = np.floor(units + 0.5)
    return np.copysign(rounded * step, fn).astype("<f4")


def hc_pre(x, pre, fn, scale, bias, *, norm_eps=1e-6, hc_eps=1e-6, cube_projection=False):
    """Return the BF16 pre-mix and FP32 coefficients from HcPreV2."""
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
    mean_square = np.mean(flat * flat, axis=1, keepdims=True)
    rstd = np.float32(1) / np.sqrt(mean_square + np.float32(norm_eps))
    mix *= rstd
    streams = x.shape[1]
    keys = (streams, 2 * streams)
    pre_logits, post_logits, comb_logits = np.split(mix, keys, axis=1)
    pre_bias, post_bias, comb_bias = np.split(bias, keys)
    y = bf16(np.sum(x * np.asarray(pre, dtype=np.float32)[:, :, None], axis=1))
    eps = np.float32(hc_eps)

    def sigmoid(values):
        return np.float32(1) / (np.float32(1) + np.exp(-values.astype(np.float64)).astype(np.float32))

    next_pre = sigmoid(pre_logits * scale[0] + pre_bias) + eps
    post = np.float32(2) * sigmoid(post_logits * scale[1] + post_bias)
    comb = (comb_logits * scale[2] + comb_bias).reshape(len(x), streams, streams)
    comb = np.exp((comb - comb.max(axis=-1, keepdims=True)).astype(np.float64)).astype(np.float32)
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


def hc_post(x, residual, coeff):
    """Map source stream i to destination j using comb[i, j]."""
    tokens, streams, _ = residual.shape
    post = coeff[:, streams : 2 * streams]
    comb = coeff[:, 2 * streams :].reshape(tokens, streams, streams)
    # Recipes' MhcPost starts with the sublayer output and uses one FP32
    # rounding per fused update of a residual stream.
    mixed = x[:, None, :] * post[..., None]
    for i in range(streams):
        mixed = (residual[:, i : i + 1].astype(np.float64) * comb[:, i, :, None] + mixed).astype(np.float32)
    return bf16(mixed)


def fixture(seed, pattern="normal"):
    rng = np.random.default_rng(seed)
    x = bf16(rng.standard_normal((8, 4, 5120), dtype=np.float32))
    pre = rng.uniform(0.125, 0.875, (8, 4)).astype("<f4")
    fn = rng.uniform(-0.015625, 0.015625, (24, 4, 5120)).astype("<f4")
    gamma = bf16(rng.uniform(0.75, 1.25, 5120))
    scales = np.array([0.8, 1.2, 1.0], dtype="<f4")
    bias = rng.uniform(-0.25, 0.25, 24).astype("<f4")
    weights = rng.integers(16, 110, (1280, 5120), dtype=np.uint8)
    weights |= rng.integers(0, 2, weights.shape, dtype=np.uint8) << 7
    wscale = rng.integers(116, 120, (1280, 160), dtype=np.uint8)
    if pattern == "zero":
        x.fill(0)
    elif pattern == "embedding":
        x = np.repeat(x[:, :1, :], 4, axis=1)
        pre.fill(0)
        pre[:, 0] = 1
    elif pattern == "remote_impulse":
        keep = x[:, :, 19 * 160 : 20 * 160].copy()
        x.fill(0)
        x[:, :, 19 * 160 : 20 * 160] = keep
        pre = np.eye(4, dtype="<f4")[np.arange(8) % 4]
    elif pattern == "cancellation":
        x[:, 1] = -x[:, 0]
        x[:, 3] = -x[:, 2]
        pre.fill(0.5)
        x[:, 3, ::160] += np.float32(2**-7)
        x = bf16(x)
    elif pattern != "normal":
        raise ValueError("invalid hc input pattern")
    return x, pre, fn, gamma, scales, bias, weights, wscale


def ffn_inputs(seed, tie_case=False):
    rng = np.random.default_rng(seed + 103)
    att = bf16(rng.normal(0, 0.5, (8, 5120)))
    post = rng.uniform(0.1, 1.7, (8, 4)).astype("<f4")
    comb = rng.uniform(0.1, 1, (8, 4, 4)).astype("<f4")
    comb /= comb.sum(axis=1, keepdims=True)
    gate = bf16(rng.uniform(-0.015625, 0.015625, (384, 5120)))
    bias = rng.uniform(-0.3, 0.3, 384).astype("<f4")
    if tie_case:
        gate[4:12] = gate[4].copy()
        bias.fill(-10)
        bias[:4] = 10
        bias[4:12] = 0
    return att, post, comb, gate, bias


def qr_fixture(seed, capture=None):
    if capture:

        def read(name, shape):
            raw = Path(capture[name]["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != capture[name]["sha256"]:
                raise ValueError(f"changed D85 boundary: {name}")
            return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)

        return read("gamma", (1280,)), read("qa", (8, 1280))
    rng = np.random.default_rng(seed + 1)
    return bf16(rng.uniform(0.75, 1.25, 1280)), bf16(rng.normal(size=(8, 1280)))
