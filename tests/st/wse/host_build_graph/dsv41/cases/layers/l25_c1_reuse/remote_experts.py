# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""kt-kernel MXFP4 expert arithmetic for the DSv4.1 remote (CPU-side) experts.

kt-kernel keeps activations BF16-valued and only quantizes the weights: every product is exact in FP32,
and a result is rounded to BF16 at kt's three storage points only -- the gate/up GEMM outputs, the SwiGLU
output and the down output. Weight layout is the checkpoint layout: packed E2M1 nibbles (low nibble first)
[N, K/2] with one E8M0 scale per 32 K elements [N, K/32].
"""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import weights as fixture_weights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import F4, bf16, pack_fp4

SWIGLU_LIMIT = 10.0


def unpack_fp4(packed):
    packed = np.asarray(packed).view(np.uint8)
    codes = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    codes[..., 0::2] = packed & 0x0F
    codes[..., 1::2] = (packed >> 4) & 0x0F
    return codes


def dequant_fp4(packed, scales):
    """[N, K/2] nibbles + [N, K/32] E8M0 -> exact FP32 [N, K]."""
    codes = unpack_fp4(packed)
    power = np.exp2(np.asarray(scales, dtype=np.int32) - 127).astype(np.float32)
    grouped = F4[codes].reshape(*codes.shape[:-1], -1, 32) * power[..., None]
    return grouped.reshape(codes.shape).astype(np.float32)


def silu(gate):
    with np.errstate(over="ignore"):
        return gate / (1 + np.exp(-gate))


def expert_rows(x, w1, s1, w3, s3, w2, s2, limit=SWIGLU_LIMIT):
    """Rows of one expert for BF16-valued activations x [R, K] held in an FP32 container."""
    gate, up = bf16(x @ dequant_fp4(w1, s1).T), bf16(x @ dequant_fp4(w3, s3).T)

    gate, up = np.minimum(gate, limit), np.clip(up, -limit, limit)
    hidden = bf16(silu(gate) * up)
    return bf16(hidden @ dequant_fp4(w2, s2).T)


def checkpoint_weights(seed, expert):
    """FP4 weights in the existing fixture layout, keyed by remote expert ID."""
    down_widths = np.diff(16 * (320 * np.arange(37) // 36))
    projections = {}
    for part, name in enumerate(("w1", "w3", "w2")):
        widths = down_widths if part == 2 else [64] * 36
        k = 2304 if part == 2 else 5120

        # Slot 3 in the WSE fixture denotes shared FP8. Use the routed FP4
        # generator and place the remote expert ID in the seed instead.
        blocks = [fixture_weights(seed + expert, 0, rank, part, int(width), k) for rank, width in enumerate(widths)]
        codes = np.concatenate([q for q, _ in blocks])
        scales = np.concatenate([s for _, s in blocks])
        packed = np.frombuffer(pack_fp4(codes), "u1").reshape(len(codes), k // 2)
        projections[name] = packed, scales
    return projections


def remote_contribution(x, expert_ids, weights, seed):
    """BF16 sum of weighted kt-kernel-style expert rows for IDs outside local slots 0–2."""
    out = np.zeros_like(x)
    for expert in np.unique(expert_ids):
        if expert < 3:
            continue

        tokens, positions = np.nonzero(expert_ids == expert)
        projections = checkpoint_weights(seed, int(expert))
        rows = expert_rows(x[tokens], *projections["w1"], *projections["w3"], *projections["w2"])
        np.add.at(out, tokens, weights[tokens, positions, None] * rows)
    return bf16(out)
