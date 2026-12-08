# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Deterministic mhc operands shared by deployment and the independent reference."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16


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
        import hashlib  # noqa: PLC0415 - preserve original lazy dependencies
        from pathlib import Path  # noqa: PLC0415 - preserve original lazy dependencies

        def read(name, shape):
            raw = Path(capture[name]["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != capture[name]["sha256"]:
                raise ValueError(f"changed D85 boundary: {name}")
            return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)

        return read("gamma", (1280,)), read("qa", (8, 1280))
    rng = np.random.default_rng(seed + 1)
    return bf16(rng.uniform(0.75, 1.25, 1280)), bf16(rng.normal(size=(8, 1280)))
