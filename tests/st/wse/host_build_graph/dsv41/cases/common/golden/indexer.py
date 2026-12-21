# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic indexer operands shared by deployment and the independent reference."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16


def operands(seed):
    rng = np.random.default_rng(seed)
    x = bf16(rng.normal(size=(8, 5120)))
    qr = bf16(rng.normal(size=(8, 1280)))
    ww = bf16(rng.uniform(-0.02, 0.02, (32, 5120)))
    wk = bf16(rng.uniform(-0.02, 0.02, (512, 5120)))
    wg = bf16(rng.uniform(-0.02, 0.02, (512, 5120)))
    gamma = bf16(rng.uniform(0.75, 1.25, 512))
    old = rng.normal(size=(2, 512)).astype("<f4")
    angle = rng.uniform(-2, 2, (8, 32))
    cs = bf16(np.stack((np.cos(angle), np.sin(angle)), axis=-1))
    return x, qr, ww, wk, wg, gamma, old, cs


def qweights(seed, rank):
    rng = np.random.default_rng([seed, 12, rank])
    w = rng.integers(20, 105, (128, 1280), dtype="u1")
    w |= rng.integers(0, 2, w.shape, dtype="u1") << 7
    return w, rng.integers(116, 121, (128, 40), dtype="u1")


def stage_inputs(seed, ratio, start):
    """One logical projection and paged history shared by the deployment and oracle."""
    from .index_history import fixture  # noqa: PLC0415 -- preserve source-deferred reference imports
    from .quant import quantize  # noqa: PLC0415 -- preserve source-deferred reference imports

    data = operands(seed)
    qr, qs = quantize(data[1], "ocp_e4m3")
    return dict(
        operands=data,
        qr=qr,
        qs=qs,
        qweights=[qweights(seed, h) for h in range(32)],
        history=fixture(seed, ratio, start),
    )
