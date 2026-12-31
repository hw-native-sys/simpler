# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Seeded Q inputs and independent expected bytes for the example."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    q_bf16 as bf16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    q_sylvester as sylvester,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    quant_fp8,
    unbf16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import quantize


def projection_inputs(inputs, rng):
    plan = inputs["plan"]
    q, k, n = plan.query_count, plan.qr_width, plan.q_width
    qr = bf16(rng.integers(-4, 5, (q, k)).astype(np.float32))
    # The standalone fixture supplies prequantized projection inputs.
    wp = np.zeros((n, k), np.uint8)
    ws = np.full((n, k // 32), 127, np.uint8)
    if inputs["mode"]:
        # Bound reference scratch memory: E4M3 nearest-level search per N64.
        for b in range(0, n, 64):
            w = rng.integers(-2, 3, (64, k)).astype(np.float32)
            pp, ss = quant_fp8(w, zero_scale=1.0)
            wp[b : b + 64] = pp
            ws[b : b + 64] = ss.reshape(64, k // 32)
    # Every position uses exactly representable, explicit trigonometric fixtures.
    sine = np.zeros((64, 64), np.float32)
    cosine = np.zeros((64, 64), np.float32)
    sine[:8] = 0.5
    cosine[:8] = 0.75
    sine[8, 0] = 0.125  # declared fixture Hadamard normalization, not model default
    h = sylvester(128)
    h = h[:, np.roll(np.arange(128), 7)] * np.where(np.arange(128) % 3 == 0, -1, 1)[None, :]
    return dict(qr=qr, weight_payload=wp, weight_scales=ws, sine=sine, cosine=cosine, hadamard_transpose=bf16(h.T))


def make_deployment_inputs(inputs, cores):
    from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import GUARD  # noqa: PLC0415

    p = inputs["plan"]
    p.validate()
    q, k = p.query_count, p.qr_width
    exchanges = p.exchanges()
    # One execution group keeps ranks stable across sequential stage reuse.
    max_bytes = max(max(e.source_bytes, e.destination_bytes) for e in exchanges)
    stride = ((max(max_bytes, 64 * k + 64 * k // 32, q * 64 * 128 * 2) + 128 + 511) // 512) * 512
    rng = np.random.default_rng(inputs["seed"])
    sources = np.full((cores, 4 * stride), GUARD, np.uint8)
    projection = projection_inputs(inputs, rng)
    qr_p, qr_s = quantize(unbf16(projection["qr"]), "ocp_e4m3")
    for phase, exchange in enumerate(exchanges):
        start = phase * stride + 64
        for core in range(cores):
            sources[core, start : start + exchange.source_bytes] = rng.integers(
                0, 256, exchange.source_bytes, dtype=np.uint8
            )
        if inputs["mode"] and phase in (0, 1):
            sources[:, start : start + exchange.source_bytes] = 0
        if inputs["mode"] and phase == 0:
            flat = np.concatenate((qr_p.reshape(-1), qr_s.reshape(-1)))
            for t in p.qr_tasks:
                for r in range(*t.rows):
                    b, en = t.channels
                    sources[t.core, start + r * k + b : start + r * k + en] = qr_p[r, b:en]
                    off = q * k + r * (k // 32) + b // 32
                    count = (en - b) // 32
                    sources[t.core, start + off : start + off + count] = flat[off : off + count]
    return dict(inputs, **projection, phase_stride=stride, sources=sources)


cases = ("routes_small", "routes_default", "q_small")
