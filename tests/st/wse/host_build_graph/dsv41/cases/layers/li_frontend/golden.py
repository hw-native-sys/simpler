# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical LI-chain inputs and independent numerical stage references.

Only the caller-owned history and projection inputs enter the device.  Fresh
Q/K records, projected weights, scores and selections are reference outputs.
The seeded QR fixture represents an already quantized upstream PR12 output.
"""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.k_reference import (
    decode,
    quantize_k,
    wk_partial,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.k_reference import postprocess as k_postprocess
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.q_reference import bf16, decode_fp8, records, unbf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import (
    bf16_bits,
    project_partial,
    sum_partials,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import postprocess as weights_postprocess


def _q_reference(inputs):
    """Read the actual prequantized QR sources, not regenerated fixture values."""
    p = inputs["plan"]
    q, k, n = p.query_count, p.qr_width, p.q_width  # noqa: F841
    payload = np.zeros((q, k), np.uint8)
    scales = np.full((q, k // 32), 127, np.uint8)
    for task in p.qr_tasks:
        for row in range(*task.rows):
            b, e = task.channels
            payload[row, b:e] = inputs["sources"][task.core, 64 + row * k + b : 64 + row * k + e]
            off = 64 + q * k + row * (k // 32) + b // 32
            scales[row, b // 32 : e // 32] = inputs["sources"][task.core, off : off + (e - b) // 32]
    projection = (decode_fp8(payload, scales) @ decode_fp8(inputs["weight_payload"], inputs["weight_scales"]).T).astype(
        np.float32
    )
    rope = projection.copy()
    sine, cosine = inputs["sine"][:q], inputs["cosine"][:q]
    for head in range(p.heads):
        b = head * 128 + 64
        even, odd = projection[:, b : b + 64 : 2], projection[:, b + 1 : b + 64 : 2]
        rope[:, b : b + 64 : 2] = np.float32(even * cosine[:, ::2]) - np.float32(odd * sine[:, ::2])
        rope[:, b + 1 : b + 64 : 2] = np.float32(even * sine[:, 1::2]) + np.float32(odd * cosine[:, 1::2])
    h = unbf16(inputs["hadamard_transpose"]).T.astype(np.float64)
    transformed = (unbf16(bf16(rope)).reshape(q * p.heads, 128) @ h).astype(np.float32)
    normalized = unbf16(bf16(np.float32(transformed * inputs["sine"][8, 0])))
    return records(normalized, inputs["quant_mode"] == 0).reshape(q, p.heads, 68)


def reference(inputs):
    q_records = _q_reference(inputs["q_inputs"])
    head_weights = weights_postprocess(
        sum_partials(project_partial(part["x"], part["w"]) for part in inputs["weight_inputs"])
    )
    ki = inputs["k_inputs"]
    partials = [wk_partial(decode(ki["x"][:, b : b + 64]), decode(ki["wk"][:, b : b + 64])) for b in range(0, 512, 64)]
    reduced = sum_partials(partials)
    _, rope, _, output = k_postprocess(reduced, decode(ki["gamma"]), ki["sine"], ki["cosine"], decode(ki["ht"]))
    k_records = quantize_k(output, standalone=ki["quant_mode"] == 0)
    return dict(
        q_records=q_records,
        head_weights=head_weights,
        k_reduced=reduced,
        k_rope=bf16_bits(rope),
        k_output=bf16_bits(output),
        k_records=k_records,
    )
