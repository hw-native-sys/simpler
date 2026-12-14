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

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.q_reference import (
    bf16,
    decode_fp8,
    quant_fp8,
    records,
    sylvester,
    unbf16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import (
    GUARD,
    OFFSETS,
    pack_initial_states,
)


def make_deployment_inputs(inputs, cores):
    p = inputs["plan"]
    p.validate()
    q, k, n = p.query_count, p.qr_width, p.q_width
    exchanges = p.exchanges()
    # One execution group keeps ranks stable across sequential stage reuse.
    members = tuple(reversed(range(cores)))  # deliberate nonidentity core->rank mapping
    max_bytes = max(max(e.source_bytes, e.destination_bytes) for e in exchanges)
    stride = ((max(max_bytes, 64 * k + 64 * k // 32, q * 64 * 128 * 2) + 128 + 511) // 512) * 512
    rng = np.random.default_rng(inputs["seed"])
    sources = np.full((cores, 4 * stride), GUARD, np.uint8)
    qr = bf16(rng.integers(-4, 5, (q, k)).astype(np.float32))
    # Standalone fixture models the PR12 quant_q_b output, not a Q device task.
    qr_p, qr_s = quantize(unbf16(qr), "ocp_e4m3")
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
    return dict(
        inputs,
        phase_stride=stride,
        members=members,
        qr=qr,
        weight_payload=wp,
        weight_scales=ws,
        sine=sine,
        cosine=cosine,
        hadamard_transpose=bf16(h.T),
        sources=sources,
    )


def fixture(inputs, cores, *, reference=True):  # noqa: PLR0912
    logical = make_deployment_inputs(inputs, cores)
    p = inputs["plan"]
    q, k, n = p.query_count, p.qr_width, p.q_width
    exchanges = p.exchanges()
    stride = logical["phase_stride"]
    members = logical["members"]
    qr = logical["qr"]
    wp = logical["weight_payload"]
    ws = logical["weight_scales"]
    sine = logical["sine"]
    cosine = logical["cosine"]
    h = unbf16(logical["hadamard_transpose"]).T.astype(np.float64)
    qr_p = np.zeros((q, k), np.uint8)
    qr_s = np.full((q, k // 32), 127, np.uint8)
    if inputs["mode"]:
        qr_p, qr_s = quantize(unbf16(qr), "ocp_e4m3")
        qr_s = qr_s.reshape(q, k // 32)
    sources = logical["sources"].copy()
    destinations = np.full_like(sources, GUARD)
    # Independent physical landing model: QR is padded M64; each query gets
    # a separate M64x128 BF16 Hadamard block.
    destinations[:, 64 : 64 + 64 * k] = 0
    destinations[:, 64 + 64 * k : 64 + 64 * k + 64 * k // 32] = 127
    destinations[:, stride + 64 : stride + 64 + q * 64 * 128 * 2] = 0
    result_records = None
    rope_bits = None
    if reference:
        projection = (
            (decode_fp8(qr_p, qr_s) @ decode_fp8(wp, ws).T).astype(np.float32)
            if inputs["mode"]
            else np.zeros((q, n), np.float32)
        )
        rope = projection.copy()
        for head in range(p.heads):
            b = head * 128 + 64
            even = projection[:, b : b + 64 : 2]
            odd = projection[:, b + 1 : b + 64 : 2]
            rope[:, b : b + 64 : 2] = (even * cosine[:q, ::2]).astype(np.float32) - (odd * sine[:q, ::2]).astype(
                np.float32
            )
            rope[:, b + 1 : b + 64 : 2] = (even * sine[:q, 1::2]).astype(np.float32) + (odd * cosine[:q, 1::2]).astype(
                np.float32
            )
        rope_bits = bf16(rope)
        transformed = (unbf16(rope_bits).reshape(q * p.heads, 128) @ h).astype(np.float32)
        normalized = bf16((transformed * np.float32(0.125)).astype(np.float32))
        result_records = records(unbf16(normalized), inputs["quant_mode"] == 0).reshape(q, p.heads, 68)
    for phase, e in enumerate(exchanges):
        start = phase * stride + 64
        if inputs["mode"] and phase in (0, 1):
            for c in range(cores):
                sources[c, start : start + e.source_bytes] = 0
            if not reference:
                continue
            if phase == 0:
                flat = np.concatenate((qr_p.reshape(-1), qr_s.reshape(-1)))
                for t in p.qr_tasks:
                    rb, re = t.rows
                    b, en = t.channels
                    for r in range(rb, re):
                        sources[t.core, start + r * k + b : start + r * k + en] = flat[r * k + b : r * k + en]
                        off = q * k + r * (k // 32) + b // 32
                        count = (en - b) // 32
                        sources[t.core, start + off : start + off + count] = flat[off : off + count]
            else:
                raw = rope_bits.view(np.uint8).reshape(-1)
                for t in p.qb_tasks:
                    for r in range(*t.rows):
                        b, en = t.channels
                        off = (r * n + b) * 2
                        sources[t.core, start + off : start + off + (en - b) * 2] = raw[off : off + (en - b) * 2]
        for s in e.segments:
            offset = s.destination_offset
            end = offset + s.count
            while offset < end:
                if phase == 0:
                    payload_bytes = q * k
                    dest = offset if offset < payload_bytes else 64 * k + offset - payload_bytes
                    stop = min(end, payload_bytes) if offset < payload_bytes else end
                elif phase == 1:
                    query, within = divmod(offset, n * 2)
                    dest = query * 64 * 128 * 2 + within
                    stop = min(end, (query + 1) * n * 2)
                else:
                    dest = offset
                    stop = end
                source = start + s.source_offset + offset - s.destination_offset
                destinations[s.receiver, start + dest : start + dest + stop - offset] = sources[
                    s.source, source : source + stop - offset
                ]
                offset = stop
    per_core = []
    for c, initial in enumerate(pack_initial_states(logical, cores)):
        expected_record = np.frombuffer(initial["records"], np.uint8).copy()
        if inputs["mode"] and reference:
            for qi, receivers in enumerate(p.li_receivers):
                if c in receivers:
                    expected_record[64 + qi * p.heads * 68 : 64 + (qi + 1) * p.heads * 68] = result_records[qi].reshape(
                        -1
                    )
        expected = {
            name: initial[name]
            for name in ("header", "tasks", "segments", "qb_weights", "qb_scales", "sine", "cosine", "hadamard")
        }
        expected.update(
            source=sources[c].tobytes(),
            destination=destinations[c].tobytes(),
            records=expected_record.tobytes(),
            progress=(4).to_bytes(4, "little"),
        )
        per_core.append((initial, expected))
    return stride, members, per_core


def golden(inputs, cores):
    _, _, states = fixture(inputs, cores)
    sizes = {name: max(128, *(len(initial.get(name, b"")) for initial, _ in states)) for name in OFFSETS}
    result = {
        (c, name): data + bytes(sizes[name] - len(data))
        for c, (_, expected) in enumerate(states)
        for name, data in expected.items()
    }
    p = inputs["plan"]
    for c in dict.fromkeys(t.core for t in p.qb_tasks):
        dst = states[c][1]["destination"]
        result[c, "qb_input_payload"] = dst[64 : 64 + p.query_count * p.qr_width]
        start = 64 + 64 * p.qr_width
        result[c, "qb_input_scale"] = dst[start : start + p.query_count * (p.qr_width // 32)]
    return result
