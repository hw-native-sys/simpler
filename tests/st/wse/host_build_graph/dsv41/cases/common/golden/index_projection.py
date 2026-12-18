# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent dense references for the 32-head Indexer and its latent projection."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_encoding import fp4_pack
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.indexer import operands, qweights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import rms_norm as norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import panel_dot
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.q_reference import records, rope, sylvester, unbf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import (
    bf16_bits,
    postprocess,
    project_partial,
    sum_partials,
)
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, LI_GROUPS


def sample(ratio):
    seed = 41012
    x, qr, w, kv, gate, gamma, state, cs = operands(seed)
    qcode, qscale = quantize(qr, "ocp_e4m3")
    return dict(
        ratio=ratio,
        start=11,
        x=x,
        qr=qcode,
        qs=qscale,
        ww=w,
        wk=kv,
        wg=gate,
        gamma=gamma,
        state=state,
        cs=cs,
        qweights=[qweights(seed, h) for h in range(32)],
    )


def latent(inputs):
    if inputs["ratio"] == 1:
        return inputs["x"] @ inputs["wk"].T, inputs["state"]
    if inputs["ratio"] != 2:
        raise ValueError("expected C1 or C2 compression")
    # Accumulate the BF16 products independently of the 80 WSE reduction
    # owners. Ring state stores the projection in FP32 before gate pooling.
    x = inputs["x"].astype(np.float64)
    k, g = ((x @ inputs[name].astype(np.float64).T).astype(np.float32) for name in ("wk", "wg"))
    ticks = np.arange(1 - inputs["start"] % 2, 8, 2)
    old_k, old_g = inputs["state"]
    kp = np.stack([k[t - 1] if t else old_k for t in ticks])
    gp = np.stack([g[t - 1] if t else old_g for t in ticks])
    peak = np.maximum(gp, g[ticks])
    left, right = np.exp(gp - peak), np.exp(g[ticks] - peak)
    pooled = bf16((left * kp + right * k[ticks]) / (left + right))
    last = 7 if inputs["start"] % 2 else 6
    return pooled, np.stack((k[last], g[last]))


def query_rope(inputs):
    qr = mx_decode(inputs["qr"], inputs["qs"])
    cos_sin = np.asarray(inputs["cs"], dtype="f4")
    cosine, sine = (np.repeat(cos_sin[..., i], 2, axis=1) for i in (0, 1))
    return np.stack(
        [unbf16(rope(panel_dot(qr, mx_decode(codes, scales)), sine, cosine)) for codes, scales in inputs["qweights"]],
        axis=1,
    )


def fused_query_packet(qr, qweights, cs):
    """Recipes ascendc Q prologue. Keep FP32 through split-half RoPE and quantize once."""
    qr = qr.astype(np.float64)
    cos, sin = (np.repeat(cs[..., lane], 2, axis=1) for lane in (0, 1))
    packet = np.empty((len(qr), len(qweights), 68), dtype=np.uint8)
    for head, (codes, scales) in enumerate(qweights):
        raw = (qr @ mx_decode(codes, scales).astype(np.float64).T).astype(np.float32)
        tail = raw[:, 64:]
        partner = np.concatenate((-tail[:, 32:], tail[:, :32]), axis=1)
        raw[:, 64:] = tail * cos + partner * sin
        packet[:, head] = fp4_pack(raw, "fused_q")
    return packet


def query_and_weight(inputs, *, fused_q=False):
    options = inputs.get("options", {})
    ht = options.get("li_hadamard_transpose")
    if fused_q:
        q = fused_query_packet(mx_decode(inputs["qr"], inputs["qs"]), inputs["qweights"], inputs["cs"])
    elif ht is not None or options.get("index_transform") == "hadamard":
        rotated = query_rope(inputs)
        h = sylvester(128) if ht is None else unbf16(ht).T
        mixed = (rotated.reshape(-1, 128).astype("f8") @ h.astype("f8")).astype("f4")
        q = records(bf16(mixed * np.float32(1 / np.sqrt(128))), True)
    else:
        q = fp4_pack(query_rope(inputs), "q")
    packet = q.reshape(8, 2176)
    x, w = (np.asarray(inputs[n]) for n in ("x", "ww"))
    x = x if x.dtype == np.uint16 else bf16_bits(x)
    w = w if w.dtype == np.uint16 else bf16_bits(w)
    parts = (project_partial(x[:, k : k + 64], w[:, k : k + 64].T) for k in range(0, 5120, 64))
    return packet, postprocess(sum_partials(parts))


def compressor_inputs(case, ratio):
    inputs = sample(ratio)
    if case == "two_batches":
        inputs["following"] = operands(41013)[0]
    return inputs


def compressor_outputs(inputs):
    y, state = latent(inputs)
    if "following" in inputs:
        y, state = latent(dict(inputs, x=inputs["following"], start=inputs["start"] + 8, state=state))
    return dict(
        c2_state=state.reshape(2, 8, 64).transpose(1, 0, 2),
        latent_k64=norm(y, inputs["gamma"]).reshape(4, 8, 64).transpose(1, 0, 2),
    )


def scan_qw_outputs(inputs, *, fused_q=False):
    packet, weight = query_and_weight(inputs, fused_q=fused_q)
    tokens = np.empty(CORES, dtype=np.intp)
    for token, blocks in enumerate(LI_GROUPS):
        tokens[list(blocks)] = token
    return dict(scan_q=packet[tokens, None, :], scan_weights=weight[tokens, None, :])
