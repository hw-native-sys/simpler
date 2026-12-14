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

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_encoding import fp4_pack, query_rotation
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.indexer import operands, qweights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import rms_norm as norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import panel_dot
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.common.deployment import coordinate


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
    k = inputs["x"] @ inputs["wk"].T
    if inputs["ratio"] == 1:
        return k, inputs["state"]
    g = inputs["x"] @ inputs["wg"].T
    ticks = np.arange(1 - inputs["start"] % 2, 8, 2)
    old_k, old_g = inputs["state"]
    kp = np.stack([k[t - 1] if t else old_k for t in ticks])
    gp = np.stack([g[t - 1] if t else old_g for t in ticks])
    peak = np.maximum(gp, g[ticks])
    left, right = np.exp(gp - peak), np.exp(g[ticks] - peak)
    pooled = bf16((left * kp + right * k[ticks]) / (left + right))
    last = 7 if inputs["start"] % 2 else 6
    return pooled, np.stack((k[last], g[last]))


def query_and_weight(inputs):
    x = mx_decode(inputs["qr"], inputs["qs"])
    heads = []
    for codes, scales in inputs["qweights"]:
        raw = panel_dot(x, mx_decode(codes, scales))
        q = fp4_pack(query_rotation(raw, inputs["cs"], "qw_split_k_adjacent"), "q")
        heads.append(q)
    packet = np.stack(heads, axis=1).reshape(8, 2176)
    return packet, inputs["x"] @ inputs["ww"].T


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


def qw_outputs(inputs, mode):
    packet, weight = query_and_weight(inputs)
    owners = np.array([2 * coordinate(c)[0] + coordinate(c)[2] // 3 for c in range(120)])
    out = dict(scan_q=packet[owners, None, :], scan_weights=weight[owners, None, :] / 64)
    if mode == "c2":
        out["scan_weights"] = bf16(out["scan_weights"])
    if mode != "reindex":
        y = inputs["latent"] if mode == "c2" else norm(inputs["latent"], inputs["gamma"])
        out["latent_k64"] = y.reshape(len(y), 8, 64).transpose(1, 0, 2)
    return out
