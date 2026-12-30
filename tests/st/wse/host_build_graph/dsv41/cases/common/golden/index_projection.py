# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import panel_dot
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import operands, qweights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode, quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import rms_norm as norm
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, LI_GROUPS


def fp4_pack(x, branch=None):
    grouped = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.maximum(np.max(abs(grouped), axis=-1), np.float32(6 * np.finfo("f4").tiny))
    exponent = np.ceil(np.log2(peak.astype("f8") / 6)).astype("i4")
    if branch in ("q", "fused_q"):
        exponent = np.where(np.all(grouped == 0, axis=-1), 0, exponent)
    reduced = grouped / np.exp2(exponent).astype("f4")[..., None]
    if branch in ("q", "fused_q"):
        reduced = np.where(grouped == 0, np.float32(0), reduced)
    if branch in ("k", "fused_q"):
        cutoffs = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype="f4")
        n = np.searchsorted(cutoffs, np.abs(reduced), side="left" if branch == "k" else "right").astype("u1")
        n = (n | ((reduced < 0).astype("u1") << 3)).reshape(x.shape)
        return np.concatenate((n[..., ::2] | (n[..., 1::2] << 4), (exponent + 127).astype("u1")), axis=-1)
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], "f4")
    distance = np.abs(np.abs(reduced[..., None]) - levels)
    # An exact midpoint selects the even E2M1 code.
    even = np.argmin(distance[..., ::2], axis=-1) * 2
    odd = np.argmin(distance[..., 1::2], axis=-1) * 2 + 1
    e = np.take_along_axis(distance, even[..., None], axis=-1)[..., 0]
    o = np.take_along_axis(distance, odd[..., None], axis=-1)[..., 0]
    n = (np.where(e <= o, even, odd) | (np.signbit(reduced) << 3)).astype("u1").reshape(x.shape)
    return np.concatenate((n[..., ::2] | (n[..., 1::2] << 4), (exponent + 127).astype("u1")), axis=-1)


def k_bf16_bits(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def decode(x):
    return (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32)


def k_bf16(x):
    return decode(k_bf16_bits(x))


def k_sylvester(n=128):
    h = np.ones((1, 1), np.float32)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    if len(h) != n:
        raise ValueError("power-of-two order required")
    return h


def wk_partial(x, w):
    x = k_bf16(x)
    w = k_bf16(w)
    result = np.zeros((len(x), len(w)), np.float32)
    for k in range(x.shape[1]):
        result = np.float32(result + np.float32(x[:, k, None] * w[None, :, k]))
    return result


def fp32_adjacent_tree_sum(values):
    """Explicit FP32 adjacent-pair tree, a requested design, not current ISA SUM."""
    stage = np.asarray(values, dtype=np.float32)
    size = stage.shape[-1]
    if size < 1 or size & (size - 1):
        raise ValueError("power-of-two reduction length required")
    while stage.shape[-1] > 1:
        stage = np.float32(stage[..., ::2] + stage[..., 1::2])
    return stage[..., 0]


def four_pe_norm_sum(square):
    """Four contiguous 32-channel subtrees plus (s0+s1)+(s2+s3)."""
    square = np.asarray(square, dtype=np.float32)
    if square.shape[-1] != 128:
        raise ValueError("K Norm requires 128 channels")
    partials = fp32_adjacent_tree_sum(square.reshape(*square.shape[:-1], 4, 32))
    return fp32_adjacent_tree_sum(partials)


def norm_tree_fixture():
    """Order-sensitive BF16 inputs and distinct per-channel/PE RoPE parameters."""
    reduced = np.ones((3, 128), np.float32)
    reduced[0, 0] = 4096
    reduced[1, 32] = 4096
    reduced[2, 96] = 4096
    # Cover signs and PE boundaries without removing the 2**24 + small terms witness.
    reduced[:, 1::2] *= -1
    gamma = k_bf16(np.linspace(0.5, 1.5, 128, dtype=np.float32))
    angles = np.arange(192, dtype=np.float32).reshape(3, 64) * np.float32(0.037)
    return reduced, gamma, np.sin(angles).astype(np.float32), np.cos(angles).astype(np.float32)


def k_postprocess(reduced, gamma, sine, cosine, ht=None, epsilon=1e-20, scale=1 / np.sqrt(128)):
    """Four-PE tree design reference, including FP32/BF16 operation boundaries.

    The requested reduction order is pending pto-spec #438; this does not claim
    equivalence to the currently specified sequential TROWSUM implementation.
    """
    x = k_bf16(reduced)
    gamma = k_bf16(gamma)
    square = np.float32(x * x)
    sums = four_pe_norm_sum(square)
    denom = np.float32(np.float32(sums / np.float32(128)) + np.float32(epsilon))
    rms = np.float32(1 / np.sqrt(denom))
    norm = k_bf16(np.float32(np.float32(x * rms[:, None]) * gamma))
    sine, cosine = k_bf16(sine), k_bf16(cosine)
    rope = norm.copy()
    e = norm[:, 64::2]
    o = norm[:, 65::2]
    rope[:, 64::2] = k_bf16(np.float32(np.float32(e * cosine[:, ::2]) - np.float32(o * sine[:, ::2])))
    rope[:, 65::2] = k_bf16(np.float32(np.float32(e * sine[:, 1::2]) + np.float32(o * cosine[:, 1::2])))
    if ht is None:
        return norm, rope, None, rope
    cube = np.zeros_like(rope)
    for k in range(128):
        cube = np.float32(cube + np.float32(rope[:, k, None] * ht[None, :, k]))
    return norm, rope, cube, k_bf16(np.float32(cube * np.float32(scale)))


def quantize_k(x):
    """Formula B scaling and nearest-even E2M1 with signed zero."""
    x = k_bf16(x)
    records = np.zeros((len(x), 68), np.uint8)
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    for row in range(len(x)):
        for g in range(4):
            v = x[row, g * 32 : (g + 1) * 32]
            a = np.max(np.abs(v))
            a = np.maximum(a, np.float32(6 * np.float32(2.0**-126)))
            f = np.float32(a * np.float32(1 / 6))
            u = f.view(np.uint32)
            e = int(u >> 23) + int((u & 0x7FFFFF) != 0)
            records[row, 64 + g] = e
            inv = np.float32(2.0 ** (127 - e))
            z = np.float32(v * inv)
            codes = np.empty(32, np.uint8)
            for i, value in enumerate(z):
                distance = np.abs(levels - np.abs(value))
                candidates = np.flatnonzero(distance == distance.min())
                code = int(next((c for c in candidates if c % 2 == 0), candidates[0]))
                sign = int(np.signbit(value))
                codes[i] = code + 8 * sign
            records[row, g * 16 : (g + 1) * 16] = codes[::2] | (codes[1::2] << 4)
    return records


def q_bf16(x):
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def unbf16(x):
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def q_sylvester(n):
    if n < 1 or n & (n - 1):
        raise ValueError("power of two required")
    h = np.ones((1, 1), np.float32)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def fp8_levels():
    b = np.arange(127, dtype=np.uint8)
    e = b >> 3
    m = b & 7
    return np.where(
        e == 0, m.astype(np.float32) * 2**-9, (1 + m.astype(np.float32) / 8) * np.exp2(e.astype(np.float32) - 7)
    ).astype(np.float32)


def encode_nearest(x, levels):
    v = np.asarray(x, np.float32)
    d = np.abs(np.abs(v)[..., None] - levels)
    # IEEE ties select the even code.
    minimum = d.min(axis=-1, keepdims=True)
    ties = d == minimum
    even = ties & ((np.arange(len(levels)) & 1) == 0)
    idx = np.where(even.any(axis=-1), even.argmax(axis=-1), ties.argmax(axis=-1)).astype(np.uint8)
    return idx | ((np.signbit(v).astype(np.uint8)) * 128)


def quant_fp8(x, maximum=448.0, zero_scale=1.0):
    a = np.asarray(x, np.float32).reshape(-1, 32)
    mx = np.abs(a).max(axis=1)
    divided = (mx * np.float32(1 / maximum)).astype(np.float32)
    sf = np.exp2(np.ceil(np.log2(np.maximum(divided, np.float32(2**-126))))).astype(np.float32)
    sf = np.where(mx == 0, np.float32(zero_scale), sf).astype(np.float32)
    scales = ((sf.view(np.uint32) >> 23) & 255).astype(np.uint8)
    return encode_nearest((a / sf[:, None]).astype(np.float32), fp8_levels()).reshape(np.asarray(x).shape), scales


def decode_fp8(p, s):
    p = np.asarray(p, np.uint8)
    v = fp8_levels()[p & 127] * np.where(p & 128, -1.0, 1.0)
    return (
        (v.reshape(-1, 32) * np.exp2(np.asarray(s, np.float32).reshape(-1, 1) - 127))
        .reshape(p.shape)
        .astype(np.float32)
    )


def quant_fp4(x, standalone=True):
    a = np.asarray(x, np.float32).reshape(-1, 32)
    mx = np.abs(a).max(axis=1)
    bits = mx.view(np.uint32)
    sb = (
        (bits & 0x7F800000)
        - np.uint32(0x01000000)
        + np.where((bits & 0x7FFFFF) > 0x400000, np.uint32(0x800000), np.uint32(0))
    )
    sb = np.maximum(sb.view(np.int32), np.int32(0x800000)).astype(np.uint32)
    if standalone:
        sb = np.where(mx == 0, np.uint32(0x3F800000), sb)
    sf = sb.view(np.float32)
    v = (a / sf[:, None]).astype(np.float32)
    if standalone:
        v = np.where(a == 0, np.float32(0), v)
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    codes = encode_nearest(v, levels)
    codes = (codes & 7) | ((codes >> 4) & 8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed, ((sb >> 23) & 255).astype(np.uint8)


def records(x, standalone):
    a = np.asarray(x, np.float32)
    p, s = quant_fp4(a, standalone)
    return np.concatenate([p.reshape(a.shape[0], -1), s.reshape(a.shape[0], -1)], axis=1).astype(np.uint8)


def rope(x, sine, cosine):
    a = np.array(x, np.float32, copy=True)
    e = a[:, 64::2].copy()
    o = a[:, 65::2].copy()
    a[:, 64::2] = (e * cosine[:, ::2]).astype(np.float32) - (o * sine[:, ::2]).astype(np.float32)
    a[:, 65::2] = (e * sine[:, 1::2]).astype(np.float32) + (o * cosine[:, 1::2]).astype(np.float32)
    return q_bf16(a)


def bf16_bits(value):
    u = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")


def from_bf16(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def project_partial(x, w):
    x = from_bf16(x)
    w = from_bf16(w)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[0] or w.shape[1] != 32:
        raise ValueError("expected X[M,Kslice] and W[Kslice,32]")
    out = np.zeros((x.shape[0], 32), np.float32)
    # Float64 computes exact BF16 product + FP32 accumulator before FP32 RNE.
    for k in range(x.shape[1]):
        out = (out.astype(np.float64) + x[:, k, None].astype(np.float64) * w[k].astype(np.float64)).astype(np.float32)
    return out


def sum_partials(partials):
    parts = list(partials)
    if not parts:
        raise ValueError("empty reduction")
    out = np.asarray(parts[0], np.float32).copy()
    for p in parts[1:]:
        if np.shape(p) != out.shape:
            raise ValueError("partial shape mismatch")
        out = np.add(out, np.asarray(p, np.float32), dtype=np.float32)
    return out


def weights_postprocess(summed, alpha=1 / 64):
    return from_bf16(bf16_bits(np.multiply(np.asarray(summed, np.float32), np.float32(alpha), dtype=np.float32)))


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
        h = q_sylvester(128) if ht is None else unbf16(ht).T
        mixed = (rotated.reshape(-1, 128).astype("f8") @ h.astype("f8")).astype("f4")
        q = records(bf16(mixed * np.float32(1 / np.sqrt(128))), True)
    else:
        q = fp4_pack(query_rope(inputs), "q")
    packet = q.reshape(8, 2176)
    x, w = (np.asarray(inputs[n]) for n in ("x", "ww"))
    x = x if x.dtype == np.uint16 else bf16_bits(x)
    w = w if w.dtype == np.uint16 else bf16_bits(w)
    parts = (project_partial(x[:, k : k + 64], w[:, k : k + 64].T) for k in range(0, 5120, 64))
    return packet, weights_postprocess(sum_partials(parts))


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
