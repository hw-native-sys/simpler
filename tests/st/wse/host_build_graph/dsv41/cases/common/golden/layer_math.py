# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end CPU evaluation. Source weights, EP itinerary and incoming cache are logical inputs."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import experts as remote_experts
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import (
    attend,
    c1_reuse_attention,
    qa_projection,
    read_bf16,
    recipes_mx_dot,
    rotate,
    update_window,
    window_projection,
    wo,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import (
    RMS_NORM_EPS,
    hc_post,
    hc_pre,
    hc_pre_rms,
    recipes_rms_norm,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import moe_outputs, route_capacity
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    fp4_pack,
    fused_query_packet,
    latent,
    norm,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import (
    dequant,
    main_cache_encoding,
    position_scores,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import (
    bf16,
    mx_decode,
    mx_quantize,
    quantize,
    rms_norm,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import EXPERT_UP


class LayerTolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


LAYER_RESULT_TOL = LayerTolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/moe.py:layer ffn output")
LAYER_WEIGHT_TOL = LayerTolerance(1e-3, 1e-2, 0.0, "test_npu_moe_gating_top_k.py:routing weights")
LAYER_K_DEQUANT_TOL = LayerTolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/indexer.py:k_cache dequant")
FP4_BYTE_MATCH_RATIO = 0.01  # >99% packed-byte match (custom-npu_swiglu_group_quant.md:180)


def front(config, operands):
    x, pre, fn, gamma, scale, bias, w, ws = operands[0]
    mix = hc_results(x, pre, fn, gamma, scale, bias, attention_cube=config.get("attn_coeff_cube", False))
    encoded = mx_decode(*quantize(mix["norm"], "ocp_e4m3"))
    w = mx_decode(w, ws)
    qa = np.zeros((8, 1280), "f4")
    for rank in range(80):
        k = slice(64 * rank, 64 * (rank + 1))
        qa += encoded[:, k] @ w[:, k].T
    qa = bf16(qa)
    qr_gamma = operands[1]
    qr = norm(qa, qr_gamma)
    return x, mix, qa, qr


def fused_key_projection(y, wk, gamma, cs):
    projected = bf16(y.astype(np.float64) @ wk.astype(np.float64).T)
    key = rms_norm(projected, gamma, eps=RMS_NORM_EPS)
    cos, sin = (cs[: len(key), :, i] for i in (0, 1))
    even, odd = key[:, -64::2].copy(), key[:, -63::2].copy()
    key[:, -64::2] = bf16(even * cos - odd * sin)
    key[:, -63::2] = bf16(odd * cos + even * sin)
    return key


def updated_cache(y, ratio, start, table, pool, history, index_projection=None, *, key_records=None):
    split, combined, w_key, g_key, cs, hist, scales = history
    if index_projection is not None:
        w_key, g_key, cs = index_projection
    n = len(y)
    pos = np.arange(start // ratio, start // ratio + n)
    pool = pool.copy()

    def rotate(a):
        v = a.copy()
        u = a[:, -64::2]
        w = a[:, -63::2]
        v[:, -64::2] = bf16(u * cs[:n, :, 0] - w * cs[:n, :, 1])
        v[:, -63::2] = bf16(w * cs[:n, :, 0] + u * cs[:n, :, 1])
        return v

    for slot, row in zip(128 * table[pos // 128] + pos % 128, rotate(y)):
        pool[slot] = np.frombuffer(main_cache_encoding(row), "u1")
    if key_records is None:
        key = rotate(norm(bf16(y @ w_key.T), g_key))
        packed = fp4_pack(key, "k")
    else:
        packed = np.asarray(key_records, dtype="u1")
        if packed.shape != (n, 68):
            raise ValueError("index key reference requires [rows,68] records")
    rows = len(split) * 128
    k = np.full((rows, 64), 0xA5, "u1")
    s = np.full((rows, 4), 0xA5, "u1")
    both = np.full((rows // 8, 544), 0xA5, "u1")
    for i, row in enumerate(np.concatenate((np.concatenate((hist, scales), axis=1), packed))):
        slot = 128 * int(split[i // 128]) + i % 128
        k[slot] = row[:64]
        s[slot] = row[64:]
        slot = 128 * int(combined[i // 128]) + i % 128
        g, j = divmod(slot, 8)
        both[g, 64 * j : 64 * j + 64] = row[:64]
        both[g, 512 + 4 * j : 516 + 4 * j] = row[64:]
    return dict(pool=pool, split_k=k, split_s=s, combined_k=both)


def swa_window_inputs(cfg):
    cache = Path(cfg.get("rotated_cache_by_layer", {}).get(str(cfg["layer"]), cfg["cache_capture"]))
    return dict(
        window=np.fromfile(cache / "initial.bin", "u1").reshape(256, 544),
        write_slots=np.fromfile(cache / "slots.bin", "<u4"),
        kv_gamma=read_bf16(Path(cfg["kv_norm"]) / "gamma.bin", 512),
    )


def swa_ffn_inputs(cfg):
    root = Path(cfg["native_root"])
    pre = root / "ffn-hc-950"
    return dict(
        fn=np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120),
        gamma=read_bf16(root / "norm-a3-D105/gamma.bin", 5120),
        scale=np.fromfile(pre / "scales.bin", "<f4"),
        bias=np.fromfile(pre / "base.bin", "<f4"),
    )


def evaluate_swa(inputs, *, observations=None):
    """Project the logical SWA inputs once for both WSE checks and Recipes replay."""
    from tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden import gate  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_ffn.golden import (  # noqa: PLC0415
        HC_EPS,
        hc_ffn,
    )

    cfg = inputs.options
    x, pre, fn, gamma, scale, bias, w, ws = inputs.front[0]
    mixing = hc_pre_rms(x, pre, fn, gamma, scale, bias, norm_eps=RMS_NORM_EPS, hc_eps=HC_EPS)
    encoded = mx_decode(*quantize(mixing["norm"], "ocp_e4m3"))
    qa = bf16(recipes_mx_dot(encoded, mx_decode(w, ws)))
    qr = rms_norm(qa, inputs.front[1], eps=RMS_NORM_EPS)
    q, kv, cos, sin = window_projection(cfg, qr, mixing["norm"], bf16_angles=True)
    cache = swa_window_inputs(cfg)
    window = update_window(
        kv, cache["kv_gamma"], cos, sin, cache["window"], cache["write_slots"], norm_eps=RMS_NORM_EPS
    )
    visible, sink = inputs.sliding
    swa = attend(q, window, visible, sink)
    projected = wo(cfg, swa, cos, sin)
    coeff = mixing["coefficients"]
    ffn = hc_ffn(x, projected, coeff, **swa_ffn_inputs(cfg))
    hidden = ffn["norm"]
    gate_weight, bias = inputs.gate
    choices, weights = gate(bf16(hidden), bf16(gate_weight), bias)
    front = dict(dispatch_input=hidden, choices=choices, weights=weights)
    experts = moe_outputs(inputs, front)
    if observations is not None:
        for slot in range(4):
            for field in ("rows", "codes", "scales"):
                key = f"slot{slot}_{field}"
                observations[key] = experts[key]
        observations.update(
            attn_coefficients=coeff,
            attn_norm=mixing["norm"],
            qa=qa,
            qr=qr,
            query=q,
            kv_projection=bf16(kv),
            window=window,
            swa=swa,
            wo=projected,
            attn_residual=ffn["post_z"],
            ffn_coefficients=ffn["coefficients"],
            ffn_norm=hidden,
            selected=choices,
            weights=weights[:, None, :],
        )
    return dict(front, window=window, post_z=ffn["post_z"], ffn_coeff=ffn["coefficients"], **experts)


def _evaluate_c1_reuse(inputs):
    from tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden import gate_reference  # noqa: PLC0415

    cfg = inputs.options
    layer = cfg["layer"]
    cache_dir = Path(cfg.get("rotated_cache_by_layer", {}).get(str(layer), cfg["cache_capture"]))
    x, mix, _, qr = front(cfg, inputs.front)
    q, kv, cs, sn = window_projection(cfg, qr, mix["norm"], bf16_angles=True)
    window = update_window(
        kv,
        read_bf16(Path(cfg["kv_norm"]) / "gamma.bin", 512),
        cs,
        sn,
        np.fromfile(cache_dir / "initial.bin", "u1").reshape(256, 544),
        np.fromfile(cache_dir / "slots.bin", "<u4"),
    )
    outputs = {"window": window}
    visible = inputs.attention["visible"]
    table = inputs.attention["table"]
    sink = inputs.attention["sink"]
    pool = inputs.incoming["pool"]
    ids = inputs.incoming["ids"]
    outputs["ids"] = ids
    fa = attend(q, window, visible, sink, pool, table, ids)
    attention = wo(cfg, fa, cs, sn)
    coeff = mix["coefficients"]
    z = hc_post(attention, x, coeff)
    native = Path(cfg["native_root"])
    pre = native / "ffn-hc-950"
    post = hc_results(
        z,
        coeff[:, :4],
        np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120),
        read_bf16(native / "norm-a3-D105/gamma.bin", 5120),
        np.fromfile(pre / "scales.bin", "<f4"),
        np.fromfile(pre / "base.bin", "<f4"),
    )
    hidden = post["norm"]
    gw, bias = inputs.gate
    choices, weights = gate_reference(hidden, gw, bias)
    outputs.update(dispatch_input=hidden, choices=choices, weights=weights)
    outputs.update(moe_outputs(inputs, outputs))
    outputs.update(post_z=z, ffn_coeff=post["coefficients"])
    return outputs


def tail_outputs(inputs, data):
    expected = {}
    cap = route_capacity(inputs.options["slot_rows"])
    expected["window"] = np.broadcast_to(data["window"], (80, 256, 544))
    expected["selected"] = data["choices"].astype("<i4").view("u1").reshape(8, 1, 24)
    expected["weights"] = data["weights"][:, None, :]
    for slot, route in enumerate(data["mapping"]):
        rows = len(route)
        members = len(EXPERT_UP[slot])
        count = np.array([rows], "<u8").view("u1")
        expected[f"slot{slot}_count"] = np.broadcast_to(count, (members, 1, 8))
        value = np.zeros((1, cap, 5120), "<f4")
        value[0, :rows] = data["expert"][slot]
        expected[f"slot{slot}_result"] = value
        if slot == 3:
            continue
        tags = np.zeros((1, cap, 2), "<u4")
        tags[0, :rows] = np.array(route, "<u4").reshape(-1, 2)
        expected[f"slot{slot}_map"] = tags.view("u1")
        for r in range(cap):
            (idx, weight) = (0, 0.0)
            if r < rows:
                (origin, t) = route[r]
                idx = -1 if origin else int(np.flatnonzero(data["choices"][t] == slot)[0])
                weight = data["weights"][t, idx] if idx >= 0 else 0.0
            expected[f"slot{slot}_index_{r}"] = np.array([[[idx]]], "<i4").view("u1")
            expected[f"slot{slot}_weight_{r}"] = np.array([[[weight]]], "<f4")
    return expected


def headers(rows, cap):
    out = np.full((8, cap + 1), -1, "<i4")
    for t, ids in enumerate(rows):
        out[t, 0] = len(ids)
        out[t, 1 : 1 + len(ids)] = ids
    return out.view("u1")[:, None, :]


def _recipes_hc_pre_rms(x, pre, fn, gamma, scale, bias, *, norm_eps=RMS_NORM_EPS, hc_eps=1e-6, a5_mhc=False):
    """HcPreV2 of cann-recipes-infer followed by the normalisation of the FFN input.

    The default uses a single FP64 projection. A5 Full replay rounds between
    K16 fragments to reproduce the FFN input at MXFP8 rounding boundaries.
    Both paths use the same reciprocal RMS and standalone normalization.
    """
    result = hc_pre(x, pre, fn, scale, bias, norm_eps=norm_eps, hc_eps=hc_eps, cube_projection=a5_mhc)
    return dict(
        y=result["y"], norm=recipes_rms_norm(result["y"], gamma, eps=norm_eps), coefficients=result["coefficients"]
    )


def _recipes_window_projection(config, qr, hidden):
    """Independent Recipes Q/KV projections: FP64 matmul + BF16 RoPE angles."""
    root = Path(config["projection"])
    w = np.fromfile(root / "w_nz.bin", "u1").reshape(1024, 1280, 32).transpose(0, 2, 1).reshape(32768, 1280)
    s = np.fromfile(root / "w_scale.bin", "u1").reshape(20, 32768, 2).transpose(1, 0, 2).reshape(32768, 40)
    qr_act = mx_decode(*quantize(qr, "ocp_e4m3")).astype(np.float64)
    q = np.empty((len(qr), 64, 512), dtype="<f4")
    for head in range(64):
        n = slice(512 * head, 512 * (head + 1))
        q[:, head] = bf16((qr_act @ mx_decode(w[n], s[n]).astype(np.float64).T).astype(np.float32))
    cos, sin = [
        bf16(np.fromfile(Path(config["rotation"]) / (n + ".bin"), "<f4").reshape(8, 64)[:, ::2]) for n in ("cos", "sin")
    ]
    q = rotate(q, cos, sin)
    root = Path(config["kv_projection"])
    w = np.fromfile(root / "w_nz.bin", "u1").reshape(16, 5120, 32).transpose(0, 2, 1).reshape(512, 5120)
    s = np.fromfile(root / "w_scale.bin", "u1").reshape(80, 512, 2).transpose(1, 0, 2).reshape(512, 160)
    x = mx_decode(*quantize(hidden, "ocp_e4m3")).astype(np.float64)
    kv = (x @ mx_decode(w, s).astype(np.float64).T).astype(np.float32)
    return q, kv, cos, sin


def _recipes_update_window(kv, gamma, cos, sin, initial, slots):
    v = rms_norm(bf16(kv), gamma, eps=RMS_NORM_EPS)
    codes, scale = mx_quantize(rotate(v, cos, sin))
    records = np.concatenate((codes, (scale.astype("<u2") << 7).view("u1")), axis=1)
    result = initial.copy()
    result[slots] = records
    return result


def _recipes_source_cache(cfg, hidden, attention, sample, observations=None):
    """Compute the source cache with the layer-specific compressor and K prologue."""
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import decode  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (  # noqa: PLC0415
        k_sylvester as sylvester,
    )

    ratio, start = cfg["index_ratio"], cfg["index_start"]
    _, _, _, wk, wg, gamma, state, _ = sample["operands"]
    pooled, carry = latent(dict(x=hidden, wk=wk, wg=wg, state=state, start=start, ratio=ratio))
    y = rms_norm(pooled, gamma, eps=RMS_NORM_EPS)
    if observations is not None:
        observations["latent"] = y
    if ratio == 2:
        caches = fused_index_cache(y, start, ratio, attention, sample["history"])
        return dict(caches, carry=carry)
    table, pool = attention["table"], attention["pool"].copy()
    split, combined, w_key, g_key, cs, hist, scales = sample["history"]
    n = len(y)
    pos = np.arange(start // ratio, start // ratio + n)
    cs_bf16 = bf16(cs)

    def rotate_tail(a):
        v = a.copy()
        u, w = a[:, -64::2], a[:, -63::2]
        v[:, -64::2] = bf16(u * cs_bf16[:n, :, 0] - w * cs_bf16[:n, :, 1])
        v[:, -63::2] = bf16(w * cs_bf16[:n, :, 0] + u * cs_bf16[:n, :, 1])
        return v

    for slot, row in zip(128 * table[pos // 128] + pos % 128, rotate_tail(y)):
        pool[slot] = np.frombuffer(main_cache_encoding(row), "u1")

    key_proj = bf16((y.astype(np.float64) @ w_key.astype(np.float64).T).astype(np.float32))
    key = rotate_tail(rms_norm(key_proj, g_key, eps=RMS_NORM_EPS))
    if "li_hadamard_transpose" in cfg or cfg.get("index_transform") == "hadamard":
        ht = decode(cfg["li_hadamard_transpose"]) if "li_hadamard_transpose" in cfg else sylvester().T
        key = bf16((key.astype(np.float64) @ ht.astype(np.float64).T / np.sqrt(128.0)).astype(np.float32))
    packed = fp4_pack(key)
    rows = len(split) * 128
    k = np.full((rows, 64), 0xA5, "u1")
    s = np.full((rows, 4), 0xA5, "u1")
    both = np.full((rows // 8, 544), 0xA5, "u1")
    for i, row in enumerate(np.concatenate((np.concatenate((hist, scales), axis=1), packed))):
        slot = 128 * int(split[i // 128]) + i % 128
        k[slot] = row[:64]
        s[slot] = row[64:]
        slot = 128 * int(combined[i // 128]) + i % 128
        g, j = divmod(slot, 8)
        both[g, 64 * j : 64 * j + 64] = row[:64]
        both[g, 512 + 4 * j : 516 + 4 * j] = row[64:]
    return dict(pool=pool, split_k=k, split_s=s, combined_k=both, carry=carry)


def fused_index_cache(latent, start, ratio, attention, history):
    """C2 production K uses FP32 angles and the lower E2M1 code at a tie."""
    wk, gamma, angles = attention.get("index_projection") or history[2:5]
    records = fp4_pack(fused_key_projection(latent, wk, gamma, angles), "k")
    return updated_cache(
        latent,
        ratio,
        start,
        attention["table"],
        attention["pool"],
        history,
        (wk, gamma, angles),
        key_records=records,
    )


def recipes_query_packet(qr_val, qweights, cs_q, options=None):
    """Build the per-token (tokens, 32, 68) Indexer Q handoff packet aligned with Q/indexer_qw."""
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import decode  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (  # noqa: PLC0415
        k_sylvester as sylvester,
    )

    cfg = options or {}
    qr_f64 = np.asarray(qr_val, dtype=np.float64)
    cs_f32 = np.asarray(cs_q, dtype=np.float32)
    ht = None
    if "li_hadamard_transpose" in cfg or cfg.get("index_transform") == "hadamard":
        ht = (decode(cfg["li_hadamard_transpose"]) if "li_hadamard_transpose" in cfg else sylvester().T).astype(
            np.float64
        )
    packet = np.empty((len(qr_f64), len(qweights), 68), dtype=np.uint8)
    for h, (codes, scales) in enumerate(qweights):
        w_q = mx_decode(codes, scales).astype(np.float64)
        raw = (qr_f64 @ w_q.T).astype(np.float32)
        rot = raw.copy()
        left, right = raw[:, 64::2], raw[:, 65::2]
        rot[:, 64::2] = left * cs_f32[:, :, 0] - right * cs_f32[:, :, 1]
        rot[:, 65::2] = right * cs_f32[:, :, 0] + left * cs_f32[:, :, 1]
        rot = bf16(rot)
        if ht is not None:
            rot = bf16((rot.astype(np.float64) @ ht.T / np.sqrt(128.0)).astype(np.float32))
        packet[:, h] = fp4_pack(rot, "q")
    return packet


def _recipes_select_ids(cfg, qr, hidden, sample, split_k, split_s, split_pages, incoming, observations=None):
    """Independent QLI/QSLI BF16-FMA Lightning Indexer scoring + Top-512 selection."""
    _, _, ww, _, _, _, _, cs_q = sample["operands"]
    qr_val = mx_decode(*quantize(qr, "ocp_e4m3"))
    if cfg["index_ratio"] == 2:
        packet = fused_query_packet(qr_val, sample["qweights"], cs_q)
    else:
        packet = recipes_query_packet(qr_val, sample["qweights"], cs_q, cfg)
    decoded_q = dequant(packet[..., :64], packet[..., 64:])
    head_w = bf16((bf16(hidden).astype(np.float64) @ ww.astype(np.float64).T).astype(np.float32) / np.float32(64.0))
    ratio, start = cfg["index_ratio"], cfg["index_start"]
    ids = []
    if observations is not None:
        observations.update(index_q=packet[..., :64], index_scale=packet[..., 64:], index_weights=head_w)
    if split_pages is not None:
        from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import ordered_ids  # noqa: PLC0415

        if observations is not None:
            counts = (start + np.arange(1, len(qr) + 1)) // ratio
            observations.update(
                visible_counts=counts,
                scores=np.zeros((len(qr), counts[-1]), dtype=np.float32),
            )
        for t in range(len(qr)):
            visible = (start + t + 1) // ratio
            pos = np.arange(visible, dtype=np.int32)
            phys = 128 * split_pages[pos // 128] + pos % 128
            k_val = dequant(split_k[phys], split_s[phys])
            scores = position_scores(k_val @ decoded_q[t].T, head_w[t])
            if observations is not None:
                observations["scores"][t, :visible] = scores
            ids.append(ordered_ids(scores, pos, 512, threshold_last=ratio == 2).astype("<i4"))
    else:
        candidates = incoming["candidates"]
        lengths = incoming["lengths"]
        combined_pages = incoming["combined_pages"]
        combined_k = incoming["combined"][0]
        for t in range(len(qr)):
            visible = (start + t + 1) // ratio
            pos = np.array(
                sorted(
                    i
                    for block in candidates[t, : lengths[t]]
                    for i in range(int(block) * 8, min(int(block) * 8 + 8, visible))
                ),
                dtype=np.int32,
            )
            if len(pos) == 0:
                ids.append(np.empty((0,), "<i4"))
                continue
            phys = 128 * combined_pages[pos // 128] + pos % 128
            grp, off = divmod(phys, 8)
            k_codes = np.stack([combined_k[g, 64 * j : 64 * j + 64] for g, j in zip(grp, off)])
            k_scales = np.stack([combined_k[g, 512 + 4 * j : 516 + 4 * j] for g, j in zip(grp, off)])
            k_val = dequant(k_codes, k_scales)
            scores = position_scores(k_val @ decoded_q[t].T, head_w[t])
            k_top = min(len(pos), 512)
            chosen = pos[np.lexsort((pos, -scores))[:k_top]]
            ids.append(np.sort(chosen).astype("<i4"))
    return ids


def evaluate_recipes(inputs, *, a5_mla=False, a5_mhc=False, wse_mhc=False, owner_front=False, observations=None):
    """End-to-end Recipes evaluation for C2 Full and Reuse, C1 Full and C1 Reindex."""
    from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.golden import layer_sources  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden import select_from_logits  # noqa: PLC0415

    cfg = inputs.options
    layer = cfg["layer"]
    cache_dir = Path(cfg.get("rotated_cache_by_layer", {}).get(str(layer), cfg["cache_capture"]))
    x, pre, fn, gamma, scale, bias, w, ws = inputs.front[0]
    family, _, _ = layer_sources(layer)
    reuse = family == "c2_reuse"
    mix = _recipes_hc_pre_rms(x, pre, fn, gamma, scale, bias, a5_mhc=a5_mhc)
    if owner_front:
        # K201 and K1 both reduce 80 independent K64 contributions in rank order.
        # Rounding once after a dense projection can change the next MX32 group.
        mix["norm"] = owner_norm(mix["y"], gamma)
        qa = qa_projection(*quantize(mix["norm"], "ocp_e4m3"), w, ws)
        if observations is not None:
            observations.update(attn_norm=mix["norm"], qa=qa)
    else:
        encoded = mx_decode(*quantize(mix["norm"], "ocp_e4m3")).astype(np.float64)
        qa = bf16((encoded @ mx_decode(w, ws).astype(np.float64).T).astype(np.float32))
    qr = rms_norm(qa, inputs.front[1], eps=RMS_NORM_EPS)
    q, kv, cs, sn = _recipes_window_projection(cfg, qr, mix["norm"])
    window = _recipes_update_window(
        kv,
        read_bf16(Path(cfg["kv_norm"]) / "gamma.bin", 512),
        cs,
        sn,
        np.fromfile(cache_dir / "initial.bin", "u1").reshape(256, 544),
        np.fromfile(cache_dir / "slots.bin", "<u4"),
    )
    outputs = {"window": window}
    visible = inputs.attention["visible"]
    table = inputs.attention["table"]
    sink = inputs.attention["sink"]
    if family in ("c2_full", "c1_full"):
        updated = _recipes_source_cache(cfg, mix["norm"], inputs.attention, inputs.index, observations)
        outputs.update(updated)
        pool = updated["pool"]
        ids = _recipes_select_ids(
            cfg,
            qr,
            mix["norm"],
            inputs.index,
            updated["split_k"],
            updated["split_s"],
            inputs.index["history"][0],
            None,
            observations=observations,
        )
    else:
        pool = inputs.incoming["pool"]
        if family == "c1_reindex":
            ids = _recipes_select_ids(
                cfg,
                qr,
                mix["norm"],
                inputs.index,
                None,
                None,
                None,
                inputs.incoming,
                observations=observations,
            )
        else:
            ids = inputs.incoming["ids"]
    outputs["ids"] = ids
    if a5_mla or reuse:
        fa = attend(q, window, visible, sink, pool, table, ids, mode="a5_mla")
    else:
        fa = c1_reuse_attention(q, window, visible, sink, pool, table, ids)
    attention = wo(cfg, fa, cs, sn)
    if observations is not None:
        observations.update(query=q, attention=fa, attention_out=attention)
    # WSE reduces the mHC projection and RMS statistics over 80 K64 owners.
    # FP32 rounding in the coefficients can change a downstream MXFP8 code.
    coeff = mix["coefficients"]
    if wse_mhc:
        coeff = attention_coefficients(x, fn, scale, bias, cfg.get("attn_coeff_cube", False))
    z = hc_post(attention, x, coeff)
    native = Path(cfg["native_root"])
    pre_dir = native / "ffn-hc-950"
    post = _recipes_hc_pre_rms(
        z,
        coeff[:, :4],
        np.fromfile(pre_dir / "fn.bin", "<f4").reshape(24, 4, 5120),
        read_bf16(native / "norm-a3-D105/gamma.bin", 5120),
        np.fromfile(pre_dir / "scales.bin", "<f4"),
        np.fromfile(pre_dir / "base.bin", "<f4"),
        a5_mhc=a5_mhc,
    )
    hidden = post["norm"]
    gw, bias = inputs.gate
    choices, weights = select_from_logits(bf16(hidden) @ bf16(gw).T, bias, upstream=True)
    outputs.update(choices=choices, weights=weights, dispatch_input=hidden, post_z=z, ffn_coeff=post["coefficients"])
    if family in ("c1_full", "c1_reindex") and observations is not None:
        observations.update(
            attn_coefficients=coeff,
            attn_norm=mix["norm"],
            qa=qa,
            qr=qr,
            window=window,
            attn_residual=z,
            ffn_coefficients=post["coefficients"],
            ffn_norm=hidden,
        )
    outputs.update(moe_outputs(inputs, outputs))
    return outputs


def combine_experts(result, remote_rows):
    """Combine the expert rows of one layer as the combine of the EP decode path does.

    ``result`` carries ``choices`` [token, 6], ``weights`` [token, 6],
    ``mapping`` and ``expert`` of the four slots, with the shared expert in
    slot 3, in the layout of ``evaluate_recipes``. ``remote_rows`` are the
    unweighted rows of the experts of the other ranks,
    [token, expert - 3, hidden].

    The six routed experts, local and remote, are weighted with the FP32
    routing weights and accumulated in route order in one FP32 sum, which is
    rounded to BF16 once. The model then adds the shared expert output in
    BF16: ``DeepseekV41MoE.forward`` of cann-recipes-infer takes the routed
    output of one combine operator and computes
    ``hidden_states + hidden_states_share``. The WSE combine kernel,
    ``operators/ffn/kernels/incore/combine.cpp``, accumulates the same way.
    """
    choices, weights = result["choices"], result["weights"]
    if choices.shape != weights.shape or len(choices) != len(remote_rows):
        raise ValueError("routing, weights and remote rows must describe the same dispatch")
    for slot in range(4):
        if len(result["mapping"][slot]) != len(result["expert"][slot]):
            raise ValueError(f"slot {slot} row count differs from its routing")
    local = {}
    for slot in range(3):
        local.update(
            {
                (slot, token): row
                for (rank, token), row in zip(result["mapping"][slot], result["expert"][slot])
                if rank == 0
            }
        )
    combined = np.zeros((len(choices), remote_rows.shape[-1]), dtype=np.float32)
    for token, (route, weight) in enumerate(zip(choices, weights)):
        for slot, scale in zip(route, weight):
            row = local.get((slot, token)) if slot < 3 else remote_rows[token, slot - 3]
            if row is not None:
                combined[token] += scale * row
    routed_output = bf16(combined)
    # The shared expert also serves the rows other ranks request; a token of
    # rank 0 takes its own row, as the WSE combine kernel does.
    shared = np.zeros_like(routed_output)
    for (rank, token), row in zip(result["mapping"][3], result["expert"][3]):
        if rank == 0:
            shared[token] = row
    ffn_output = bf16(routed_output + shared)
    return dict(routed_output=routed_output, ffn_output=ffn_output)


def recipes_moe_tail(inputs, result, *, remote_outputs=None):
    """Complete the layer reference after the experts.

    The combine order is the one of ``combine_experts`` and the final
    ``hc_post`` produces the layer output. ``remote_outputs`` are the
    unweighted rows of ``remote_experts.expert_outputs`` when the caller
    already holds them; otherwise they are evaluated here.
    """
    hidden, choices = result["dispatch_input"], result["choices"]
    if remote_outputs is None:
        remote_outputs = remote_experts.expert_outputs(hidden, choices, inputs.options.get("expert_seed", 41112))
    combined = combine_experts(result, remote_outputs)
    layer_output = hc_post(combined["ffn_output"], result["post_z"], result["ffn_coeff"])
    return dict(combined, layer_output=layer_output)


def _measure_layer_tensor(actual, expected, tolerance=None):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    if tolerance is None:
        mask = actual != expected
        errors = int(np.count_nonzero(mask))
        first = list(map(int, np.argwhere(mask)[0])) if errors else None
        return dict(passed=errors == 0, elements=size, bad=errors, allowed=0, first=first)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(passed=False, elements=size, reason="non-finite values", source=tolerance.source)
    value = actual.astype("f4", copy=False)
    ref = expected.astype("f4", copy=False)
    error = np.abs(value - ref)
    metrics = tolerance._asdict()
    mask = error > tolerance.atol + tolerance.rtol * np.abs(ref)
    allowed = round(tolerance.max_error_ratio * size)
    bad = int(np.count_nonzero(mask))
    ref_norm = float(np.linalg.norm(ref.astype("f8").ravel()))
    err_norm = float(np.linalg.norm(error.astype("f8").ravel()))
    nrms = err_norm / ref_norm if ref_norm else (None if err_norm else 0.0)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        max_abs=float(error.max(initial=0)),
        nrms=nrms,
        first=first,
        **metrics,
    )


def _measure_fp4_bytes(actual, expected, max_error_ratio=FP4_BYTE_MATCH_RATIO):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    mask = actual != expected
    bad = int(np.count_nonzero(mask))
    allowed = round(max_error_ratio * size)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        first=first,
        max_error_ratio=max_error_ratio,
        source="custom-npu_swiglu_group_quant.md:fp4 byte match >99%",
    )


def _new_index_slots(inputs, combined=False):
    history = inputs.index["history"]
    pages, records = history[int(combined)], history[5]
    ratio, start = (inputs.options[key] for key in ("index_ratio", "index_start"))
    positions = np.arange(len(records), (start + len(inputs.front[0][0])) // ratio)
    return 128 * pages[positions // 128] + positions % 128


def measure_layer_fp4(name, actual, expected, inputs):
    """Allow FP4 code differences only in the slots written by this invocation."""
    reference = expected[name]
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return {name: _measure_layer_tensor(actual, reference)}
    slots = _new_index_slots(inputs, combined=name == "combined_k")
    if name == "split_k":
        payload = actual[0]
        reference_payload = reference[0]
    else:
        payload = actual[0, :, :512].reshape(-1, 64)
        reference_payload = reference[0, :, :512].reshape(-1, 64)

    mask = np.zeros(reference.shape[1:], dtype=bool)
    if name == "split_k":
        mask[slots] = True
    else:
        groups, columns = np.divmod(slots, 8)
        mask[groups[:, None], columns[:, None] * 64 + np.arange(64)] = True
    results = {
        name: _measure_fp4_bytes(payload[slots], reference_payload[slots]),
        f"{name}_unchanged": _measure_layer_tensor(actual[0][~mask], reference[0][~mask]),
        f"{name}_replicas": _measure_layer_tensor(actual[1:], np.broadcast_to(actual[0], actual[1:].shape)),
    }
    if name == "combined_k" and len(slots):
        scales = actual[0, :, 512:].reshape(-1, 4)[slots]
        reference_scales = reference[0, :, 512:].reshape(-1, 4)[slots]
        results["combined_k_dequant"] = _measure_layer_tensor(
            dequant(payload[slots], scales),
            dequant(reference_payload[slots], reference_scales),
            LAYER_K_DEQUANT_TOL,
        )
    return results


def _measure_expert_rows(actual, reference, count):
    """Keep one archive observation per slot with independent budgets per valid row."""
    from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import golden as ffn_golden  # noqa: PLC0415

    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return _measure_layer_tensor(actual, reference)
    rows = int(count[0, 0].view("<u8")[0])
    checks = {f"row{row}": ffn_golden.measure(actual[:, row], reference[:, row], "result") for row in range(rows)}
    checks["padding"] = ffn_golden.measure(actual[:, rows:], reference[:, rows:], "exact")
    return dict(passed=all(check["passed"] for check in checks.values()), elements=int(reference.size), checks=checks)


def measure_layer_outputs(inputs, views, expected):
    """Measure layer outputs against the reference in logical shard order."""
    results = {}
    for name, ref in expected.items():
        if name not in views:
            results[name] = dict(passed=False, elements=int(ref.size), reason="missing view")
            continue
        actual = np.stack([views[name][owner] for owner in sorted(views[name])])
        if name == "weights" or "_weight_" in name:
            results[name] = _measure_layer_tensor(actual, ref, LAYER_WEIGHT_TOL)
        elif name.endswith("_result") and inputs.options["layer"] in (20, 24, 25):
            results[name] = _measure_expert_rows(actual, ref, expected[name.replace("_result", "_count")])
        elif name.endswith("_result"):
            results[name] = _measure_layer_tensor(actual, ref, LAYER_RESULT_TOL)
        elif name in ("split_k", "combined_k"):
            results.update(measure_layer_fp4(name, actual, expected, inputs))
        else:
            results[name] = _measure_layer_tensor(actual, ref, None)
    if "split_k" in views and "split_s" in views and "split_k" in expected:
        actual_k = np.stack([views["split_k"][o] for o in sorted(views["split_k"])])
        actual_s = np.stack([views["split_s"][o] for o in sorted(views["split_s"])])
        slots = _new_index_slots(inputs)
        if len(slots) and actual_k.shape == expected["split_k"].shape and actual_s.shape == expected["split_s"].shape:
            results["split_k_dequant"] = _measure_layer_tensor(
                dequant(actual_k[0, slots], actual_s[0, slots]),
                dequant(expected["split_k"][0, slots], expected["split_s"][0, slots]),
                LAYER_K_DEQUANT_TOL,
            )
    return results


def check_layer_precision(
    case, inputs, views, *, separately_checked=(), wse_mhc=False, observations=None, exported=None
):
    expected = layer_reference(inputs, wse_mhc=wse_mhc)
    if exported is not None:
        # L24 binds the default reference for example() and selects WSE mHC for its final check.
        original = layer_reference(inputs) if wse_mhc else expected
        if original.keys() != exported.keys() or any(
            value.dtype != exported[name].dtype
            or value.shape != exported[name].shape
            or value.tobytes() != exported[name].tobytes()
            for name, value in original.items()
        ):
            raise ValueError("native predecessor references differ from the logical layer inputs")
    for name in separately_checked:
        del expected[name]
    results = measure_layer_outputs(inputs, views, expected)
    if observations is not None:
        observations.update(results)
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {res}" for name, res in results.items() if not res["passed"]]
    return errors, sum(res["elements"] for res in results.values())


def layer_reference(inp, *, a5_mla=False, a5_mhc=False, wse_mhc=False, owner_front=False, observations=None):
    from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.golden import layer_sources  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.engram import golden as engram  # noqa: PLC0415

    layer = inp.options["layer"]
    inp, engram_y = engram.apply_to_layer(inp)
    family = layer_sources(layer)[0]
    if family == "swa":
        result = evaluate_swa(inp, observations=observations)
    elif family in ("c2_full", "c2_reuse", "c1_full", "c1_reindex"):
        result = evaluate_recipes(
            inp,
            a5_mla=a5_mla,
            a5_mhc=a5_mhc,
            wse_mhc=wse_mhc,
            owner_front=owner_front,
            observations=observations,
        )
    else:
        result = _evaluate_c1_reuse(inp)
    expected = layer_outputs(inp, result)
    if engram_y is not None:
        expected["engram_y"] = engram_y
    return expected


def layer_outputs(inp, result):
    from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.golden import layer_sources  # noqa: PLC0415

    layer = inp.options["layer"]
    expected = tail_outputs(inp, result)
    (family, _, _) = layer_sources(layer)
    if family.endswith("full") or family == "c1_reindex":
        expected["selected_positions"] = headers(result["ids"], 512)
    if family.endswith("full"):
        expected["compressed_pool"] = result["pool"][None]
        for n in ("split_k", "split_s", "combined_k"):
            expected[n] = np.broadcast_to(result[n], (8, *result[n].shape))
        expected["compressed_pages"] = inp.attention["table"].view("u1").reshape(1, 1, -1)
        expected["combined_pages"] = inp.index["history"][1].view("u1").reshape(1, 1, -1)
        if family == "c2_full":
            expected["c2_state"] = result["carry"].reshape(2, 8, 64).transpose(1, 0, 2)
        else:
            candidates = result.get("candidates")
            if candidates is None:
                candidates = [np.arange((len(row) + 7) // 8) for row in result["ids"]]
            expected["candidate_blocks"] = headers(candidates, 2048)
    return expected


def owner_norm(y, gamma):
    """HC Norm sums two 32-lane halves per owner, then the 80 owners in rank order."""
    halves = (y * y).reshape(8, 80, 2, 32)
    sums = np.add.accumulate(halves, axis=-1)[..., -1]
    total = np.add.accumulate(sums[:, :, 0] + sums[:, :, 1], axis=1)[:, -1:]
    inverse = np.float32(1) / np.sqrt(total * np.float32(1 / 5120) + np.float32(1e-20))
    return bf16((y * inverse) * gamma)


def hc_results(x, pre, fn, gamma, scale, bias, hf32=True, *, attention_cube=None):
    y = bf16((x * pre[:, :, None]).sum(1))
    norm = bf16((y / np.sqrt((y * y).mean(1, keepdims=True) + np.float32(1e-20))) * gamma)
    if attention_cube is not None:
        coeff = attention_coefficients(x, fn, scale, bias, attention_cube)
        return dict(y=y, norm=norm, coefficients=coeff)
    # Scalar reference with a power-of-two step, independent of the bit-mask
    # used by the application when packing the arch35 matrix input.
    exponent = np.frexp(fn)[1]
    step = np.exp2(np.maximum(exponent - 1, -126) - 10, dtype=np.float64)
    if hf32:
        fn = np.copysign(np.floor(np.abs(fn) / step + 0.5) * step, fn).astype(np.float32)
    # Downstream mixed coefficients use the original four streams, while the
    # attention input uses the previous sublayer's pre_mix.
    flat = x.reshape(8, 20480)
    rsqrt = 1 / np.sqrt((flat * flat).mean(axis=-1, keepdims=True) + np.float32(1e-20))
    v = (flat @ fn.reshape(24, -1).T) * rsqrt
    next_pre = 1 / (1 + np.exp(-(v[:, :4] * scale[0] + bias[:4]))) + 1e-6
    post = 2 / (1 + np.exp(-(v[:, 4:8] * scale[1] + bias[4:8])))
    mat = (v[:, 8:] * scale[2] + bias[8:]).reshape(8, 4, 4)
    mat = np.exp(mat - mat.max(2, keepdims=True))
    mat = mat / mat.sum(2, keepdims=True) + 1e-6
    mat /= mat.sum(1, keepdims=True) + 1e-6
    for _ in range(19):
        mat /= mat.sum(2, keepdims=True) + 1e-6
        mat /= mat.sum(1, keepdims=True) + 1e-6
    coeff = np.concatenate((next_pre, post, mat.reshape(8, 16)), axis=1)
    return dict(y=y, norm=norm, coefficients=coeff)


def attention_coefficients(x, fn, scales, bias, cube):
    """Evaluate the 80 contiguous K64 owners in FP32 reduction order."""
    # The projection consumes HF32 weights; a Cube owner uses a high BF16 and a residual BF16.
    step = np.exp2(np.maximum(np.frexp(fn)[1] - 1, -126).astype("f8") - 10)
    weights = np.copysign(np.floor(np.abs(fn) / step + 0.5) * step, fn).astype("f4")
    high = (weights.view("<u4") & np.uint32(0xFFFF0000)).view("<f4")
    low = weights - high

    def sum_lanes(values):
        return np.add.accumulate(values, axis=-1)[..., -1]

    total = np.zeros((8, 24), "f4")
    sum_square = np.zeros((8, 1), "f4")
    for first in range(0, 5120, 64):
        k = slice(first, first + 64)
        subtotal = np.zeros_like(total)
        for stream in range(4):
            values = x[:, stream, None, k]
            if cube:
                hi = sum_lanes(values * high[None, :, stream, k])
                lo = sum_lanes(values * low[None, :, stream, k])
                subtotal += hi + lo
            else:
                terms = values * weights[None, :, stream, k]
                subtotal += sum_lanes(terms[:, :, :32])
                subtotal += sum_lanes(terms[:, :, 32:])
        total += subtotal
        sq = x[:, :, k] ** 2
        terms = (sq[:, 0] + sq[:, 1]) + (sq[:, 2] + sq[:, 3])
        sum_square[:, 0] += sum_lanes(terms[:, :32]) + sum_lanes(terms[:, 32:])

    inv = np.float32(1) / np.sqrt(sum_square * np.float32(1 / 20480) + np.float32(1e-20))
    scale = scales[[0] * 4 + [1] * 4 + [2] * 16]
    # The scalar coefficient epilogue fuses the final multiply and bias add.
    logits = ((total * inv).astype("f8") * scale.astype("f8") + bias.astype("f8")).astype("f4")

    def exp(values):
        return np.exp(values.astype("f8")).astype("f4")

    result = logits.copy()
    result[:, :8] = np.array([1] * 4 + [2] * 4, "f4") / (np.float32(1) + exp(-logits[:, :8]))
    result[:, :4] += np.float32(1e-6)
    matrix = result[:, 8:].reshape(8, 4, 4)
    matrix[:] = exp(matrix - matrix.max(axis=2, keepdims=True))
    matrix[:] = matrix / sum_lanes(matrix)[:, :, None] + np.float32(1e-6)
    for iteration in range(20):
        if iteration:
            matrix[:] = matrix / (sum_lanes(matrix)[:, :, None] + np.float32(1e-6))
        matrix[:] = matrix / (sum_lanes(matrix.transpose(0, 2, 1))[:, None, :] + np.float32(1e-6))
    return result
