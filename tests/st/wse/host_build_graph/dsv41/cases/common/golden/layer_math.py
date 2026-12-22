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
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.layers.sources import layer_sources

from ...ffn import golden as ffn_golden
from ...layers.production_moe import moe_outputs
from . import remote_experts
from .attention import attend, c1_reuse_attention, read_bf16, rotate, update_window, window_projection, wo
from .cann_hc import RMS_NORM_EPS, hc_post, hc_pre, recipes_rms_norm
from .expert_projection import decoded_weight, expert_outputs
from .experts import route_capacity
from .gate import gate_reference, select_from_logits
from .index_encoding import fp4_pack
from .index_projection import fused_query_packet, latent, norm
from .index_search import dequant, main_cache_encoding, position_scores
from .mix import attention_coefficients, hc_results
from .numerics import bf16, mx_decode, mx_quantize, rms_norm, round_fp64_to_bf16
from .quant import quantize
from .weights_reference import from_bf16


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


def source_cache(cfg, hidden, attention, sample):
    ratio, start = cfg["index_ratio"], cfg["index_start"]
    family, _, _ = layer_sources(cfg["layer"])
    _, _, _, wk, wg, gamma, state, _ = sample["operands"]
    pooled, carry = latent(dict(x=hidden, wk=wk, wg=wg, state=state, start=start, ratio=ratio))
    y = norm(pooled, gamma)
    table, pool = attention["table"], attention["pool"]
    key_records = None
    if family == "c1_full":
        wk, gamma, cs = sample["history"][2:5]
        key_records = index_key_records(y, wk, gamma, cs, cfg)
    updated = updated_cache(y, ratio, start, table, pool, sample["history"], key_records=key_records)
    return dict(updated, carry=carry)


def index_key_projection(y, wk, gamma, cs, options):
    from .k_reference import decode, postprocess, sylvester, wk_partial  # noqa: PLC0415
    from .weights_reference import sum_partials  # noqa: PLC0415

    matrix = options.get("li_hadamard_transpose")
    ht = (
        decode(matrix)
        if matrix is not None
        else (sylvester().T if options.get("index_transform") == "hadamard" else None)
    )
    reduced = sum_partials(wk_partial(y[:, b : b + 64], wk[:, b : b + 64]) for b in range(0, 512, 64))
    cs = np.asarray(cs)[: len(y)]
    _, _, _, output = postprocess(
        reduced, gamma, np.repeat(cs[:, :, 1], 2, axis=1), np.repeat(cs[:, :, 0], 2, axis=1), ht
    )
    return output


def fused_key_projection(y, wk, gamma, cs):
    projected = bf16(y.astype(np.float64) @ wk.astype(np.float64).T)
    key = rms_norm(projected, gamma, eps=RMS_NORM_EPS)
    cos, sin = (cs[: len(key), :, i] for i in (0, 1))
    even, odd = key[:, -64::2].copy(), key[:, -63::2].copy()
    key[:, -64::2] = bf16(even * cos - odd * sin)
    key[:, -63::2] = bf16(odd * cos + even * sin)
    return key


def index_key_records(y, wk, gamma, cs, options):
    output = index_key_projection(y, wk, gamma, cs, options)
    if "li_hadamard_transpose" in options or options.get("index_transform") == "hadamard":
        from .k_reference import quantize_k  # noqa: PLC0415

        return quantize_k(output)
    return fp4_pack(output)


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


def evaluate(inputs):
    cfg = inputs.options
    layer = cfg["layer"]
    family, _, _ = layer_sources(layer)
    cache_dir = Path(cfg.get("rotated_cache_by_layer", {}).get(str(layer), cfg["cache_capture"]))
    x, mix, qa, qr = front(cfg, inputs.front)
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
    if family == "swa":
        visible, sink = inputs.sliding
        pool = None
        table = None
        ids = None
    else:
        visible = inputs.attention["visible"]
        table = inputs.attention["table"]
        sink = inputs.attention["sink"]
        if family == "c1_full":
            updated = source_cache(cfg, mix["norm"], inputs.attention, inputs.index)
            outputs.update(updated)
            pool = updated["pool"]
            # For these signed short histories the entire visible set fits the 512 slots.
            ids = [np.arange((cfg["index_start"] + t + 1) // cfg["index_ratio"], dtype="<i4") for t in range(8)]
        else:
            pool = inputs.incoming["pool"]
            if family == "c1_reindex":
                candidates = inputs.incoming["candidates"]
                lengths = inputs.incoming["lengths"]
                ids = [
                    np.array(
                        sorted(
                            i
                            for block in candidates[t, : lengths[t]]
                            for i in range(int(block) * 8, min(int(block) * 8 + 8, cfg["index_start"] + t + 1))
                        ),
                        dtype="<i4",
                    )
                    for t in range(8)
                ]
            else:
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
    outputs.update(evaluate_experts(inputs, hidden, choices, weights))
    outputs.update(post_z=z, ffn_coeff=post["coefficients"])
    return outputs


def evaluate_experts(inputs, hidden, choices, weights, *, projection_bf16=False):
    cfg = inputs.options
    mapped = []
    for slot, itinerary in enumerate(cfg["slot_rows"]):
        route = [(rank, token) for rank, token in itinerary]
        if slot == 3:
            mapped.append(route)
            continue
        current = [(r, t) for r, t in route if r or slot in choices[t]]
        current += [(0, t) for t in range(8) if (0, t) not in route and slot in choices[t]]
        mapped.append(current)
    rows = expert_outputs(
        cfg.get("expert_seed", 41112),
        hidden,
        "ocp_e4m3",
        "ocp_e4m3",
        local_routes=True,
        slot_maps=mapped,
        weights=inputs.expert_weights,
        external=inputs.tensors["ep"].data,
        projection_bf16=projection_bf16,
    )
    return dict(expert=list(rows), mapping=mapped, choices=choices, weights=weights, dispatch_input=hidden)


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
    from .k_reference import decode, sylvester  # noqa: PLC0415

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
    from .k_reference import decode, sylvester  # noqa: PLC0415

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
        from .retrieval import ordered_ids  # noqa: PLC0415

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


def _recipes_expert_outputs(seed, shared, slot_maps, weights, external):
    fixture_columns = np.diff(16 * (320 * np.arange(37) // 36))
    for slot in range(4):
        route = np.asarray(slot_maps[slot], dtype=np.int32).reshape(-1, 2)
        if not len(route):
            yield np.empty((0, 5120), np.float32)
            continue
        x = shared[route[:, 1]] if slot == 3 else external[route[:, 0], route[:, 1]].copy()
        if slot < 3:
            local = route[:, 0] == 0
            x[local] = shared[route[local, 1]]
        inp = mx_decode(*quantize(x, "ocp_e4m3")).astype(np.float64)
        w_gate = np.concatenate([decoded_weight(weights, seed, slot, j, 0, 64, 5120) for j in range(36)], axis=0)
        w_up = np.concatenate([decoded_weight(weights, seed, slot, j, 1, 64, 5120) for j in range(36)], axis=0)
        w_down = np.concatenate(
            [decoded_weight(weights, seed, slot, j, 2, int(w), 2304) for j, w in enumerate(fixture_columns)], axis=0
        )
        # Gate/Up grouped matmul publishes BF16. An intermediate FP32 cast
        # can turn a near-midpoint result into a tie before SwiGLU.
        gate = np.minimum(round_fp64_to_bf16(inp @ w_gate.astype(np.float64).T), np.float32(10.0))
        up = np.clip(round_fp64_to_bf16(inp @ w_up.astype(np.float64).T), np.float32(-10.0), np.float32(10.0))
        with np.errstate(over="ignore"):
            hidden = (gate / (np.float32(1.0) + np.exp(-gate))) * up
        # Matches cann-recipes-infer swiglu_group_quant(quant_mode=1, round_scale=True, clamp_limit=10.0).
        hq, hs = mx_quantize(hidden, round_input=False)
        yield bf16((mx_decode(hq, hs).astype(np.float64) @ w_down.astype(np.float64).T).astype(np.float32))


def recipes_routes(cfg, choices):
    mapped = []
    for slot, itinerary in enumerate(cfg["slot_rows"]):
        route = [(rank, token) for rank, token in itinerary]
        if slot == 3:
            mapped.append(route)
            continue
        current = [(r, t) for r, t in route if r or slot in choices[t]]
        current += [(0, t) for t in range(8) if (0, t) not in route and slot in choices[t]]
        mapped.append(current)
    return mapped


def evaluate_recipes(inputs, *, a5_mla=False, a5_mhc=False, wse_mhc=False, observations=None):
    """End-to-end Recipes evaluation for C2 Full and Reuse, C1 Full and C1 Reindex."""
    cfg = inputs.options
    layer = cfg["layer"]
    cache_dir = Path(cfg.get("rotated_cache_by_layer", {}).get(str(layer), cfg["cache_capture"]))
    x, pre, fn, gamma, scale, bias, w, ws = inputs.front[0]
    family, _, _ = layer_sources(layer)
    reuse = family == "c2_reuse"
    mix = _recipes_hc_pre_rms(x, pre, fn, gamma, scale, bias, a5_mhc=a5_mhc)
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
    if family in ("c1_full", "c1_reindex"):
        if observations is not None:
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
    elif not reuse:
        mapped = recipes_routes(cfg, choices)
        rows = _recipes_expert_outputs(
            cfg.get("expert_seed", 41112), hidden, mapped, inputs.expert_weights, inputs.tensors["ep"].data
        )
        outputs.update(expert=list(rows), mapping=mapped)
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


def layer_reference(inp, *, a5_mla=False, a5_mhc=False, wse_mhc=False, observations=None):
    layer = inp.options["layer"]
    engram_y = None
    if getattr(inp, "engram", None) is not None:
        from . import engram as engram_golden  # noqa: PLC0415

        operands, qr_gamma = inp.front
        x = operands[0]
        x = np.asarray(x if isinstance(x, np.ndarray) else getattr(x, "data", x))
        if x.dtype.kind == "u" and x.dtype.itemsize == 2:
            x = from_bf16(x)
        mask = np.asarray(inp.engram["image_mask"])
        if mask.shape != (engram_golden.TOKENS,) or mask.dtype != np.bool_:
            raise ValueError("Expected boolean image mask [8]")
        if mask.all():
            residual = bf16(x)
            engram_y = engram_golden.residual_shards(residual)
        else:
            engram_y = engram_golden.reference(dict(inp.engram, x=x))["y"]
            shards = engram_y.reshape(engram_golden.OWNERS, *x.shape[:2], engram_golden.SHARD)
            residual = shards.transpose(1, 2, 0, 3).reshape(x.shape)
        inp = replace(inp, front=((residual, *operands[1:]), qr_gamma))
    family, _, _ = layer_sources(layer)
    if family in ("c2_full", "c2_reuse", "c1_full", "c1_reindex"):
        result = evaluate_recipes(
            inp,
            a5_mla=a5_mla,
            a5_mhc=a5_mhc,
            wse_mhc=wse_mhc,
            observations=observations,
        )
    else:
        result = evaluate(inp)
    if family == "c2_reuse":
        result.update(
            evaluate_experts(inp, result["dispatch_input"], result["choices"], result["weights"], projection_bf16=True)
        )
    expected = layer_outputs(inp, result)
    if engram_y is not None:
        expected["engram_y"] = engram_y
    return expected


def layer_outputs(inp, result):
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
