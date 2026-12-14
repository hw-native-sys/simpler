# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end CPU evaluation. Source weights, EP itinerary and incoming cache are logical inputs."""

from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.layers.sources import layer_sources

from .attention import attend, c1_reuse_attention, read_bf16, update_window, window_projection, wo
from .expert_projection import expert_outputs
from .experts import route_capacity
from .gate import gate_reference
from .index_encoding import fp4_pack
from .index_projection import latent, norm
from .index_search import main_cache_encoding
from .mix import hc_results
from .numerics import bf16, mx_decode
from .quant import quantize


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
    ratio, start, seed = cfg["index_ratio"], cfg["index_start"], cfg["index_seed"]  # noqa: F841
    _, _, _, wk, wg, gamma, state, _ = sample["operands"]
    pooled, carry = latent(dict(x=hidden, wk=wk, wg=wg, state=state, start=start, ratio=ratio))
    y = norm(pooled, gamma)
    table, pool = attention["table"], attention["pool"]
    key_records = None
    if cfg.get("layer") == 20:
        # L20 uses BF16 Hadamard key projection; main-cache encoding consumes
        # the Compressor latent.
        from .k_reference import wk_partial, postprocess, quantize_k, sylvester, decode  # noqa: PLC0415, I001
        from .weights_reference import sum_partials  # noqa: PLC0415

        _, _, wk, gamma, cs, _, _ = sample["history"]
        reduced = sum_partials(wk_partial(y[:, b : b + 64], wk[:, b : b + 64]) for b in range(0, 512, 64))
        ht = decode(cfg["li_hadamard_transpose"]) if "li_hadamard_transpose" in cfg else sylvester().T
        _, _, _, output = postprocess(
            reduced, gamma, np.repeat(cs[:, :, 1], 2, axis=1), np.repeat(cs[:, :, 0], 2, axis=1), ht
        )
        key_records = quantize_k(output)
    updated = updated_cache(y, ratio, start, table, pool, sample["history"], key_records=key_records)
    return dict(updated, carry=carry)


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


def evaluate(inputs, *, attend=attend):
    cfg = inputs.options
    layer = cfg["layer"]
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
    if layer == 0:
        visible, sink = inputs.sliding
        pool = None
        table = None
        ids = None
    else:
        visible = inputs.attention["visible"]
        table = inputs.attention["table"]
        sink = inputs.attention["sink"]
        if layer in (2, 20):
            updated = source_cache(cfg, mix["norm"], inputs.attention, inputs.index)
            outputs.update(updated)
            pool = updated["pool"]
            # The complete visible set for these histories fits within 512 slots.
            ids = [np.arange((cfg["index_start"] + t + 1) // cfg["index_ratio"], dtype="<i4") for t in range(8)]
        else:
            pool = inputs.incoming["pool"]
            if layer == 24:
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
    attention, _ = wo(cfg, fa, cs, sn)
    coeff = mix["coefficients"]
    comb = coeff[:, 8:].reshape(8, 4, 4)
    combined = x[:, 0, None, :] * comb[:, 0, :, None]
    for j in range(1, 4):
        combined += x[:, j, None, :] * comb[:, j, :, None]
    z = bf16(combined + attention[:, None, :] * coeff[:, 4:8, None])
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


def evaluate_experts(inputs, hidden, choices, weights):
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
        projection_bf16=False,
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


def layer_reference(inp):
    layer = inp.options["layer"]
    result = evaluate(inp, attend=c1_reuse_attention if layer == 25 else attend)
    expected = tail_outputs(inp, result)
    if layer == 0:
        return expected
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
            expected["candidate_blocks"] = headers([np.arange((len(row) + 7) // 8) for row in result["ids"]], 2048)
    return expected
