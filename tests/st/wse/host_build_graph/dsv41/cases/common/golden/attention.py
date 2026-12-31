# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU arithmetic diagnostic for the deployed FP32 Cube and online FA schedules."""

from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import window_sample as sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import (
    F4,
    bf16,
    decode_fp8,
    mx_decode,
    mx_quantize,
    quantize,
)


def qa_projection(codes, scales, weight, weight_scale):
    activation = mx_decode(codes, scales)
    weight = mx_decode(weight, weight_scale)
    result = np.zeros((len(activation), len(weight)), dtype="<f4")
    for start in range(0, activation.shape[1], 64):
        panel = slice(start, start + 64)
        result += activation[:, panel] @ weight[:, panel].T
    return bf16(result)


def recipes_mx_dot(activation, weight):
    """Project decoded MX operands; weight is [N,K].

    Shared by the WO-B and hc_qa references. The dot product is
    accumulated in double precision and rounded to FP32 once, as ``hc_pre``
    does for its projection, so the result does not depend on the reduction
    order of the host BLAS. No product alignment, truncation or accumulation
    order of a device is modelled.
    """
    activation = np.asarray(activation)
    weight = np.asarray(weight)
    if activation.ndim != 2 or weight.ndim != 2 or activation.shape[1] != weight.shape[1]:
        raise ValueError("incompatible projection operands")
    product = activation.astype(np.float64) @ weight.astype(np.float64).T
    return product.astype(np.float32)


def recipes_wo_a_dot(activation, weight):
    """Project decoded WO-A MX operands with FP32 accumulation.

    WO-A matches the deployed kernel's FP32 K-block rounding, while
    ``recipes_mx_dot`` keeps the deterministic FP64 reference for WO-B and
    hc_qa.
    """
    activation = np.asarray(activation, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    if activation.ndim != 2 or weight.ndim != 2 or activation.shape[1] != weight.shape[1]:
        raise ValueError("incompatible projection operands")
    return activation @ weight.T


def project_kv(activation, codes, scales):
    weight = mx_decode(codes, scales)
    result = np.zeros((len(activation), len(weight)), dtype="<f4")
    for start in range(0, activation.shape[1], 128):
        k = slice(start, start + 128)
        result += panel_dot(activation[:, k], weight[:, k])
    return result


def panel_dot(left, weight):
    """Local MX Cube. Operands are already decoded; weights are [N,K]."""
    if left.ndim != 2 or weight.ndim != 2 or left.shape[1] != weight.shape[1]:
        raise ValueError("incompatible projection operands")
    right = np.ascontiguousarray(weight.T, dtype=np.float32)
    total = np.zeros((len(left), len(weight)), dtype=np.float32)
    for start in range(0, left.shape[1], 128):
        panel = np.zeros_like(total)
        for k in range(start, min(start + 128, left.shape[1])):
            panel += left[:, k, None] * right[k]
        total += panel
    return total


def sharded_dot(left, weight):
    """FP32 SUM follows increasing rank, each owning one contiguous K160."""
    if left.shape[1] != 5120:
        raise ValueError("D83 expects 32 K160 shards")
    total = np.zeros((len(left), len(weight)), dtype=np.float32)
    for start in range(0, 5120, 160):
        total += panel_dot(left[:, start : start + 160], weight[:, start : start + 160])
    return total


def online_attention(q, kv, sinks):
    """Same ordered logical records as FA, independently decoded by its reference."""
    nheads, width = q.shape
    peak = sinks.copy()
    den = np.ones(nheads, dtype=np.float32)
    acc = np.zeros_like(q)
    for key in kv:
        terms = (q * key).reshape(nheads, width // 32, 32)
        tiles = np.add.accumulate(terms, axis=2)[:, :, -1]
        value = np.add.accumulate(tiles, axis=1)[:, -1] * np.float32(width**-0.5)
        new_peak = np.maximum(value, peak)
        old = np.exp((peak - new_peak).astype(np.float64)).astype(np.float32)
        weight = np.exp((value - new_peak).astype(np.float64)).astype(np.float32)
        acc = acc * old[:, None] + key * weight[:, None]
        den = old * den + weight
        peak = new_peak
    return acc * (np.float32(1) / den)[:, None]


def tiled_online_attention(q, pools, sinks):
    """K32 dot products and K128 tiles with BF16 probabilities for PV."""

    split_sparse = len(pools) == 2
    peak = sinks.copy()
    denominator = np.ones_like(sinks)
    accumulator = np.zeros_like(q)
    for pool_index, pool in enumerate(pools):
        for start in range(0, len(pool), 128):
            values = pool[start : start + 128]
            scores = np.empty((len(q), len(values)), dtype=np.float32)
            for j, key in enumerate(values):
                terms = (q * key).reshape(len(q), -1, 32)
                groups = np.add.accumulate(terms, axis=2)[:, :, -1]
                scores[:, j] = np.add.accumulate(groups, axis=1)[:, -1] * np.float32(q.shape[1] ** -0.5)
            next_peak = np.maximum(peak, scores.max(axis=1))
            correction = np.exp((peak - next_peak).astype("f8")).astype("f4")
            probability = np.exp((scores - next_peak[:, None]).astype("f8")).astype("f4")
            partial = np.zeros_like(q)
            for mass, key in zip(bf16(probability).T, values):
                partial += mass[:, None] * key

            if split_sparse:
                # In split_attention the window rank adds the sink before its
                # first visible record. Other ranks start from a zero mass.
                first_window = pool_index == 0 and start == 0
                tile_mass = correction.copy() if first_window else np.zeros_like(sinks)
                for mass in probability.T:
                    tile_mass += mass
                # The scalar merger uses one FP32 rounding for multiply-add.
                denominator = (
                    tile_mass if first_window else (denominator.astype("f8") * correction + tile_mass).astype("f4")
                )
                accumulator = (accumulator.astype("f8") * correction[:, None] + partial).astype("f4")
            else:
                denominator = denominator * correction + np.add.accumulate(probability, axis=1)[:, -1]
                accumulator = accumulator * correction[:, None] + partial
            peak = next_peak
    if split_sparse:
        return accumulator / denominator[:, None]
    return accumulator * (np.float32(1) / denominator)[:, None]


def wo_capture(root):
    """Map the two NZ projection matrices and their MX scales without loading activations."""

    def file(name, shape):
        return np.memmap(root / name, mode="r", dtype="u1", shape=shape)

    return dict(
        wa=file("D99/w_nz.bin", (8, 32, 4096, 32)),
        sa=file("D99/w_scale.bin", (8, 64, 1024, 2)),
        wb=file("D102/w_nz.bin", (160, 8192, 32)),
        sb=file("D102/w_scale.bin", (128, 5120, 2)),
    )


def logical_wo_weights(capture):
    """Convert NZ weights and paired scale bytes to logical projection rows."""
    return dict(
        wa=capture["wa"].transpose(0, 1, 3, 2).reshape(8, 1024, 4096),
        sa=capture["sa"].transpose(0, 2, 1, 3).reshape(8, 1024, 128),
        wb=capture["wb"].transpose(0, 2, 1).reshape(5120, 8192),
        sb=capture["sb"].transpose(1, 0, 2).reshape(5120, 256),
    )


def recipes_wo(x, wa, sa, wb, sb):
    """Concatenate Wo-A's quantized group outputs before the Recipes Wo-B projection.

    WO-A uses the deployed FP32-accumulated projection; WO-B rounds the FP64
    dot product to FP32 once. Wo-A's result is rounded to BF16 and quantized to
    MX32 before the eight groups are concatenated.
    """
    groups = []
    for group in range(8):
        mid = bf16(recipes_wo_a_dot(x[:, group], mx_decode(wa[group], sa[group])))
        groups.append(mx_decode(*quantize(mid, "ocp_e4m3")))
    activation = np.concatenate(groups, axis=1)
    return bf16(recipes_mx_dot(activation, mx_decode(wb, sb)))


def read_bf16(path, shape):
    return (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)


def rotate(values, cos, sin):
    result = values.copy()
    shape = (8,) + (1,) * (values.ndim - 2) + (32,)
    a, b = values[..., 448::2], values[..., 449::2]
    result[..., 448::2] = bf16(a * cos.reshape(shape) - b * sin.reshape(shape))
    result[..., 449::2] = bf16(b * cos.reshape(shape) + a * sin.reshape(shape))
    return result


def window_projection(config, qr, hidden, *, bf16_angles=False):
    root = Path(config["projection"])
    w = np.fromfile(root / "w_nz.bin", "u1").reshape(1024, 1280, 32)
    s = np.fromfile(root / "w_scale.bin", "u1").reshape(20, 32768, 2)
    qr = mx_decode(*quantize(qr, "ocp_e4m3"))
    columns = []
    for rank in range(64):
        weight = w[16 * rank : 16 * (rank + 1)].transpose(0, 2, 1).reshape(512, 1280)
        scales = s[:, 512 * rank : 512 * (rank + 1)].transpose(1, 0, 2).reshape(512, 40)
        columns.append(bf16(panel_dot(qr, mx_decode(weight, scales))))
    cos, sin = [
        np.fromfile(Path(config["rotation"]) / (n + ".bin"), "<f4").reshape(8, 64)[:, ::2] for n in ("cos", "sin")
    ]
    if bf16_angles:
        cos, sin = bf16(cos), bf16(sin)
    q = rotate(np.concatenate(columns, axis=1).reshape(8, 64, 512), cos, sin)
    root = Path(config["kv_projection"])
    w = np.fromfile(root / "w_nz.bin", "u1").reshape(16, 5120, 32).transpose(0, 2, 1).reshape(512, 5120)
    s = np.fromfile(root / "w_scale.bin", "u1").reshape(80, 512, 2).transpose(1, 0, 2).reshape(512, 160)
    w = mx_decode(w, s)
    x = mx_decode(*quantize(hidden, "ocp_e4m3"))
    kv = np.zeros((8, 512), "f4")
    for rank in range(40):
        k = slice(128 * rank, 128 * (rank + 1))
        kv += panel_dot(x[:, k], w[:, k])
    return q, kv, cos, sin


def window_qkv(qr, hidden, wqb, wqb_scale, wkv, wkv_scale, cos, sin):
    q_activation = mx_decode(*quantize(qr, "ocp_e4m3")).astype("f8")
    q = np.empty((len(qr), len(wqb) // 512, 512), dtype="<f4")
    for head in range(q.shape[1]):
        n = slice(512 * head, 512 * (head + 1))
        weight = mx_decode(wqb[n], wqb_scale[n]).astype("f8")
        q[:, head] = bf16(q_activation @ weight.T)
    codes, scales = quantize(hidden, "ocp_e4m3")
    kv = project_kv(mx_decode(codes, scales), wkv, wkv_scale)
    return dict(
        query=rotate(q, bf16(cos), bf16(sin)), kv_sum=kv, kv_projection=bf16(kv), kv_codes=codes, kv_scales=scales
    )


def window_records(kv, gamma, cos, sin, *, norm_eps=1e-20):
    """Encode one record per token before duplicate slots can overwrite earlier tokens."""
    v = bf16(kv)
    v = bf16(v / np.sqrt((v * v).mean(axis=1, keepdims=True) + np.float32(norm_eps)) * gamma)
    codes, scale = mx_quantize(rotate(v, cos, sin))
    return np.concatenate((codes, (scale.astype("<u2") << 7).view("u1")), axis=1)


def update_window(kv, gamma, cos, sin, initial, slots, *, norm_eps=1e-20):
    records = window_records(kv, gamma, cos, sin, norm_eps=norm_eps)
    result = initial.copy()
    result[slots] = records
    return result


def c1_reuse_attention(q, window, visible, sink, pool, table, selected):
    return attend(q, window, visible, sink, pool, table, selected)


def _a5_pv(probability, values):
    # BF16 Cube reduces K16 fragments before accumulating their FP32 results.
    result = np.zeros((len(probability), values.shape[1]), dtype=np.float32)
    for start in range(0, len(values), 16):
        rows = slice(start, start + 16)
        result += (probability[:, rows].astype(np.float64) @ values[rows]).astype(np.float32)
    return result


def recipes_attention_rows(query, pools, sink, *, a5_mla=False):
    """Run Decode Sparse MLA over window tiles followed by compressed tiles."""
    peak = sink[:, None].copy()
    denominator = np.ones_like(peak)
    accumulated = np.zeros_like(query)
    scale = np.float32(query.shape[-1] ** -0.5)
    for pool in pools:
        for start in range(0, len(pool), 128):
            values = pool[start : start + 128]
            # BF16 Cube reduces each K16 product group before FP32 accumulation.
            products = query[:, None, :] * values
            fragments = products.reshape(len(query), len(values), -1, 16)
            partial = fragments.sum(axis=-1, dtype=np.float64).astype(np.float32)
            scores = np.add.accumulate(partial, axis=-1)[..., -1] * scale
            next_peak = np.maximum(peak, scores.max(axis=1, keepdims=True))
            # A5 MLA reduces the entire masked vector for max. Inactive lanes
            # contribute zero to max only, never to probability mass or PV.
            if a5_mla and len(values) < 128:
                next_peak = np.maximum(next_peak, 0)
            # Round exp to FP32 once. A one-ULP difference can flip BF16 probabilities.
            correction = np.exp((peak - next_peak).astype(np.float64)).astype(np.float32)
            probability = np.exp((scores - next_peak).astype(np.float64)).astype(np.float32)
            denominator = denominator * correction + probability.sum(axis=1, keepdims=True)
            weights = bf16(probability)
            pv = _a5_pv(weights, values) if a5_mla else weights @ values
            accumulated = accumulated * correction + pv
            peak = next_peak
    return bf16(accumulated / denominator)


def attend(q, window, visible, sink, pool=None, table=None, selected=None, *, mode="online"):
    if mode not in ("online", "a5_mla"):
        raise ValueError(f"unknown attention mode {mode!r}")
    val = decode_fp8(window[:, :512]).reshape(-1, 16, 32)
    scale = (window[:, 512:].copy().view("<u2").astype("<u4") << 16).view("<f4")
    win = bf16(val * scale[:, :, None]).reshape(-1, 512)
    result = np.empty_like(q)
    for t in range(8):
        idx = visible[t]
        pools = [win[idx[idx >= 0]]]
        if pool is not None:
            ids = selected[t]
            packed = pool[128 * table[ids // 128] + ids % 128]
            codes = packed[:, :256]
            nib = np.stack((codes & 15, codes >> 4), axis=-1)
            scales = (packed[:, 256:].copy().view("<u2").astype("<u4") << 16).view("<f4")
            pools.append(bf16(F4[nib].reshape(-1, 32, 16) * scales[:, :, None]).reshape(-1, 512))
        result[t] = recipes_attention_rows(q[t], pools, sink, a5_mla=mode == "a5_mla")
    return result


def wo(config, fa, cos, sin):
    root = Path(config["capture_root"])
    x = rotate(fa, cos, -sin).reshape(8, 8, 4096)
    weights = logical_wo_weights(wo_capture(root))
    decoded = mx_decode(*quantize(x, "ocp_e4m3"))
    return recipes_wo(decoded, **weights)


def run_mixed_quant_sparse_mla(
    engine,
    inputs,
    *,
    ori_indices,
    cmp_indices,
    seqused_ori_kv,
    seqused_cmp_kv,
    pass_seqused_to_metadata=False,
):
    """Run mixed_quant_sparse_flash_mla with caller-supplied bounds, tables and selection."""
    torch = engine.torch
    tokens, heads, dim = inputs["q"].shape
    window = engine.tensor(inputs["window"].reshape(-1, 128, 1, 544))
    pool = engine.tensor(inputs["pool"].reshape(-1, 128, 1, 320))
    ori = ori_indices.reshape(tokens, 1, -1)
    cmp_t = (
        cmp_indices.reshape(tokens, 1, -1).to(torch.int32)
        if hasattr(cmp_indices, "to")
        else engine.tensor(cmp_indices.reshape(tokens, 1, -1), torch.int32)
    )
    ori_lengths = engine.tensor((ori >= 0).sum(-1), torch.int32)
    cmp_lengths = (cmp_t >= 0).sum(-1).to(torch.int32)
    cu = engine.tensor(np.arange(tokens + 1), torch.int32)
    tables = torch.ops.cann_ops_transformer.ds41
    metadata_kwargs = dict(
        ori_topk_length=ori_lengths,
        cmp_topk_length=cmp_lengths,
        cu_seqlens_q=cu,
        num_heads_q=heads,
        num_heads_kv=1,
        head_dim=dim,
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    )
    if pass_seqused_to_metadata:
        metadata_kwargs.update(seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=seqused_cmp_kv)
    metadata = tables.mixed_quant_sparse_flash_mla_metadata(**metadata_kwargs).to(window.device)
    cmp_table = inputs["table"]
    value, _ = tables.mixed_quant_sparse_flash_mla(
        q=engine.tensor(inputs["q"], torch.bfloat16),
        ori_kv=window,
        cmp_kv=pool,
        ori_sparse_indices=engine.tensor(ori, torch.int32),
        cmp_sparse_indices=cmp_t,
        ori_block_table=engine.tensor(np.broadcast_to(np.arange(len(window)), (tokens, len(window))), torch.int32),
        cmp_block_table=engine.tensor(np.broadcast_to(cmp_table, (tokens, len(cmp_table))), torch.int32),
        cu_seqlens_q=cu,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        ori_topk_length=ori_lengths,
        cmp_topk_length=cmp_lengths,
        sinks=engine.tensor(inputs["sink"]),
        quant_mode=1,
        softmax_scale=dim**-0.5,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=False,
        metadata=metadata,
    )
    return engine.host(value)


def execute(engine, inputs):
    torch = engine.torch
    tokens = len(inputs["q"])
    ori = inputs["visible"].reshape(tokens, 1, -1)
    cmp_ids = inputs["ids"].reshape(tokens, 1, -1)
    # The fixture indexes the whole logical pool. Give the kernel its bounds,
    # including valid locations that do not appear in this token's Top-K.
    ori_span = engine.tensor(np.maximum(ori.max(axis=(1, 2)) + 1, 1), torch.int32)
    cmp_span = engine.tensor(np.maximum(cmp_ids.max(axis=(1, 2)) + 1, 1), torch.int32)
    attention = run_mixed_quant_sparse_mla(
        engine,
        inputs,
        ori_indices=ori,
        cmp_indices=cmp_ids,
        seqused_ori_kv=ori_span,
        seqused_cmp_kv=cmp_span,
    )
    return {"attention": attention}, {}


def cache_sample(root):
    return dict(
        table=np.load(root / "cmp_block_table.npy").ravel().astype("<u4"),
        pool=np.load(root / "cmp_kv.npy").reshape(-1, 320),
    )


def make_sample(directory):
    root = generated(directory)
    q, window, visible, sink = sample(dict(swa_sample=str(root)))
    raw = np.load(root / "cmp_sparse_indices.npy").reshape(8, 512)
    ids = [row[row >= 0].astype("<i4") for row in raw]
    counts = np.load(root / "cmp_topk_length.npy").reshape(8)
    np.testing.assert_array_equal(counts, [len(row) for row in ids])
    return dict(
        q=q,
        window=window,
        visible=visible,
        sink=sink.ravel(),
        ids=ids,
        **cache_sample(root),
    )


def result(inputs):
    q = (inputs["q"].astype("<u4") << 16).view("<f4")
    fa = attend(q, inputs["window"], inputs["visible"], inputs["sink"], inputs["pool"], inputs["table"], inputs["ids"])
    return fa


def reuse_inputs(case, ratio):
    inputs = make_sample("c2" if ratio == 2 else "c1")
    if case == "full_640":
        rng = np.random.default_rng(4128)
        ids = [rng.permutation(512).astype("<i4") for _ in range(8)]
        pool = np.tile(inputs["pool"], (512 // len(inputs["pool"]) + 1, 1))[:512].copy()
        inputs.update(
            ids=ids,
            pool=pool,
            table=np.array([2, 0, 3, 1], "<u4"),
            visible=np.tile(np.arange(128, dtype="<i4"), (8, 1)),
        )
    return inputs
