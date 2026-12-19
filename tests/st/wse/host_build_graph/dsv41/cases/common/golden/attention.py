# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical window and two-level output projections on the fixed BS=8 inputs."""

from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.common.topology import FA_GROUPS

from .cann_attention import attention_rows
from .numerics import F4, bf16, decode_fp8, mx_decode, mx_quantize
from .projection import grouped_wo_logical, panel_dot, project_kv, recipes_mx_dot, recipes_wo
from .quant import quantize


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
    if mode not in ("online", "a5_mla", "dense"):
        raise ValueError(f"unknown attention mode {mode!r}")
    val = decode_fp8(window[:, :512]).reshape(-1, 16, 32)
    scale = (window[:, 512:].copy().view("<u2").astype("<u4") << 16).view("<f4")
    win = bf16(val * scale[:, :, None]).reshape(-1, 512)
    result = np.empty_like(q)
    for t in range(8):
        idx = visible[t]
        if pool is None:
            # Split window slots before dropping padding to preserve each lane's prefix peak.
            pools = [win[part[part >= 0]] for part in np.array_split(idx, len(FA_GROUPS[0]))]
        else:
            pools = [win[idx[idx >= 0]]]
            ids = selected[t]
            packed = pool[128 * table[ids // 128] + ids % 128]
            codes = packed[:, :256]
            nib = np.stack((codes & 15, codes >> 4), axis=-1)
            scales = (packed[:, 256:].copy().view("<u2").astype("<u4") << 16).view("<f4")
            pools.append(bf16(F4[nib].reshape(-1, 32, 16) * scales[:, :, None]).reshape(-1, 512))
        if mode == "dense":
            result[t] = attention_rows(q[t], np.concatenate(pools), sink)
        else:
            result[t] = recipes_attention_rows(q[t], pools, sink, a5_mla=mode == "a5_mla")
    return result


def wo(config, fa, cos, sin):
    root = Path(config["capture_root"])
    x = rotate(fa, cos, -sin).reshape(8, 8, 4096)
    wa = np.fromfile(root / "D99/w_nz.bin", "u1").reshape(8, 32, 4096, 32)
    sa = np.fromfile(root / "D99/w_scale.bin", "u1").reshape(8, 64, 1024, 2)
    wb = np.fromfile(root / "D102/w_nz.bin", "u1").reshape(160, 8192, 32)
    sb = np.fromfile(root / "D102/w_scale.bin", "u1").reshape(128, 5120, 2)
    return grouped_wo(mx_decode(*quantize(x, "ocp_e4m3")), wa, sa, wb, sb, widths=(128,) * 8)


def wo_recipes(config, fa, cos, sin, *, project=recipes_mx_dot):
    root = Path(config["capture_root"])
    x = rotate(fa, cos, -sin).reshape(8, 8, 4096)
    wa = np.fromfile(root / "D99/w_nz.bin", "u1").reshape(8, 32, 4096, 32)
    sa = np.fromfile(root / "D99/w_scale.bin", "u1").reshape(8, 64, 1024, 2)
    wb = np.fromfile(root / "D102/w_nz.bin", "u1").reshape(160, 8192, 32)
    sb = np.fromfile(root / "D102/w_scale.bin", "u1").reshape(128, 5120, 2)
    wa = wa.transpose(0, 1, 3, 2).reshape(8, 1024, 4096)
    sa = sa.transpose(0, 2, 1, 3).reshape(8, 1024, 128)
    wb = wb.transpose(0, 2, 1).reshape(5120, 8192)
    sb = sb.transpose(1, 0, 2).reshape(5120, 256)
    return recipes_wo(mx_decode(*quantize(x, "ocp_e4m3")), wa, sa, wb, sb, project=project)


def grouped_wo(x, wa, sa, wb, sb, *, widths=None):
    """Adapt NZ captures to the logical grouped WO reference."""
    wa = wa.transpose(0, 1, 3, 2).reshape(8, 1024, 4096)
    sa = sa.transpose(0, 2, 1, 3).reshape(8, 1024, 128)
    wb = wb.transpose(0, 2, 1).reshape(5120, 8192)
    sb = sb.transpose(1, 0, 2).reshape(5120, 256)
    return grouped_wo_logical(x, wa, sa, wb, sb, widths=widths)
