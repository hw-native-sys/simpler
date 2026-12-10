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

from tests.st.wse.host_build_graph.dsv41.reference.cann_attention import attention_rows

from .numerics import F4, bf16, decode_fp8, mx_decode, mx_quantize
from .projection import panel_dot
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


def window_projection(config, qr, hidden):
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


def update_window(kv, gamma, cos, sin, initial, slots):
    v = bf16(kv)
    v = bf16(v / np.sqrt((v * v).mean(axis=1, keepdims=True) + np.float32(1e-20)) * gamma)
    codes, scale = mx_quantize(rotate(v, cos, sin))
    records = np.concatenate((codes, (scale.astype("<u2") << 7).view("u1")), axis=1)
    result = initial.copy()
    result[slots] = records
    return result


def attend(q, window, visible, sink, pool, table, selected):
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
        result[t] = attention_rows(q[t], np.concatenate(pools), sink)
    return result


def wo(config, fa):
    root = Path(config["capture_root"])
    cos, sin = [np.fromfile(root / "D96" / (n + ".bin"), "<f4").reshape(8, 64)[:, ::2] for n in ("cos", "sin")]
    x = rotate(fa, cos, sin).reshape(8, 8, 4096)
    wa = np.fromfile(root / "D99/w_nz.bin", "u1").reshape(8, 32, 4096, 32)
    sa = np.fromfile(root / "D99/w_scale.bin", "u1").reshape(8, 64, 1024, 2)
    wb = np.fromfile(root / "D102/w_nz.bin", "u1").reshape(160, 8192, 32)
    sb = np.fromfile(root / "D102/w_scale.bin", "u1").reshape(128, 5120, 2)
    return grouped_wo(mx_decode(*quantize(x, "ocp_e4m3")), wa, sa, wb, sb, widths=(128,) * 8)


def grouped_wo(x, wa, sa, wb, sb, *, widths=None, state=None):
    """WO-A K128 panels, contiguous MX32 groups and ordered WO-B partial sums."""
    widths = (128,) * 8 if widths is None else widths
    if sum(widths) != 1024 or min(widths) <= 0:
        raise ValueError("WO shards must cover one full 1024-column group")
    total = np.zeros((8, 5120), dtype=np.float32)
    mids = []
    if state is not None:
        state["codes"], state["scales"] = [], []
    for group in range(8):
        weight = mx_decode(
            wa[group].transpose(0, 2, 1).reshape(1024, 4096), sa[group].transpose(1, 0, 2).reshape(1024, 128)
        )
        mid = bf16(panel_dot(x[:, group], weight))
        mids.append(mid)
        codes, scales = quantize(mid, "ocp_e4m3")
        if state is not None:
            state["codes"].append(codes.copy())
            state["scales"].append(scales.copy())
        hidden = mx_decode(codes, scales)
        k = slice(1024 * group, 1024 * (group + 1))
        scale_rows = slice(16 * group, 16 * (group + 1))
        weight = mx_decode(
            wb[:, k].transpose(0, 2, 1).reshape(5120, 1024),
            sb[scale_rows].transpose(1, 0, 2).reshape(5120, 32),
        )
        first = 0
        for width in widths:
            end = first + width
            total += panel_dot(hidden[:, first:end], weight[:, first:end])
            first = end
    if state is not None:
        state["fp32_total"] = total.copy()
    return bf16(total), np.stack(mids)
