# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Synthetic V4.1 window + TopK cache inputs for the 120-core FA layout."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import attend
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.inputs import Inputs, Tensor

QUERIES = 8
HEADS = 64
HEAD_DIM = 512
WINDOW_ROWS = 128
CACHE_ROWS = 640
TOPK = 512
HEADS_PER_GROUP = 32


def _e2m1(x):
    v = np.abs(np.asarray(x, dtype="<f4"))
    n = np.where(
        v <= 0.25,
        0,
        np.where(
            v < 0.75,
            1,
            np.where(
                v <= 1.25,
                2,
                np.where(
                    v < 1.75,
                    3,
                    np.where(
                        v <= 2.5,
                        4,
                        np.where(v < 3.5, 5, np.where(v <= 5.0, 6, 7)),
                    ),
                ),
            ),
        ),
    )
    return (n | ((np.asarray(x) < 0).astype(np.uint8) << 3)).astype(np.uint8)


def _quantize_window(window):
    codes, scales = mx_quantize(window)
    record = np.empty((window.shape[0], HEAD_DIM + HEAD_DIM // 32 * 2), np.uint8)
    record[:, :HEAD_DIM] = codes
    record[:, HEAD_DIM:] = (scales.astype("<u2") << 7).view(np.uint8).reshape(window.shape[0], HEAD_DIM // 32 * 2)
    return record


def _quantize_cache(cache):
    x = np.asarray(cache, dtype="<f4")
    bits = (bf16(x).view("<u4") >> 16).astype("<u2")
    rows = x.shape[0]
    groups = HEAD_DIM // 16
    record = np.empty((rows, HEAD_DIM // 2 + groups * 2), np.uint8)
    for g in range(groups):
        chunk = bits[:, 16 * g : 16 * g + 16]
        emax = ((chunk >> 7) & 255).max(axis=1)
        scale = np.where(
            emax == 255,
            np.uint16(0x7F81),
            np.where(emax > 2, (emax.astype("<u2") - 2) << 7, np.uint16(0)),
        )
        inv_bits = (np.uint16(0x7F00) - scale).astype("<u2")
        inv = (inv_bits.astype("<u4") << 16).view("<f4")
        values = ((chunk.astype("<u4") << 16).view("<f4")) * inv[:, None]
        codes = _e2m1(values)
        record[:, 8 * g : 8 * g + 8] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        record[:, HEAD_DIM // 2 + 2 * g : HEAD_DIM // 2 + 2 * g + 2] = scale.view(np.uint8).reshape(rows, 2)
    return record


def _case(case):
    if case in ("dense128", "rounding_sink"):
        return 42001, 0, 0
    if case == "hybrid640":
        return 42002, CACHE_ROWS, TOPK
    raise ValueError("unknown sparse_attn case: " + str(case))


def make_inputs(case):
    seed, cache_rows, topk = _case(case)
    rng = np.random.default_rng(seed)
    q = bf16(rng.normal(0.0, 0.5, (QUERIES, HEADS, HEAD_DIM)).astype("<f4"))
    window = _quantize_window(bf16(rng.normal(0.0, 0.5, (WINDOW_ROWS, HEAD_DIM)).astype("<f4")))
    cache = (
        _quantize_cache(bf16(rng.normal(0.0, 0.5, (cache_rows, HEAD_DIM)).astype("<f4")))
        if cache_rows
        else np.zeros((0, HEAD_DIM // 2 + HEAD_DIM // 16 * 2), np.uint8)
    )
    sink = rng.uniform(-0.5, 0.5, HEADS).astype("<f4")
    window_slots = np.tile(np.arange(WINDOW_ROWS, dtype="<i4"), (QUERIES, 1))
    cache_ids = np.full((QUERIES, topk), -1, "<i4")
    table = np.arange(cache_rows // 128, dtype="<u4")[::-1].copy()
    if case == "rounding_sink":
        q.fill(0)
        sink.fill(0)
        values = np.ones((WINDOW_ROWS, HEAD_DIM), dtype="<f4")
        values[32] = 4
        window = _quantize_window(values)
        window_slots.fill(-1)
        window_slots[:, 0] = 0
        window_slots[:, 32] = 32
        window_slots[-1].fill(-1)
    if topk:
        for query in range(QUERIES):
            cache_ids[query] = rng.permutation(cache_rows)[:topk]
    return Inputs(
        q=Tensor(("query", "head", "dim"), q, "bf16"),
        window=Tensor(("slot", "byte"), window, "u8"),
        window_slots=Tensor(("query", "position"), window_slots, "i32"),
        cache=Tensor(("slot", "byte"), cache, "u8"),
        cache_ids=Tensor(("query", "position"), cache_ids, "i32"),
        table=Tensor(("page",), table, "u32"),
        sink=Tensor(("head",), sink, "fp32"),
    )


def reference(inputs):
    q = inputs["q"].data.astype("<f4")
    window = inputs["window"].data
    visible = inputs["window_slots"].data
    sink = inputs["sink"].data
    cache_ids = inputs["cache_ids"].data
    cache = inputs["cache"].data
    pool = cache if cache.shape[0] else None
    selected = cache_ids if cache_ids.shape[1] else None
    table = inputs["table"].data if cache.shape[0] else None
    result = attend(q, window, visible, sink, pool, table, selected)
    return dict(attention=result.reshape(16, HEADS_PER_GROUP, HEAD_DIM))
