# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""B=1, T=8 sliding window with paged inputs and independent CPU references."""

import hashlib
import json

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import attend
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import bf16_bits
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, encode_fp8
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import Inputs, Tensor


def _root():
    return generated("swa")


def _bf16(x):
    bits = x.astype("f4").view("u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view("f4")


def make_inputs(case):
    root = _root()
    hashes = json.loads((root / "sample.json").read_text())["hashes"]

    def read(name):
        path = root / (name + ".npy")
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"changed SWA input: {name}")
        return np.load(path, allow_pickle=False)

    slots = read("ori_sparse_indices").reshape(8, 128).copy()
    valid = slots >= 0
    np.testing.assert_array_equal(valid.sum(1), read("ori_topk_length").ravel())
    slots[valid] = 128 * read("ori_block_table").ravel()[slots[valid] // 128] + slots[valid] % 128
    q = read("q").reshape(8, 64, 512)
    window = read("ori_kv").reshape(256, 544)
    sink = read("sinks").astype("<f4").ravel()
    if case == "empty_window":
        slots.fill(-1)
    elif case in ("spread_window", "whole_window"):
        # Spread the short histories without changing their key order.
        for row in slots:
            keys = row[row >= 0]
            row.fill(-1)
            row[np.linspace(0, len(row) - 1, len(keys), dtype=int)] = keys
    if case == "whole_window":
        window[:, 512:].view("<u2")[:] += 3 << 7
    elif case == "spread_window":
        # Reserve the second page for one full window whose peak is on the
        # last rank. BF16(exp(-15.625 / sqrt(512))) = 0.5, so channel 1
        # cancels exactly (8 * 0.5 - 4). A per-rank prefix peak fails atol.
        if np.any(slots[1:] >= 128):
            raise ValueError("spread_window requires an unused second KV page")
        slots[0] = np.arange(128, 256)
        sink.fill(0)
        q[0] = 0
        q[0, :, 0] = bf16_bits(15.625)
        kv = np.zeros((128, 512), "f4")
        kv[0, 1] = 8
        kv[1:-1, 0] = -32
        kv[-1, :2] = [1, -4]
        window[128:, :512] = encode_fp8(kv)
        window[128:, 512:] = bf16_bits(np.ones(16)).view("u1")
    return Inputs(
        q=Tensor(("token", "head", "channel"), q, "bf16"),
        window=Tensor(("slot", "byte"), window, "u8"),
        slots=Tensor(("token", "position"), slots.astype("<i4"), "i32"),
        sink=Tensor(("head",), sink, "fp32"),
    )


def reference(inputs):
    q = (inputs["q"].data.astype("<u4") << 16).view("<f4")
    output = attend(q, inputs["window"].data, inputs["slots"].data, inputs["sink"].data)
    return output.reshape(16, 32, 512)


def window_references(inputs):
    """Cross-check the unscaled fixtures against both full-window CPU references."""
    window = inputs["window"].data
    q = (inputs["q"].data.astype("<u4") << 16).view("<f4")
    raw = window[:, :512].astype("i4")
    exponent, fraction = (raw & 127) // 8, raw & 7
    kv = np.where(exponent, (1 + fraction / 8) * np.exp2(exponent - 7), fraction * 2.0**-9)
    kv *= np.where(raw & 128, -1, 1)
    scale = (window[:, 512:].copy().view("<u2").astype("u4") << 16).view("f4")
    kv = _bf16(kv.reshape(256, 16, 32).astype("f4") * scale[:, :, None]).reshape(256, 512)
    output = np.empty_like(q)
    for token, row in enumerate(inputs["slots"].data):
        values = kv[row[row >= 0]]
        scores = (q[token] @ values.T) * np.float32(512**-0.5)
        sink = inputs["sink"].data
        peak = np.maximum(sink, scores.max(axis=1, initial=-np.inf))
        mass = np.exp(scores - peak[:, None])
        output[token] = _bf16((_bf16(mass) @ values) / (np.exp(sink - peak) + mass.sum(axis=1))[:, None])
    cann = window_attention(q, kv, inputs["slots"].data, inputs["sink"].data)
    return tuple(x.reshape(16, 32, 512) for x in (output, cann))


def attention_rows(query, keys, sink):
    """Evaluate one token against all selected window and compressed records."""
    if len(keys) == 0:
        return np.zeros_like(query)
    logits = (query @ keys.T) * np.float32(query.shape[-1] ** -0.5)
    peak = logits.max(axis=-1, keepdims=True)
    mass = np.exp(logits - peak)
    denominator = mass.sum(axis=-1, keepdims=True) + np.exp(sink[:, None] - peak)
    return bf16(bf16(mass / denominator) @ keys)


def window_attention(query, window, slots, sink):
    return np.stack([attention_rows(q, window[row[row >= 0]], sink) for q, row in zip(query, slots)])
