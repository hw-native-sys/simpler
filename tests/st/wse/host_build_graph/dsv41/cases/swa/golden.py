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
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_attention import window_attention
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.inputs import Inputs, Tensor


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
    sink = read("sinks").astype("<f4").ravel()
    if case == "empty_window":
        slots.fill(-1)
    elif case == "empty_prefix":
        # The first visible KV moves across all five shards. The last token has no visible KV.
        sink[0] = -np.inf
        slots.fill(-1)
        slots[np.arange(7), [0, 26, 52, 77, 78, 103, 127]] = 0
    elif case in ("spread_window", "whole_window"):
        # Keep the same keys and order while distributing visible slots across ranks.
        for row in slots:
            keys = row[row >= 0]
            row.fill(-1)
            row[np.linspace(0, len(row) - 1, len(keys), dtype=int)] = keys
    window = read("ori_kv").reshape(256, 544)
    if case == "whole_window":
        # Amplify the effect of rounding each shard relative to its prefix peak.
        window[:, 512:].view("<u2")[:] += 3 << 7
    return Inputs(
        q=Tensor(("token", "head", "channel"), read("q").reshape(8, 64, 512), "bf16"),
        window=Tensor(("slot", "byte"), window, "u8"),
        slots=Tensor(("token", "position"), slots.astype("<i4"), "i32"),
        sink=Tensor(("head",), sink, "fp32"),
    )


def reference(inputs):
    q = (inputs["q"].data.astype("<u4") << 16).view("<f4")
    output = attend(q, inputs["window"].data, inputs["slots"].data, inputs["sink"].data, online_softmax=True)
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
