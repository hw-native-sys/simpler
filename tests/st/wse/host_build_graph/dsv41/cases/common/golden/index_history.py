# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Persistent split and combined index caches with independently permuted physical pages."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16


def fixture(seed, ratio, start):
    rng = np.random.default_rng([seed, 20, ratio])
    rows = (start + 8) // ratio
    pages = max(1, (rows + 127) // 128)
    split = rng.permutation(pages).astype("<u4")
    combined = rng.permutation(pages).astype("<u4")
    wk = bf16(rng.uniform(-0.035, 0.035, (128, 512)))
    gamma = bf16(rng.uniform(0.75, 1.25, 128))
    angle = rng.uniform(-2, 2, (8, 32))
    cs = bf16(np.stack((np.cos(angle), np.sin(angle)), axis=-1))
    hist = rng.integers(0, 256, (start // ratio, 64), dtype="u1")
    hs = rng.integers(122, 128, (len(hist), 4), dtype="u1")
    return split, combined, wk, gamma, cs, hist, hs


def index_keys(seed, rows, options):
    """Synthetic history starting from pre-Hadamard post-RoPE BF16 keys."""
    from .index_encoding import fp4_pack  # noqa: PLC0415
    from .k_reference import decode, quantize_k, sylvester  # noqa: PLC0415

    if rows == 0:
        return np.empty((0, 64), "u1"), np.empty((0, 4), "u1")
    rng = np.random.default_rng([seed, 128, rows])
    raw = bf16(rng.uniform(-1, 1, (rows, 128)))
    ht = options.get("li_hadamard_transpose")
    if ht is not None or options.get("index_transform") == "hadamard":
        h = sylvester() if ht is None else decode(ht).T
        transformed = (raw.astype("f8") @ h.astype("f8")).astype("f4")
        records = quantize_k(bf16(transformed * np.float32(1 / np.sqrt(128))))
    else:
        records = fp4_pack(raw, "k" if options.get("index_ratio") == 2 else None)
    return records[:, :64].copy(), records[:, 64:].copy()


def with_index_history(sample):
    """Replace synthetic packed history before deployment, never relabel captured bytes."""
    from tests.st.wse.host_build_graph.dsv41.common.indexer_qw import index_cache_basis  # noqa: PLC0415

    opts = sample.options
    history = sample.index["history"]
    codes, scales = index_keys(opts["index_seed"], len(history[-2]), opts)
    sample.index = dict(sample.index, history=(*history[:-2], codes, scales))
    opts["index_history_basis"] = index_cache_basis(opts)
    return sample
