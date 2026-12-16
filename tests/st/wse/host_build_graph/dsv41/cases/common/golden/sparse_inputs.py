# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fixed query, two paged caches, and the per-query selected compressed locations."""

import numpy as np

from .attention import attend
from .generated_inputs import generated
from .window import sample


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
    return attend(
        q,
        inputs["window"],
        inputs["visible"],
        inputs["sink"],
        inputs["pool"],
        inputs["table"],
        inputs["ids"],
        online_softmax=True,
    )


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
