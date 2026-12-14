# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reference pooling and byte layouts for the C2 writeback paths."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.c2_retrieval.golden import key_midpoint_projection
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import latent, norm, sample
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import updated_cache


def make_inputs(case):
    start = 251 if case == "cross_page_two_batches" else 11
    rng = np.random.default_rng(41083)
    split = np.array([0, 2, 1], "<u4")
    combined = np.array([1, 0, 2], "<u4")
    main = np.array([2, 1, 0], "<u4")
    pool = rng.integers(0, 256, (384, 320), "u1")
    keys = rng.integers(0, 256, (start // 2, 64), "u1")
    scales = rng.integers(122, 128, (start // 2, 4), "u1")
    inputs = dict(main=main, split=split, combined=combined, pool=pool, keys=keys, scales=scales, query=sample(2))
    if case == "key_midpoints":
        weight, gamma, rotation = key_midpoint_projection()
        return dict(
            inputs,
            key_parameters=(weight, gamma),
            latent=np.ones((4, 512), "<f4"),
            batches=[dict(start=start, rotation=rotation[:4])],
        )

    wk = np.zeros((512, 5120), "<f4")
    wk[:, ::64] = rng.integers(-7, 8, (512, 80)) / 32
    state = np.zeros((2, 512), "<f4")
    state[0] = rng.integers(-7, 8, 512) / 32
    gamma = rng.integers(12, 21, 512).astype("<f4") / 16
    compressor = dict(wk=wk, wg=np.zeros_like(wk), gamma=gamma, state=state, ratio=2)
    key_parameters = (rng.integers(-7, 8, (128, 512)).astype("<f4") / 64, rng.integers(12, 21, 128).astype("<f4") / 16)
    batches = []
    for offset in (0, 8) if case == "cross_page_two_batches" else (0,):
        x = np.zeros((8, 5120), "<f4")
        x[:, ::64] = rng.integers(-3, 4, (8, 80)) / 8
        angles = rng.uniform(-1, 1, (4, 32))
        rotation = np.stack((np.cos(angles), np.sin(angles)), axis=-1).astype("<f4")
        batches.append(dict(start=start + offset, x=x, rotation=rotation))
    return dict(inputs, compressor=compressor, key_parameters=key_parameters, batches=batches)


def reference(inputs):
    keys, scales, pool = inputs["keys"], inputs["scales"], inputs["pool"]
    direct_key_input = "latent" in inputs
    expected = {}
    if not direct_key_input:
        compressor = dict(inputs["compressor"])
    for batch, data in enumerate(inputs["batches"]):
        if direct_key_input:
            normalized = inputs["latent"]
        else:
            pooled, state = latent(dict(compressor, **data))
            normalized = norm(pooled, compressor["gamma"])
            compressor["state"] = state
        history = (inputs["split"], inputs["combined"], *inputs["key_parameters"], data["rotation"], keys, scales)
        caches = updated_cache(normalized, 2, data["start"], inputs["main"], pool, history)
        if not direct_key_input:
            pool = caches["pool"]
        pos = data["start"] // 2 + np.arange(len(normalized))
        phys = 128 * inputs["split"][pos // 128] + pos % 128
        codes, exponents = caches["split_k"][phys], caches["split_s"][phys]
        keys = np.concatenate((keys, codes))
        scales = np.concatenate((scales, exponents))
        records = np.concatenate((codes, exponents), axis=1)
        expected[f"records_{batch}"] = records[:, None, :]
        expected[f"latest_{batch}"] = np.broadcast_to(records[-1], (1, 16, 68))
    expected["compressed_pool"] = pool[None]
    for name in ("split_k", "split_s", "combined_k"):
        expected[name] = np.broadcast_to(caches[name], (8, *caches[name].shape))
    return expected
