# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent reference for the paged C1 producer handoff."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.k_reference import (
    bf16_bits,
    decode,
    postprocess,
    quantize_k,
    wk_partial,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import updated_cache
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import sum_partials
from tests.st.wse.host_build_graph.dsv41.cases.k.pipeline_case import make_inputs as k_inputs


def make_inputs(case):
    start = 8 if case == "single_page" else 125
    rng = np.random.default_rng(41083)
    weight = np.zeros((512, 5120), "<f4")
    weight[:, ::64] = rng.integers(-7, 8, (512, 80)) / 32
    gamma = rng.integers(12, 21, 512).astype("<f4") / 16
    split = np.array([0, 2, 1], "<u4")
    combined = np.array([1, 0, 2], "<u4")
    main = np.array([2, 1, 0], "<u4")
    pool = rng.integers(0, 256, (384, 320), "u1")
    keys = rng.integers(0, 256, (start, 64), "u1")
    scales = rng.integers(122, 128, (start, 4), "u1")
    batches = []
    for logical_start in range(start, start + (8 if case == "single_page" else 16), 8):
        x = np.zeros((8, 5120), "<f4")
        x[:, ::64] = rng.integers(-3, 4, (8, 80)) / 8
        angles = rng.uniform(-1, 1, (8, 32))
        rotation = np.stack((np.cos(angles), np.sin(angles)), axis=-1).astype("<f4")
        batches.append(dict(start=logical_start, x=x, rotation=rotation))
    return dict(
        wk=weight,
        gamma=gamma,
        main=main,
        split=split,
        combined=combined,
        pool=pool,
        keys=keys,
        scales=scales,
        batches=batches,
        k=k_inputs("pipeline"),
    )


def reference(inputs):
    keys, scales, pool = inputs["keys"], inputs["scales"], inputs["pool"]
    k = inputs["k"]
    weight = decode(k["wk"])
    expected = {}
    for batch, data in enumerate(inputs["batches"]):
        projection = (data["x"][:, ::64].astype("f8") @ inputs["wk"][:, ::64].T).astype("<f4")
        normalized = norm(projection, inputs["gamma"])
        reduced = sum_partials(
            wk_partial(normalized[:, start : start + 64], weight[:, start : start + 64]) for start in range(0, 512, 64)
        )
        _, _, _, transformed = postprocess(reduced, decode(k["gamma"]), k["sine"], k["cosine"], decode(k["ht"]))
        records = quantize_k(transformed)
        history = (inputs["split"], inputs["combined"], None, None, data["rotation"], keys, scales)
        caches = updated_cache(normalized, 1, data["start"], inputs["main"], pool, history, key_records=records)
        pool = caches["pool"]
        keys = np.concatenate((keys, records[:, :64]))
        scales = np.concatenate((scales, records[:, 64:]))
        bf16_rows = bf16_bits(normalized).view("u1")[:, None, :]
        expected[f"normalized_{batch}"] = bf16_rows
        expected[f"baseline_norm_{batch}"] = bf16_rows
        expected[f"records_{batch}"] = records[None]
        expected[f"latest_{batch}"] = np.broadcast_to(records[-1], (1, 16, 68))
    expected["compressed_pool"] = pool[None]
    for name in ("split_k", "split_s", "combined_k"):
        expected[name] = np.broadcast_to(caches[name], (8, *caches[name].shape))
    return expected
