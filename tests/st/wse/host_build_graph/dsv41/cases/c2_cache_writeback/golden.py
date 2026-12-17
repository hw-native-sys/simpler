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

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_history import index_keys
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_midpoints import midpoint_row
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    latent,
    norm,
    sample,
    scan_qw_outputs,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    index_key_projection,
    index_key_records,
    updated_cache,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import check_selection as check_retrieval
from tests.st.wse.host_build_graph.dsv41.common.topology import LI_GROUPS


def make_inputs(case):
    start = {"cross_page_two_batches": 251, "delayed_index_writer": 251, "scan_top512": 1059}.get(case, 11)
    rng = np.random.default_rng(41083)
    split = np.array([0, 2, 1], "<u4")
    combined = np.array([1, 0, 2], "<u4")
    main = np.array([2, 1, 0], "<u4")
    if case == "scan_top512":
        split, combined, main = (rng.permutation(5).astype("<u4") for _ in range(3))
    pool = rng.integers(0, 256, (128 * len(main), 320), "u1")
    keys, scales = index_keys(41083, start // 2, {})
    inputs = dict(main=main, split=split, combined=combined, pool=pool, keys=keys, scales=scales)
    if case == "key_midpoints":
        weight = np.zeros((128, 512), "<f4")
        weight[:, 0] = 1
        gamma = np.tile(midpoint_row(), 4) * np.repeat([1, -1, 1, -1], 32)
        rotation = np.zeros((4, 32, 2), "<f4")
        rotation[..., 0] = 1
        return dict(
            inputs,
            key_parameters=(weight, gamma.astype("<f4")),
            latent=np.ones((4, 512), "<f4"),
            batches=[dict(start=start, rotation=rotation)],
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
    if case in ("scan_top512", "delayed_index_writer"):
        inputs["query"] = sample(2)
    if case == "delayed_index_writer":
        # Rank 3 owns the records. Place all K ranks outside the cache cores on child 0.
        cores = tuple(range(8, 16))
        inputs.update(k_members=cores, k_owner=11, k_placement=(cores, (), (), ()), publish_delay_iters=4096)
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
        records = index_key_records(normalized, *inputs["key_parameters"], data["rotation"], {})
        if direct_key_input:
            roped = index_key_projection(normalized, *inputs["key_parameters"], data["rotation"], {})
            expected_rope = np.broadcast_to(inputs["key_parameters"][1], (4, 128))
            np.testing.assert_array_equal(roped, expected_rope)
            expected[f"key_rope_{batch}"] = roped[None]
        caches = updated_cache(normalized, 2, data["start"], inputs["main"], pool, history, key_records=records)
        if not direct_key_input:
            pool = caches["pool"]
        pos = data["start"] // 2 + np.arange(len(normalized))
        phys = 128 * inputs["split"][pos // 128] + pos % 128
        codes, exponents = caches["split_k"][phys], caches["split_s"][phys]
        keys = np.concatenate((keys, codes))
        scales = np.concatenate((scales, exponents))
        records = np.concatenate((codes, exponents), axis=1)
        expected[f"records_{batch}"] = records[None, :, :]
        shards = normalized.reshape(4, 8, 64).transpose(1, 0, 2)
        expected[f"k_input_{batch}"] = np.pad(shards, ((0, 0), (0, 124), (0, 0)))
        expected[f"latest_{batch}"] = np.broadcast_to(records[-1], (1, 16, 68))
    expected["compressed_pool"] = pool[None]
    for name in ("split_k", "split_s", "combined_k"):
        expected[name] = np.broadcast_to(caches[name], (8, *caches[name].shape))
    if "query" in inputs:
        expected.update(scan_qw_outputs(inputs["query"]))
    return expected


def check_selection(case, views):
    inputs = make_inputs(case)
    expected = reference(inputs)

    roots = [members[0] for members in LI_GROUPS]
    q = expected["scan_q"][roots, 0]
    w = expected["scan_weights"][roots, 0]
    start = inputs["batches"][0]["start"]
    return check_retrieval(
        dict(
            start=start,
            query_codes=q,
            scan_weights=w,
            history=(inputs["split"],),
            read_only_cache={name: expected[name][0] for name in ("split_k", "split_s")},
            observe_scores=True,
        ),
        views,
        2,
        False,
        check_attention=False,
        ordered=True,
        cutoff_last=True,
    )
