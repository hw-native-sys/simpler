# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from types import SimpleNamespace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import index_search as retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import fused_index_cache
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS, physical_core_id

# ── Request Preparation ───────────────

C1_CASES = ("fixed_batch", "history_513", "candidate_capacity", "history_128k")
C2_CASES = (
    "fixed_batch",
    "cross_page_top512",
    "history_128k",
    "key_midpoints_and_top512_ties",
    "score_rounding_top512",
    "ratio_one_history_16401",
)


def key_midpoint_projection():
    edges = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], "f4")
    ulp = np.exp2(np.floor(np.log2(edges)) - 7)
    group = np.r_[edges, edges - ulp, edges + ulp, [6.0, 0.0, -0.0], np.zeros(8)].astype("f4")
    rotation = np.zeros((8, 32, 2), "f4")
    rotation[:, :, 0] = 1
    return np.eye(128, 512, dtype="f4"), np.r_[group, -group, np.zeros(64, "f4")], rotation


def _fixture(case):
    if case == "ratio_one_history_16401":
        return retrieval.with_history(retrieval.sample(1), "history_16401", 1, False)
    inputs = retrieval.sample(2)
    if case == "score_rounding_top512":
        inputs = retrieval.with_history(inputs, "history_16401", 2, False)
        _, _, _, _, _, keys, scales = inputs["history"]
        query, weights, cutoff_keys, cutoff_scales = retrieval.rounding_cutoff_fixture()
        keys[:] = 0
        scales[:] = 127
        keys[: len(cutoff_keys)] = cutoff_keys
        scales[: len(cutoff_scales)] = cutoff_scales
        inputs["latent"][:] = 0
        inputs.update(query_codes=query, scan_weights=weights, expected_cutoff_id=512)
        return inputs
    if case == "key_midpoints_and_top512_ties":
        inputs["latent"][:] = 1
        inputs["scan_weights"][:] = 0
        inputs["index_projection"] = key_midpoint_projection()
        inputs["expected_cutoff_id"] = 511
        case = "history_16401"
    return retrieval.with_history(inputs, case, 2, False)


def _c2_inputs(case):
    inputs = _fixture(case)
    inputs["read_only_cache"] = fused_index_cache(
        inputs["latent"], inputs["start"], inputs["ratio"], inputs, inputs["history"]
    )
    return inputs


def make_inputs(case, ratio=1):
    if ratio == 2:
        return _c2_inputs(case)
    if ratio != 1:
        raise ValueError("expected C1 or C2")
    inputs = retrieval.sample(1)
    if case == "history_513":
        inputs["observe_scores"] = True
    if case == "candidate_capacity":
        # Tie all complete blocks for one query; the partial tail still wins.
        inputs["scan_weights"][0] = 0
    inputs = retrieval.with_history(inputs, case, 1, False)
    inputs["read_only_cache"] = retrieval.reference_cache(inputs, 1)
    return inputs


def c1_request(start, rescan):
    slots = tuple(tuple((0, physical_core_id(owner)) for owner in group) for group in LI_GROUPS)
    rows = []
    for t in range(8):
        visible = start + t + 1
        blocks = (visible + 7) // 8
        if rescan:
            limit = min(blocks, 2048)
            rows.append(
                tuple(
                    min(visible, 8 * max(n * (s + 1) // 15 - n * s // 15 for n in range(limit + 1))) for s in range(15)
                )
            )
        else:
            bounds = [min(visible, 8 * (blocks * s // 15)) for s in range(16)]
            rows.append(tuple(b - a for a, b in zip(bounds[:-1], bounds[1:], strict=True)))
    placement = SimpleNamespace(
        start=start, rescan=rescan, sites=slots, merges=tuple(group[0] for group in slots), rows=tuple(rows)
    )
    table = np.arange((start + 135) // 128, dtype="<u4")[::-1].copy()
    candidates = np.full((8, 2048), -1, "<i4")
    lengths = [min(2048, (start + t + 8) // 8) for t in range(8)]
    for t, n in enumerate(lengths):
        candidates[t, :n] = np.arange(n)[::-1]
    request = dict(
        options=dict(index_start=start, index_ratio=1, layer=24 if rescan else 20),
        index=dict(history=(table,)),
        incoming=dict(candidates=candidates, lengths=lengths),
        attention=dict(table=table, visible=np.full((8, 128), -1, "<i4"), sink=np.arange(64, dtype="<f4")),
    )
    return request, placement
