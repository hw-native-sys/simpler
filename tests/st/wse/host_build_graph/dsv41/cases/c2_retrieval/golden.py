# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import fused_index_cache
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS

CASES = (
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


def make_inputs(case):
    inputs = _fixture(case)
    inputs["read_only_cache"] = fused_index_cache(
        inputs["latent"], inputs["start"], inputs["ratio"], inputs, inputs["history"]
    )
    return inputs


def reference(inputs):
    return {"scan_weights": retrieval.scan_weights(inputs)}


def selection_reference(inputs, views):
    errors, count = retrieval.check_selection(
        inputs, views, inputs["ratio"], False, check_attention=False, ordered=True, cutoff_last=True
    )
    if "expected_cutoff_id" in inputs:
        expected = np.arange(512, dtype="<i4")
        expected[-1] = inputs["expected_cutoff_id"]
        for token, members in enumerate(LI_GROUPS):
            selected = views["selected_positions"][members[0]].view("<i4").ravel()
            if selected[0] != len(expected) or not np.array_equal(selected[1:], expected):
                errors.append(f"query {token}: expected IDs 0..510 and {expected[-1]}, got cutoff {selected[-1]}")
    return errors, count
