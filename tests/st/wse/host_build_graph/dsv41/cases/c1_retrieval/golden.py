# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import sample


def make_inputs(case):
    inputs = sample(1)
    if case == "history_513":
        inputs["observe_scores"] = True
    if case == "candidate_capacity":
        # Tie all complete blocks for one query; the partial tail still wins.
        inputs["scan_weights"][0] = 0
    inputs = retrieval.with_history(inputs, case, 1, False)
    inputs["read_only_cache"] = retrieval.reference_cache(inputs, 1)
    return inputs


def reference(inputs):
    return {"scan_weights": retrieval.scan_weights(inputs)}


def selection_reference(inputs, views):
    return retrieval.check_selection(inputs, views, 1, False, check_attention=False, ordered=True)
