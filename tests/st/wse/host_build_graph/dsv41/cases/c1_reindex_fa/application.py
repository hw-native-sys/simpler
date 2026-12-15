# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import headers
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import ordered_ids
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS

from . import golden

INTERFACE_VERSION = 2
cases = golden.CASES


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    observe_selection = case in ("fixed_batch", "score_rounding_top512")
    actual = run(dict(inputs, observe_selection_fa=observe_selection))
    if observe_selection:
        scores = golden.compute_scores(golden.logical_inputs(inputs))
        rows = headers([ordered_ids(values, positions, 512, threshold_last=True) for values, positions in scores], 512)
        # The runner assembles the 80 receiver views in logical block order.
        token_by_block = {block: half // 2 for half, group in enumerate(FA_GROUPS) for block in group}
        compare(actual["selection_fa"], rows[[token_by_block[b] for b in sorted(token_by_block)]])
    compare(actual["selected_positions"], final_check="operator_precision")
    compare(actual["attention"], final_check="operator_precision")


final_checks = {"operator_precision": golden.check_precision}
