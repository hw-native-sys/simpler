# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from . import golden

cases = ("fixed_batch", "history_513", "candidate_capacity", "history_128k")


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    compare(actual["selected_positions"], final_check="selection")
    if inputs.get("observe_scores"):
        compare(actual["scan_scores"], final_check="selection")
    for name, expected in golden.reference(inputs).items():
        compare(actual[name], expected)
    compare(actual["candidate_blocks"], final_check="selection")


def check_selection(case, views):
    return golden.selection_reference(golden.make_inputs(case), views)


final_checks = {"selection": check_selection}
