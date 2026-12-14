# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from . import golden

cases = ("fixed_batch", "history_513", "history_16401", "score_rounding_top512")


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    compare(actual["selected_positions"], final_check="selection_and_attention")
    compare(actual["attention"], final_check="selection_and_attention")


def check_selection(case, views):
    return golden.selection_reference(golden.make_inputs(case), views)


final_checks = {"selection_and_attention": check_selection}
