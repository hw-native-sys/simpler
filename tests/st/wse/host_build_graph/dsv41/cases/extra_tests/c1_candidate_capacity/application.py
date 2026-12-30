# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from functools import partial

from tests.st.wse.host_build_graph.dsv41.cases.operators.retrieval import golden
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.program import RetrievalMode, build_program, prepare

from .golden import make_inputs, operator_cases

INTERFACE_VERSION = 2
deploy = partial(prepare, mode=RetrievalMode.C1)
cases = tuple(operator_cases)
__all__ = ["build_program", "deploy", "cases", "example", "final_checks"]

# ── Execution ─────────────────────────


def example(case, run, compare):
    inputs = make_inputs(case)
    actual = run(inputs)
    compare(actual["selected_positions"], final_check="selection")
    if inputs.get("observe_scores"):
        compare(actual["scan_scores"], final_check="selection")
    for name, expected in golden.reference(inputs).items():
        compare(actual[name], expected)
        compare(actual[name], final_check="precision")
    compare(actual["candidate_blocks"], final_check="selection")


def check_selection(case, views):
    return golden.check_selection(operator_cases[case], views)


def check_precision(case, views):
    return golden.check_precision(operator_cases[case], views)


final_checks = {"selection": check_selection, "precision": check_precision}
