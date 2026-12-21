# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases and comparison contract; native launch is in program.py."""

from tests.st.wse.host_build_graph.dsv41.cases.k import golden, pipeline_case

final_checks = {"operator_precision": golden.check_precision}

cases = (
    "signed_permuted",
    "random",
    "zero",
    "cann_quant",
    "tree_sensitive",
    "key_midpoints",
    "pipeline",
    "pipeline_cann",
)


def example(case, run, compare):
    reference = pipeline_case if case in ("pipeline", "pipeline_cann") else golden
    inputs = reference.make_inputs(case)
    actual = run(inputs)
    expected = reference.reference(inputs)
    for name, value in expected.items():
        compare(actual[name], value, exact=True)
    for name in (
        "rope",
        "output",
        "records",
        "payload",
        "scales",
        "k_pipeline_partial",
        "k_pipeline_rope",
        "k_pipeline_output",
        "k_pipeline_records",
    ):
        if name in actual:
            compare(actual[name], final_check="operator_precision")
