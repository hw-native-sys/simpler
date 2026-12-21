# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator case contract with native compilation and launch."""

from tests.st.wse.host_build_graph.dsv41.operators.gate import program

from . import golden, wse_views

cases = ("fixed_batch",)
final_checks = {"operator_precision": wse_views.check_precision}
INTERFACE_VERSION = 2


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    for output in run(inputs).values():
        compare(output, final_check="operator_precision")


def build_spec(config=None):
    return program.build
