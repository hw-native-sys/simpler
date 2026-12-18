# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone MLA Prolog fixture, native deployment and whole-operator acceptance."""

from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program

from . import golden

INTERFACE_VERSION = 2
cases = golden.CASES
final_checks = {"operator_precision": golden.check_precision}
build_spec = program.build
deploy = program.deploy


def example(case, run, compare):
    actual = run(golden.make_inputs(case))
    for name in golden.OUTPUTS:
        compare(actual[name], final_check="operator_precision")
