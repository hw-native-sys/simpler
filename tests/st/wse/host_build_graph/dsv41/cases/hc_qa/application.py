# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program

INTERFACE_VERSION = 2

cases = ("sharded", "boundary")
final_checks = {"mx_panels": golden.check_mx_panels, "hc_qa_precision": golden.check_precision}


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    for name in ("y", "coefficients", "norm", "qa"):
        compare(actual[name], final_check="hc_qa_precision")
    for name in ("norm", "q", "qscale", "cube_a", "cube_as"):
        compare(actual[name], final_check="mx_panels")


def deploy(worker, inputs, **kwargs):
    return program.prepare(worker, inputs, **kwargs)


def build_spec(**kwargs):
    return program.build(**kwargs)
