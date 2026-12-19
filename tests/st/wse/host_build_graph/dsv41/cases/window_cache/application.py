# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from tests.st.wse.host_build_graph.dsv41.cases.window_cache import golden
from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program

INTERFACE_VERSION = 2

cases = ("fixed_batch", "low_amplitude")


final_checks = {"operator_precision": golden.check_precision}


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    for output in run(inputs).values():
        compare(output, final_check="operator_precision")


def deploy(worker, inputs, **kwargs):
    return program.prepare(worker, inputs, **kwargs)


def build_spec(**kwargs):
    return program.build(**kwargs)
