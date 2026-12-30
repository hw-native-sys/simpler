# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    compressor_inputs,
)

CASES = ("fixed_batch", "two_batches", "even_start")


def make_inputs(case):
    inputs = compressor_inputs(case, 2)
    if case == "even_start":
        inputs["start"] = 10
    return inputs


INTERFACE_VERSION = 2
cases = CASES


def example(case, run, compare):
    from . import golden  # noqa: PLC0415

    inputs = make_inputs(case)
    expected = golden.reference(inputs)
    actual = run(inputs)
    for name, value in expected.items():
        if name == "c2_state":
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        else:
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
