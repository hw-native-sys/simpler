# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original sparse-attention whole-operator case and comparison contract."""

from . import golden

INTERFACE_VERSION = 2
cases = ("hybrid640", "dense128", "rounding_sink")


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    output = run(inputs)["attention"]
    if case == "rounding_sink":
        compare(output, golden.reference(inputs)["attention"], exact=True)
        return
    compare(output, golden.reference(inputs)["attention"], atol=0.005, rtol=0.02, max_nrms=0.005)
