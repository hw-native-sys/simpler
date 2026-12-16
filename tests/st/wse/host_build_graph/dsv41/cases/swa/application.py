# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from . import golden

cases = ("padded_window", "empty_window", "empty_prefix", "spread_window", "whole_window")


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    output = run(inputs)["attention"]
    expected = [golden.reference(inputs)]
    if case in ("padded_window", "spread_window"):
        expected.extend(golden.window_references(inputs))
    for value in expected:
        compare(output, value, atol=0.002, rtol=0.016, max_nrms=0.008)
