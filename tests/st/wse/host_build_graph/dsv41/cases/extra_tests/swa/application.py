# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.swa import golden

cases = ("padded_window", "empty_window", "spread_window", "whole_window")


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    output = run(inputs)["attention"]
    expected = [golden.reference(inputs)]
    if case in ("padded_window", "spread_window"):
        expected.extend(golden.window_references(inputs))
    for value in expected:
        compare(output, value, atol=0.002, rtol=0.016, max_nrms=0.008)
    if case == "padded_window":
        # A Target query may see its own window record but never a later one.
        visible = inputs["slots"].data
        last = visible[-1][visible[-1] >= 0][-1]
        assert not np.any(visible[:-1] == last)
        inputs["window"].data[last, :512] ^= np.uint8(0x80)
        changed = run(inputs)["attention"]
        np.testing.assert_array_equal(changed[:-1], output[:-1])
        assert not np.array_equal(changed[-1], output[-1])
