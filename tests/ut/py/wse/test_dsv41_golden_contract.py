# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU checks for the DSv4.1 comparison rules."""

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import golden as ffn


@pytest.mark.parametrize("bad", [4, 5])
def test_ffn_code_budget_never_exceeds_one_in_a_thousand(bad):
    expected = np.zeros((2, 2304), dtype="u1")
    actual = expected.copy()
    actual.flat[:bad] = 2
    result = ffn.measure(actual, expected, "codes")
    assert result["allowed"] == 4
    assert result["bad"] == bad
    assert result["passed"] == (bad == 4)
