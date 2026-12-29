# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.layers.dspark_swa.program import layout

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


@pytest.mark.parametrize(("n", "length"), [(1, 16), (4, 19), (8, 23)])
def test_positions(n, length):
    block = layout(n)
    np.testing.assert_array_equal(block.history[:n], np.arange(8, 8 + n))
    np.testing.assert_array_equal(block.history[n:], -1)
    np.testing.assert_array_equal(block.query, [*range(8 + n, length), -1])
    for row in block.visible[:7]:
        np.testing.assert_array_equal(row[:length], np.arange(length))
        np.testing.assert_array_equal(row[length:], -1)
    np.testing.assert_array_equal(block.visible[7], -1)


@pytest.mark.parametrize("n", [0, -1, 9, True, 1.5])
def test_invalid_positions(n):
    with pytest.raises(ValueError, match="valid rows"):
        layout(n)
