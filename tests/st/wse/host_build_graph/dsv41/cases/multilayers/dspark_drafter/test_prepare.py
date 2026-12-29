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

from tests.st.wse.host_build_graph.dsv41.multilayers.dspark_drafter.program import prepare

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


@pytest.mark.parametrize("n", [1, 4, 8])
def test_draft_block(n):
    f = np.arange(8 * 15360, dtype=np.float32).reshape(8, 15360)
    f[n:] = np.nan
    ids, features, valid, rows = prepare(129279, f, n)
    np.testing.assert_array_equal(ids, [129279, *([128799] * 6), -1])
    np.testing.assert_array_equal(features[:n], f[:n])
    np.testing.assert_array_equal(features[n:], 0)
    assert not np.shares_memory(f, features)
    assert valid == n
    assert rows.query[0] == 8 + n
    assert np.all(rows.visible[:7, 14 + n] == 14 + n)
    for array in rows:
        assert not array.flags.writeable
    for anchor in (-1, 129280):
        with pytest.raises(ValueError, match="Anchor"):
            prepare(anchor, f, n)
