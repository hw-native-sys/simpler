# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contracts for the DSv4.1 native operator planner."""

import pytest

from tests.st.wse.host_build_graph.dsv41.common import operator_tasks as tasks


@pytest.mark.parametrize("compute,gather", [(130, 120), (150, 120), (151, 151), (0, 0), (0xFFFFFFFF, 0xFFFFFFFF)])
def test_private_ids(compute, gather):
    ids = tasks._kernel_ids({compute: None}, {gather, 1}, fenced=True, copy=True)
    assert ids[compute] == compute and ids["gather", 1] == 1
    assert len(set(ids.values())) == 5
    assert ids == tasks._kernel_ids({compute: None}, {1, gather}, fenced=True, copy=True)
    assert all(0 <= value <= 0xFFFFFFFF for value in ids.values())


@pytest.mark.parametrize("bad", [-1, 1 << 32, True, 1.0])
def test_bad_kernel_id(bad):
    with pytest.raises(ValueError, match="uint32"):
        tasks._kernel_ids({bad: None}, set(), fenced=False, copy=False)
