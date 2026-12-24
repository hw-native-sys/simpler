# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the exact table prefix registered for each active K134 reader."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.reuse import _pages


@pytest.mark.parametrize("resident", (False, True, "pending"))
def test_page_prefix_matches_its_authority(resident):
    batch = Mock()
    address = Mock(nbytes=8)
    address.__add__ = Mock(return_value=address)
    table = np.array([1, 0], dtype="<u4")
    key = (0, 0, 1)
    endpoint = Endpoint(address, 8, 0, 6, 3)
    inputs: dict = {"page_bindings": {key: endpoint}}
    source = SimpleNamespace(producer={} if resident else None, initialized=[], operands=[])
    if resident == "pending":
        inputs["page_source"] = {"batch": batch, "endpoints": {key: {"pages": endpoint}}}
    batch.view.return_value.device = 3
    plan = {"metadata": (1, 1, 1, 1)}
    ep, view = _pages(batch, source, None, (), inputs, table, plan, key, (0, 6))
    assert ep.nbytes == 4 and ep.address is address
    address.tensor.assert_called_once_with(shapes=(1,), dtype=DataType.UINT32)
    batch.view.assert_called_once_with(address.tensor.return_value, child=0, core=6, address=address)
    assert source.operands == [view]
    if resident == "pending":
        assert not source.initialized
        batch.input.assert_not_called()
    elif resident:
        assert not source.initialized
        batch.input.assert_called_once_with(view)
    else:
        batch.input.assert_called_once_with(view, data=b"\x01\x00\x00\x00")
        assert source.initialized == [view]
    with pytest.raises(ValueError, match="local to its actual primary"):
        _pages(batch, source, None, (), inputs, table, plan, key, (0, 7))
