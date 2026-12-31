# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check Combine physical records, SRAM frames and FFN publication ordering."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import _bounds, _ordered
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.test_l20_l24_l25 import (
    check_combine_reservation,
    check_combine_row,
)
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint


def _row(base, size, core=11):
    return Endpoint(SimpleNamespace(base=base, nbytes=size), size, 0, core, 0)


@pytest.mark.parametrize(
    "name, size, change, diagnostic",
    [
        ("packed", 3072, {"core": 12}, "physical source"),
        ("packed", 3072, {"offset": 1024}, "shard or offset"),
        ("shared", 2048, {"nbytes": 1024}, "extent"),
        ("remote", 3072, {"offset": 256}, "shard or offset"),
    ],
)
def test_combine_requires_exact_physical_sources(name, size, change, diagnostic):
    base = 0x40000
    current = _row(base + size, size)
    check_combine_row(current, base, 1, 11, 0, size)
    with pytest.raises(ValueError, match="resident endpoint"):
        replace(current, child=1)
    if "offset" in change:
        wrong = _row(base + size + change["offset"], size)
    else:
        wrong = replace(current, **change)
    with pytest.raises(AssertionError, match=diagnostic):
        check_combine_row(wrong, base, 1, 11, 0, size)


def test_combine_rejects_reordered_selections():
    bases = [0x40000 + 4096 * i for i in range(8)]
    selection = [_row(address, 48, i) for i, address in enumerate(bases)]
    for rank, ep in enumerate(selection):
        check_combine_row(ep, bases[rank], 0, rank, 0, 48)
    with pytest.raises(AssertionError, match="physical source"):
        check_combine_row(selection[1], bases[0], 0, 0, 0, 48)
    with pytest.raises(AssertionError, match="shard or offset"):
        check_combine_row(selection[0], bases[0], 1, 0, 0, 48)


@pytest.mark.parametrize("layers", [1, 3])
@pytest.mark.parametrize("scratch", [0, 384])
def test_combine_only_reserves_required_fields(layers, scratch):
    prefix = [(layer, "combine", 11, False, 32768) for layer in (20, 24, 25)[:layers]]
    stage = (20, "wo", 11, False, 5248 + scratch)
    budgets = [*prefix, stage]
    end = layers * 32768 + 5248 + scratch
    check_combine_reservation(11, layers, budgets, end)
    with pytest.raises(AssertionError, match="fields end"):
        check_combine_reservation(11, layers, budgets, end + 128)
    with pytest.raises(AssertionError):
        check_combine_reservation(11, layers, [stage, *prefix], end)
    with pytest.raises(AssertionError):
        check_combine_reservation(11, layers, [*prefix[:-1], (20, "combine", 11, False, 32640), stage], end - 128)


def test_combine_waits_for_the_last_packed_down_writer():
    writers = [({"monotonic_ns": 1}, {"monotonic_ns": end}) for end in (8, 5)]
    readers = [({"monotonic_ns": start}, {"monotonic_ns": 12}) for start in (10, 8)]
    _ordered([(244, _bounds(writers)), (136, _bounds(readers))])
    readers[1][0]["monotonic_ns"] = 7
    with pytest.raises(AssertionError, match="136 began before all 244 PEs returned"):
        _ordered([(244, _bounds(writers)), (136, _bounds(readers))])
