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

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import (
    _check_packed_down,
    _ffn_group_round_count,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.test_l20_l24_l25 import (
    check_combine_reservation,
    check_combine_row,
    check_shared_half,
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
        ("pre_mix", 128, {"device_id": 2}, "physical source"),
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


def test_shared_delivery_rejects_an_aligned_copy_outside_slot_one(monkeypatch):
    base = 0x40000
    frame = _row(base, 33 * 1024)
    x = _row(0x80000, 4096)
    data = np.zeros(frame.nbytes, dtype="u1")
    payload = np.arange(1024, dtype="u1").reshape(8, 128)
    record = (11, base, 32768, base + 32768, 1024, x.address.base, 4096)

    def read_frame(worker, target, dtype, shape):
        start = target.address.base - base
        return data[start : start + target.nbytes].reshape(shape)

    monkeypatch.setattr(Endpoint, "slice", lambda ep, offset, size: _row(ep.address.base + offset, size))
    monkeypatch.setattr(check_shared_half.__module__ + ".read", read_frame)
    data[:1024] = payload.ravel()
    with pytest.raises(AssertionError):
        check_shared_half(None, frame, x, record, payload)
    data[:1024] = 0
    data[-1024:] = payload.ravel()
    check_shared_half(None, frame, x, record, payload)
    for slot, wrong in ((0, 12), (3, base + 32769), (4, 512), (5, x.address.base + 4096)):
        with pytest.raises(AssertionError):
            check_shared_half(None, frame, x, (*record[:slot], wrong, *record[slot + 1 :]), payload)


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
    prefix = [(layer, "combine", 11, False, 33 * 1024) for layer in (20, 24, 25)[:layers]]
    stage = (20, "wo", 11, False, 5248 + scratch)
    budgets = [*prefix, stage]
    end = layers * 33 * 1024 + 5248 + scratch
    check_combine_reservation(11, layers, budgets, end)
    with pytest.raises(AssertionError, match="fields end"):
        check_combine_reservation(11, layers, budgets, end + 128)
    with pytest.raises(AssertionError):
        check_combine_reservation(11, layers, [stage, *prefix], end)
    with pytest.raises(AssertionError):
        check_combine_reservation(11, layers, [*prefix[:-1], (20, "combine", 11, False, 32768), stage], end - 1024)


def test_combine_rejects_missing_packed_down_sync():
    devices = (0,)
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    members = [(device, core, pe) for device in devices for core in cores for pe in range(4)]
    expected = _ffn_group_round_count(True)
    rounds = []
    for epoch in range(14, 14 + expected):
        arrivals = {
            rank: dict(device_id=device, core_id=core, pe_id=pe, epoch=epoch, monotonic_ns=epoch * 1000 + rank)
            for rank, (device, core, pe) in enumerate(members)
        }
        rounds.append(dict(arrivals=arrivals, last=arrivals[len(members) - 1]))

    first_combine = (14 + expected) * 1000
    _check_packed_down(rounds, devices, keep_down_shards=True, first_combine=first_combine)
    with pytest.raises(AssertionError, match=f"K244 expected {expected} complete Group rounds, got {expected - 1}"):
        _check_packed_down(rounds[:-1], devices, keep_down_shards=True, first_combine=first_combine)
