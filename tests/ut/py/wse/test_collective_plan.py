# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the Host deployment ABI with nonuniform allocations and reordered Cores."""

from struct import unpack_from
from types import SimpleNamespace

import pytest

from tests.st.wse.host_build_graph.dsv41.common.collective_plan import query_workspace


class Memory:
    def get_base_addr(self, *, coreid):
        return SimpleNamespace(base=(coreid + 1) << 24, nbytes=1 << 20)


def frames(spec, slots):
    return [
        SimpleNamespace(base=Memory().get_base_addr(coreid=core).base + (i + 1) * 128, nbytes=spec.frame_bytes)
        for i, (_, core) in enumerate(slots)
    ]


def test_hc_rank_tables():
    spec = query_workspace("hc_ffn")
    devices = (3, 0, 2, 1)
    slots = [(i % 4, 29 - i // 4) for i in range(80)]
    tables = spec.prepare([Memory()] * 4, devices, slots, frames(spec, slots))
    assert all(table is tables[0] for table in tables)
    assert spec.table_offset + len(tables[0]) == spec.mutable_begin
    for lane in range(4):
        start = lane * (spec.table_bytes // 4)
        for rank, (child, core) in enumerate(slots):
            parent = devices[child] * 20 + core - 10
            assert unpack_from("=I", tables[0], start + rank * 4) == (parent * 4 + lane,)
            buf = unpack_from("=8I", tables[0], start + 80 * 4 + rank * 32)
            offset = (rank + 1) * 128 + spec.mutable_begin
            assert buf == (
                offset + lane * 512,
                512,
                offset + 2048 + lane * 512,
                512,
                offset + 4096 + lane * 1024,
                1024,
                offset + 8192 + lane * 104,
                13,
            )
            assert buf[6] + 8 * buf[7] <= (rank + 1) * 128 + spec.frame_bytes


def test_wo_groups_use_device_relative_pe_indices():
    spec = query_workspace("wo_input")
    slots = [(0, core) for core in reversed(range(16))]
    tables = spec.prepare([Memory()], [9], slots, frames(spec, slots))
    for block, table in enumerate(tables):
        rank = block % 8
        assert table is tables[block - rank]
        assert unpack_from("=I", table, rank * 4) == (4 * (15 - block),)
        offset = (block + 1) * 128
        assert unpack_from("=8I", table, 8 * 4 + rank * 32) == (
            offset + 8192,
            4224,
            offset + 46208,
            8 * 4224,
            0,
            0,
            offset + spec.state_offset,
            3,
        )


def test_invalid_placement_and_extent():
    spec = query_workspace("wo_input")
    slots = [(0, core) for core in range(16)]
    addresses = frames(spec, slots)
    with pytest.raises(ValueError, match="count"):
        spec.prepare([Memory()], [0], slots[:-1], addresses[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        spec.prepare([Memory()], [0], slots[:-1] + [slots[0]], frames(spec, slots[:-1] + [slots[0]]))
    with pytest.raises(ValueError, match="share a Device"):
        spec.prepare([Memory()] * 2, [0, 1], slots[:-1] + [(1, 15)], addresses)
    addresses[0].nbytes -= 1
    with pytest.raises(ValueError, match="extent"):
        spec.prepare([Memory()], [0], slots, addresses)
    addresses[0].nbytes += 1
    addresses[0].base += 1
    with pytest.raises(ValueError, match="allocation"):
        spec.prepare([Memory()], [0], slots, addresses)
    addresses[0].base += (1 << 20) - 1
    with pytest.raises(ValueError, match="allocation"):
        spec.prepare([Memory()], [0], slots, addresses)
