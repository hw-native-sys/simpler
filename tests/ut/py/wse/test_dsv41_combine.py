# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check Combine physical records, SRAM frames and FFN publication ordering."""

import struct
from dataclasses import replace

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.combine import check_directory, check_reservation
from tests.st.wse.host_build_graph.dsv41.cases.common.resource_audit import Frame
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import (
    _check_packed_down,
    _ffn_group_round_count,
)
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id


def _directory():
    lengths = [1024, 1024, 1024, 2048, *([48] * 8), 4096, 768, 3072]
    names = [f"packed{i}" for i in range(4)] + [f"selection{i}" for i in range(8)] + ["post_z", "ffn_coeff", "remote"]
    fields = [
        (name, 0x40000 + 4096 * i, length, (3, 11) if i != 3 else (0, 26))
        for i, (name, length) in enumerate(zip(names, lengths, strict=True))
    ]
    rows = [[base, 0, length, *owner, 1, 0] for _, base, length, owner in fields]
    return fields, rows


def _encode(rows):
    return b"".join(struct.pack("<QQQIIII", *row) for row in rows)


@pytest.mark.parametrize(
    ("index", "column", "change", "diagnostic"),
    [
        (0, 4, 1, "packed0 wrong physical source"),
        (1, 0, 4096, "packed1 wrong shard or offset"),
        (3, 2, -1024, "packed3 wrong extent"),
        (13, 3, -1, "ffn_coeff wrong physical source"),
        (14, 1, 256, "remote invalid SRAM endpoint"),
        (14, 5, -1, "remote invalid SRAM endpoint"),
    ],
)
def test_combine_requires_exact_physical_sources(index, column, change, diagnostic):
    fields, rows = _directory()
    check_directory(44, _encode(rows), fields)
    rows[index][column] += change
    with pytest.raises(AssertionError, match=diagnostic):
        check_directory(44, _encode(rows), fields)


def test_combine_rejects_reordered_selections():
    fields, rows = _directory()
    check_directory(44, _encode(rows), fields)
    rows[4], rows[5] = rows[5], rows[4]
    with pytest.raises(AssertionError, match="selection0 wrong shard or offset"):
        check_directory(44, _encode(rows), fields)


@pytest.mark.parametrize(
    ("host", "scratch", "output", "table", "reserved"),
    [
        (True, False, 5248, 8320, 8960),
        (True, True, 5632, 8704, 9344),
        (False, False, 5248, 5248, 5888),
        (False, True, 5632, 5632, 6272),
    ],
)
def test_combine_only_reserves_required_fields(host, scratch, output, table, reserved):
    frame = Frame(3, 11, "Combine 44", 256, table + 600, reserved, 16384, 32768)
    check_reservation(frame, output, (table, 600), host=host, scratch=scratch)
    excess = replace(frame, nbytes=frame.nbytes + 128, reserved=reserved + 128)
    with pytest.raises(ValueError, match="fields end"):
        check_reservation(excess, output, (table, 600), host=host, scratch=scratch)
    with pytest.raises(AssertionError, match="coefficient scratch"):
        check_reservation(frame, output, (table, 600), host=host, scratch=not scratch)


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
