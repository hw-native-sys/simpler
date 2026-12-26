# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical fields for one K64 projection and its optional row reduction."""

import struct
from dataclasses import dataclass

from .....common import collective_reqs as reqs

RANKS = 80
ROWS = 8
ROW_BYTES = 128
TABLE_BYTES = 80 * 4 + 80 * 32
CONTROL = struct.Struct("<12I16x")
BLOCKS = RANKS // 4
SCALARS = 20


@dataclass(frozen=True)
class Frame:
    rank: int
    owner: int
    device: int
    projection: bool
    row: int
    offsets: dict
    size: int
    extent: int

    def control(self):
        return CONTROL.pack(
            self.rank,
            self.owner,
            self.device,
            self.projection,
            self.offsets.get("wt", 0),
            self.offsets.get("partial", 0),
            self.offsets.get("result", 0),
            self.row,
            self.offsets.get("lanes", 0),
            self.offsets.get("comm", 0),
            self.offsets.get("notify", 0),
            self.size,
        )

    def reduced_offset(self):
        if self.rank != self.owner:
            raise ValueError("weights rank does not own reduced output")
        return self.offsets["comm"]


def reduce_rank(rank, owner):
    if rank == owner:
        return 0
    return rank + 1 if rank < owner else rank


def comm_bytes(rank, owner):
    l_rank = reduce_rank(rank, owner)
    scratch, _ = reqs.reduce_requirements(RANKS, l_rank, 1024, 4)
    return (1024 if l_rank == 0 else 0) + scratch


def frame(rank, owner, device, *, projection, input_bytes):
    row = (rank - owner) % RANKS
    offsets = {}
    cursor = CONTROL.size

    def reserve(name, n):
        nonlocal cursor
        cursor = (cursor + 63) // 64 * 64
        offsets[name] = cursor
        cursor += n

    if projection:
        reserve("wt", 4096)
        reserve("partial", 1024)
    if rank == owner:
        reserve("result", 512)
    reserve("lanes", TABLE_BYTES)
    reserve("comm", comm_bytes(rank, owner))
    reserve("notify", 64)
    size = cursor
    if input_bytes:
        reserve("input", 1024)
    return Frame(rank, owner, device, projection, row, offsets, size, cursor)


# Fixed-window callers reserve the largest occupied rank before allocating other operators.
ARENA = frame(0, 0, 0, projection=True, input_bytes=True).extent
