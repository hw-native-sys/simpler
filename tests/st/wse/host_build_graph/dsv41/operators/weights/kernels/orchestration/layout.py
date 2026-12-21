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

from .....common.peer_binding import ENDPOINT_BYTES

RANKS = 80
ROWS = 8
CONTROL = struct.Struct("<11I20x")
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
            self.offsets.get("reduction", 0),
            self.offsets.get("gather", 0),
            self.size,
        )

    def reduced_offset(self):
        if self.row >= ROWS:
            raise ValueError("weights rank does not reduce a row")
        return self.offsets["partial"] + (128 * self.row if self.projection else 0)


def frame(rank, owner, device, *, projection, input_bytes):
    row = (rank - owner) % RANKS
    offsets = {}
    cursor = CONTROL.size

    def reserve(name, n):
        nonlocal cursor
        offsets[name] = cursor
        cursor += n

    if projection:
        reserve("wt", 4096)
    if projection or rank == owner:
        reserve("partial", 1024)
    elif row < ROWS:
        reserve("partial", 128)
    if rank == owner:
        reserve("result", 512)
    if row < ROWS:
        reserve("reduction", RANKS * ENDPOINT_BYTES)
    if rank == owner:
        reserve("gather", (ROWS - 1) * ENDPOINT_BYTES)
    size = cursor
    if input_bytes:
        cursor = (cursor + 63) // 64 * 64
        reserve("input", 1024)
    return Frame(rank, owner, device, projection, row, offsets, size, cursor)


# Fixed-window callers reserve the largest occupied rank before allocating other operators.
ARENA = frame(0, 0, 0, projection=True, input_bytes=True).extent
