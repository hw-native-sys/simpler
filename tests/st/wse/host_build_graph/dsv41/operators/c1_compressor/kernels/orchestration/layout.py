# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Projection frames in physical Block order, with independent public rows per batch."""

import struct

from .....common import collective_reqs as reqs

ROWS = 8
RANKS = 80
MISSING = 0xFFFFFFFF
PROJECT, NORMALIZE, CACHE = range(3)
ROW_BYTES = 512 * 4
LANES_BYTES = 80 * 4 + 2 * 80 * 32 + 8 * 4 + 2 * 8 * 32


class Frame:
    def __init__(self, row, mode, batches, gathers, host, input_plan_sizes=(0, 0), *, rank=0):
        self.row = row
        self.gathers = gathers
        owner = row != MISSING
        self.fields = {"header": (0, 128), "wk": (128, 65536)}
        self.size = 65664
        self.reserve("partial0", 16384)
        split = batches == 2 and owner and mode != CACHE
        if split:
            self.reserve("partial1", 16384)
        if owner and mode != PROJECT:
            self.reserve("gamma", 2048)
        self.reserve("lanes", LANES_BYTES)
        ar_scratch, _ = reqs.allreduce_requirements(RANKS, rank, 16384, 4)
        self.reserve("comm", 16384 + ar_scratch)
        self.reserve("notify", 384)
        for b in range(batches):
            if input_plan_sizes[b]:
                self.reserve(f"input_plan{b}", input_plan_sizes[b])
                self.reserve(f"input_notify{b}", 64)
            if owner and mode != PROJECT:
                self.reserve(f"normalized{b}", 1024)
        if mode == CACHE and owner:
            self.reserve("rotation", 256 * batches)
            self.reserve("rotated", 128)
        if gathers:
            self.reserve("scratch", 1024 * batches)
        self.workspace = self.size
        for b in range(batches):
            if host[b]:
                self.reserve(f"x{b}", 1024)

    def reserve(self, name, nbytes):
        start = (self.size + 63) // 64 * 64
        self.fields[name] = start, nbytes
        self.size = start + nbytes

    def offset(self, name):
        return self.fields.get(name, (0, 0))[0]

    def header(self, slots):
        return struct.pack(
            "<19I52x",
            self.row,
            self.gathers,
            self.offset("partial0"),
            self.offset("partial1") or self.offset("partial0"),
            self.offset("gamma"),
            self.offset("normalized0"),
            self.offset("normalized1"),
            self.offset("rotation"),
            self.offset("rotated"),
            *slots,
            self.offset("scratch"),
            self.offset("lanes"),
            self.offset("comm"),
            self.offset("notify"),
            self.offset("input_plan0"),
            self.offset("input_plan1"),
            self.offset("input_notify0"),
            self.offset("input_notify1"),
        )
