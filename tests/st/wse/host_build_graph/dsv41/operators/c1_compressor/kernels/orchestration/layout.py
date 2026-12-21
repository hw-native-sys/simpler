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

ROWS = 8
MISSING = 0xFFFFFFFF
PROJECT, COLLECT, CACHE = range(3)


class Frame:
    def __init__(self, row, mode, batches, gathers, host):
        self.row = row
        self.gathers = gathers
        owner = row != MISSING
        self.fields = {"header": (0, 64), "wk": (64, 65536)}
        self.size = 65600
        self.reserve("partial0", 16384)
        split = batches == 2 and owner and mode != CACHE
        if split:
            self.reserve("partial1", 16384)
        if owner:
            if mode != PROJECT:
                self.reserve("gamma", 2048)
            self.reserve("table0", 3200)
            if split:
                self.reserve("table1", 3200)
        for b in range(batches):
            if mode == COLLECT:
                self.reserve(f"query{b}", 17408)
                self.reserve(f"latent{b}", 8192)
                self.reserve(f"peers{b}", 40 * (ROWS - int(owner)))
            if mode == CACHE and owner:
                self.reserve(f"normalized{b}", 1024)
                self.reserve(f"peers{b}", 40 * (ROWS + b))
        if mode == CACHE and owner:
            self.reserve("rotation", 256 * batches)
            self.reserve("rotated", 128)
        if gathers:
            self.reserve("scratch", 1024)
        self.workspace = self.size
        for b in range(batches):
            if host[b]:
                self.reserve(f"x{b}", 1024)
            elif gathers & (1 << b):
                self.reserve(f"source{b}", 40)

    def reserve(self, name, nbytes):
        start = (self.size + 63) // 64 * 64
        self.fields[name] = start, nbytes
        self.size = start + nbytes

    def offset(self, name):
        return self.fields.get(name, (0, 0))[0]

    def header(self, mode, slots):
        field = "normalized" if mode == CACHE else "latent"
        return struct.pack(
            "<16I",
            self.row,
            self.gathers,
            self.offset("partial0"),
            self.offset("partial1") or self.offset("partial0"),
            self.offset("table0"),
            self.offset("table1") or self.offset("table0"),
            self.offset("gamma"),
            self.offset(field + "0"),
            self.offset(field + "1"),
            self.offset("peers0"),
            self.offset("peers1"),
            self.offset("rotation"),
            self.offset("rotated"),
            *slots,
            self.offset("scratch"),
        )
