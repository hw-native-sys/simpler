# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Engram SRAM offsets. The optional tail belongs only to actual lookup owners."""

STATS = 0
PACKET_SRC = 384
ROW_SRC = PACKET_SRC + 12672
STATS_PARTIAL = ROW_SRC + 192
STATS_TOTAL = STATS_PARTIAL + 4 * 256
STATS_SCRATCH = STATS_TOTAL + 4 * 256
NOTIFY = STATS_SCRATCH + 4 * 512
NOTIFY_BYTES = 512
PACKET = NOTIFY + NOTIFY_BYTES
WEIGHT = PACKET + 50688
WEIGHT_SCALES = WEIGHT + 1966080
GATE_WEIGHT = WEIGHT_SCALES + 61440
IMAGE_MASK = GATE_WEIGHT + 1024
KV = IMAGE_MASK + 64
ROWS = KV + 5120
CODES = ROWS + 768
SCALES = CODES + 49152
SHARD = 4096

WINDOWS = 0
MULTIPLIERS = 32
BUCKETS = 64
OFFSETS = 160
COUNT = 256
TABLE_IDS = 260
TABLE_BYTES = 80 * 4 + 80 * 32 + 4 * 4 + 4 * 32 + 20 * 4 + 20 * 32 + 4 * 32
LOOKUP_EXTRA = 51200


def directory(rank):
    return TABLE_BYTES


def lookup_base(rank, observe):
    if not observe:
        return KV
    if rank == 0:
        return SCALES + 1536
    return ROWS + (192 if rank < 4 else 0)


def table_codes(count):
    return (TABLE_IDS + 4 * count + 63) // 64 * 64


def arena_bytes(rank, observe, count):
    end = lookup_base(rank, observe)
    if count:
        end += table_codes(count) + count * 264
    end = (end + 63) // 64 * 64
    if rank < 4:
        end += LOOKUP_EXTRA
    return end
