# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private native binding layout for the source sparse-attention deployment."""

META = 0
QUERY = 64
ALL_STATS = QUERY + 64 * 512 * 2
STAT_SRC = ALL_STATS + 5 * 32 * 4
STAT_SCRATCH = STAT_SRC + 128
COMM_ACK = STAT_SCRATCH + 640
COMM_NOTIFY = COMM_ACK + 64
COMM_NOTIFY_BYTES = 320
MAX_NOTIFY = COMM_NOTIFY + 16
STATS_TABLE = COMM_NOTIFY + 128
PARTIAL_O = COMM_NOTIFY + COMM_NOTIFY_BYTES
GATHERED_O = PARTIAL_O + 64 * 512 * 4
OUTPUT = GATHERED_O + 20 * 512 * 4
WORKSPACE_BYTES = OUTPUT + 32 * 512 * 2
SINK_BYTES = 128
MASK_BYTES = 512
PAIR_BYTES = 40
REUSE = 1 << 40
DYNAMIC_COUNTS = 1 << 41
PAGED_FIELDS = ("workspace", "query", "window", "pages")
FIELDS = (
    "workspace",
    "query",
    "sink",
    "positions",
    "window",
    "cache",
    "selection",
    "visible",
    "records",
    "lengths",
    "pages",
)
