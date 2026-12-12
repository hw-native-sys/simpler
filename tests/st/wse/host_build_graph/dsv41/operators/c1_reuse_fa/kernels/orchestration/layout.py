# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""C1-owned fetch buffers; sparse attention owns its separate workspace ABI."""

ROLE, PAGE_COUNT, POOL_SLOTS, SPAN_COUNT = 0, 16, 24, 32
SPANS, SELECTION_SOURCE, SELECTION = 128, 256, 2432
VISIBLE, SLOTS, RECORDS, LENGTHS = 4608, 5120, 5632, 46592
PEER_BASES, TABLE = 46720, 46976
SELECTION_BYTES = 513 * 4
CORES = 30


def align(value):
    return (value + 127) & ~127


def arena_layout(page_count, window_bytes, attention_workspace_bytes):
    query = align(TABLE + 4 * page_count)
    sink = query + 32 * 512 * 2
    window = align(sink + 32 * 4)
    workspace = align(window + window_bytes)
    return dict(query=query, sink=sink, window=window, workspace=workspace, bytes=workspace + attention_workspace_bytes)
