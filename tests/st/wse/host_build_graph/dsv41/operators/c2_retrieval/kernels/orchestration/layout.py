# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Private source scan allocations; all byte offsets are native ABI views."""


def align(n):
    return (n + 511) // 512 * 512


META = 0
LOCAL_CANDIDATES = 320
BLOCKS = 512


def scores_offset(p):
    return align(BLOCKS + 4 * p)


def work_offset(p):
    return align(scores_offset(p) + max(16, p) * 8 * 2)


def select_work_offset(p):
    return work_offset(p) + 16 * 544


def ids_offset(p):
    return align(select_work_offset(p) + 208 * 1024)


def compact_scores_offset(p, c):
    return align(ids_offset(p) + 4 * c)


def summary_offset(p, c):
    return align(compact_scores_offset(p, c) + 2 * c)


def received_offset(p, c, k, b):
    return align(summary_offset(p, c) + 4 * (2 + 2 * (k + b)))


def prefix_offset(p, c, k, b):
    return 256


def selected_offset(p, c, k, b):
    return align(received_offset(p, c, k, b) + 15 * 4 * (2 + 2 * (k + b)))


def block_output_offset(p, c, k, b):
    return align(selected_offset(p, c, k, b) + 1025 * 4)


def workspace_bytes(p, c, k, b):
    return align(block_output_offset(p, c, k, b) + (4097 * 4 if b else 4))
