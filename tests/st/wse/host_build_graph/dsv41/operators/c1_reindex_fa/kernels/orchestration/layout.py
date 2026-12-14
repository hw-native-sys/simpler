# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native views of original reindex private scan allocations."""


def align(n):
    return (n + 63) // 64 * 64


COUNT, BLOCKS = 256, 320


def history_offset(p):
    return align(BLOCKS + 4 * p)


def scores_offset(p):
    return align(history_offset(p) + 544 * p)


def work_offset(p):
    return align(scores_offset(p) + 32 * p)


def summary_offset(p):
    return work_offset(p) + 4 * 8192


def received_offset(p, k):
    return align(summary_offset(p) + 4 * (1 + 2 * k))


def prefix_offset(p, k):
    return 192


def selected_offset(p, k):
    return align(received_offset(p, k) + 15 * 4 * (1 + 2 * k))


def workspace_bytes(p, k):
    return align(selected_offset(p, k) + 1025 * 4)
