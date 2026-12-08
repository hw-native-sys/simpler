# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original 120-owner geometry; independent of physical Worker assignment."""

RETICLES = 4

ROWS = 5

COLUMNS = 6

CORES = RETICLES * ROWS * COLUMNS


def core_id(reticle, row, column):
    if not (0 <= reticle < RETICLES and 0 <= row < ROWS and 0 <= column < COLUMNS):
        raise ValueError("invalid reticle coordinate")
    return (reticle * ROWS + row) * COLUMNS + column


def coordinate(owner):
    if not 0 <= owner < CORES:
        raise ValueError("physical owner outside 120-core die")
    reticle, local = divmod(owner, ROWS * COLUMNS)
    row, column = divmod(local, COLUMNS)
    return reticle, row, column


LI_GROUPS = tuple(
    tuple(core_id(query // 2, row, (query % 2) * 3 + column) for column in range(3) for row in range(ROWS))
    for query in range(8)
)

FA_GROUPS = tuple(group[5 * half : 5 * (half + 1)] for group in LI_GROUPS for half in range(2))

ROUTED_UP = tuple(tuple(range(30 * r, 30 * r + 24)) for r in range(3))

SHARED_UP = tuple(range(90, 120)) + tuple(30 * r + lane for r in range(3) for lane in (24, 25))

EXPERT_UP = (*ROUTED_UP, SHARED_UP)
