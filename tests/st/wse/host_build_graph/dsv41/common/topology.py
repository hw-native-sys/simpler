# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pure DSv4.1 topology. Core IDs are reticle-major, then row-major."""

RETICLES = 4
ROWS = 5
COLUMNS = 6
CORES = RETICLES * ROWS * COLUMNS
CORES_PER_DEVICE = ROWS * COLUMNS
# Single-device Retrieval places each logical Reticle in one 36-Core synchronization region.
DEFAULT_CORE_IDS = tuple(36 * (owner // CORES_PER_DEVICE) + owner % CORES_PER_DEVICE for owner in range(CORES))


def scope_placement(scope_owners=None):
    """Map logical die owners to physical owners without crossing a Device boundary."""
    if scope_owners is None:
        return tuple(range(CORES))
    owners = tuple(scope_owners)
    if (
        len(owners) != CORES
        or any(
            type(core) is not int or core // CORES_PER_DEVICE != i // CORES_PER_DEVICE for i, core in enumerate(owners)
        )
        or len(set(owners)) != CORES
    ):
        raise ValueError("scope_owners requires a permutation of the 30 Cores within each Device")
    return owners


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


# Each query owns three adjacent columns on one reticle. Stripe rank counts
# down a column before advancing to the next column.
LI_GROUPS = tuple(
    tuple(core_id(query // 2, row, (query % 2) * 3 + column) for column in range(3) for row in range(ROWS))
    for query in range(8)
)
# The first two columns of each query hold its two 32-head groups.
FA_GROUPS = tuple(group[5 * half : 5 * (half + 1)] for group in LI_GROUPS for half in range(2))
