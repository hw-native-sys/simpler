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
REGION_CORES = 36
DEVICE_CORES = RETICLES * REGION_CORES
LOGICAL_OWNERS_PER_REGION = 30
CORES_PER_DEVICE = LOGICAL_OWNERS_PER_REGION
# Single-device deployment places each logical Reticle in one 36-Core synchronization region.
DEFAULT_CORE_IDS = tuple(
    REGION_CORES * (owner // LOGICAL_OWNERS_PER_REGION) + owner % LOGICAL_OWNERS_PER_REGION for owner in range(CORES)
)


def placement_override(core_ids):
    """Validate optional physical Core IDs in logical owner order."""
    if core_ids is None:
        return None
    cores = tuple(core_ids)
    if (
        len(cores) != CORES
        or any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in cores)
        or len(set(cores)) != CORES
    ):
        raise ValueError(f"placement requires {CORES} distinct physical Core IDs in [0, {DEVICE_CORES - 1}]")
    return cores


def region_owner(region, local):
    """Map a reticle-local logical coordinate to its [0, 119] logical owner."""
    return LOGICAL_OWNERS_PER_REGION * region + local


def interleaved_owner(rank):
    """Map a reticle-interleaved logical rank to its [0, 119] logical owner."""
    return region_owner(rank % RETICLES, rank // RETICLES)


def physical_core_id(owner, core_ids=None):
    if type(owner) is not int or not 0 <= owner < CORES:
        raise ValueError(f"logical owner outside [0, {CORES - 1}]")
    if core_ids is not None:
        return core_ids[owner]
    region, local = divmod(owner, LOGICAL_OWNERS_PER_REGION)
    return REGION_CORES * region + local


def cores_for(count, placement):
    mapping = placement_override(placement)
    return tuple(physical_core_id(interleaved_owner(rank), mapping) for rank in range(count))


def device_id(worker, selected=None):
    """Validate the single Device selected by the L2 Worker."""
    if worker.level != 2:
        raise ValueError("DSv4.1 deployment requires an L2 Worker")
    if isinstance(selected, (tuple, list)):
        if len(selected) != 1:
            raise ValueError("DSv4.1 accepts exactly one Device")
        selected = selected[0]
    actual = worker._config.get("device_id", 0)
    if selected is not None and int(selected) != actual:
        raise ValueError("DSv4.1 placement must use the L2 Worker's executing Device")
    return actual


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
