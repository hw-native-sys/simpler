# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source reticle geometry and native model validation shared by DSv4.1 operators."""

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


# Each query owns three adjacent columns on one reticle. Stripe rank counts
# down a column before advancing to the next column.
LI_GROUPS = tuple(
    tuple(core_id(query // 2, row, (query % 2) * 3 + column) for column in range(3) for row in range(ROWS))
    for query in range(8)
)
# The first two columns of each query hold its two 32-head groups.
FA_GROUPS = tuple(group[5 * half : 5 * (half + 1)] for group in LI_GROUPS for half in range(2))
ROUTED_UP = tuple(tuple(range(30 * r, 30 * r + 24)) for r in range(3))
SHARED_UP = tuple(range(90, 120)) + tuple(30 * r + lane for r in range(3) for lane in (24, 25))
EXPERT_UP = (*ROUTED_UP, SHARED_UP)
EXPERT_DOWN = tuple(tuple(range(30 * r, 30 * r + 20)) for r in range(4))


def require_die(worker, device_ids=(0, 1, 2, 3)):
    """Return the four selected 30-Core windows before deployment starts."""
    devices = tuple(int(value) for value in device_ids)
    if len(devices) != RETICLES or len(set(devices)) != RETICLES:
        raise ValueError("DSv4.1 requires four distinct Devices")
    if len({device // RETICLES for device in devices}) != 1:
        raise ValueError("DSv4.1 selected Devices must share one GM domain")
    memories = [worker.device_memory(worker_id=child) for child in range(RETICLES)]
    for memory in memories:
        memory.get_base_addr(coreid=ROWS * COLUMNS - 1)
        try:
            memory.get_base_addr(coreid=ROWS * COLUMNS)
        except (ValueError, RuntimeError, IndexError):
            continue
        raise ValueError("DSv4.1 requires the selected 30-Core test model")
    return memories
