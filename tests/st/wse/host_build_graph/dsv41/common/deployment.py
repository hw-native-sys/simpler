# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source reticle geometry and native model validation shared by DSv4.1 operators."""

from contextlib import ExitStack

from . import fixed_global_regions as storage
from .host_binding import physical_core_words
from .topology import (
    COLUMNS,
    CORES,
    FA_GROUPS,
    LI_GROUPS,
    RETICLES,
    ROWS,
    coordinate,
    core_id,
    physical_core_id,
    region_owner,
)

__all__ = [
    "COLUMNS",
    "CORES",
    "FA_GROUPS",
    "LI_GROUPS",
    "RETICLES",
    "ROWS",
    "coordinate",
    "core_id",
    "SOURCE_REVISION",
    "ROUTED_UP",
    "SHARED_UP",
    "EXPERT_UP",
    "EXPERT_DOWN",
    "allocate_frames",
    "FrameInputs",
    "physical_core_words",
    "PHYSICAL_CORE_WORDS",
    "logical_core_rows",
    "expert_owners",
]

SOURCE_REVISION = "1e53e700343148eaa3e2558e289881e531afcf97"
PHYSICAL_CORE_WORDS = 15
ROUTED_UP = tuple(tuple(range(region_owner(r, 0), region_owner(r, 24))) for r in range(3))
SHARED_UP = tuple(range(region_owner(3, 0), CORES)) + tuple(
    region_owner(r, lane) for r in range(3) for lane in (24, 25)
)
EXPERT_UP = (*ROUTED_UP, SHARED_UP)
EXPERT_DOWN = tuple(tuple(range(region_owner(r, 0), region_owner(r, 20))) for r in range(RETICLES))


def logical_core_rows(placement, counts, *, first_core=0):
    """Validate ordered logical Core rows inside the one-device placement."""
    counts = (counts,) * 4 if isinstance(counts, int) else tuple(counts)
    if len(counts) != 4 or any(type(n) is not int or n < 0 or n > 30 for n in counts):
        raise ValueError("expected four ordered logical Core row counts")
    if placement is None:
        return tuple(tuple(range(first_core, first_core + count)) for count in counts)
    rows = tuple(tuple(row) for row in placement)
    if len(rows) != 4 or any(len(row) != count for row, count in zip(rows, counts, strict=True)):
        raise ValueError("placement row lengths differ from the expected logical layout")
    if any(type(core) is not int or not 0 <= core < 30 for row in rows for core in row):
        raise ValueError("placement contains an invalid logical Core")
    if any(len(set(row)) != len(row) for row in rows):
        raise ValueError("placement contains duplicate logical Cores within a row")
    return rows


def expert_owners(*, placement=None, remapped=False):
    """Map source ranks to balanced Core owners, keeping four expert roots apart.

    This Host binding has no source mathematical counterpart. Source rank order
    stays unchanged: 0..79 occupy twenty Cores per logical region and 80..119 ten more.
    The optional remap reverses all 120 physical Core owners, including roots.
    """
    selected = {0: 0, 30: 1, 60: 2, 90: 3}
    counts = [1, 1, 1, 0]
    for rank in range(80):
        if rank not in selected:
            region = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = region
            counts[region] += 1
    counts[3] += 1
    for rank in range(80, 120):
        if rank not in selected:
            region = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = region
            counts[region] += 1
    next_core = [1] * 4
    result = []
    for rank in range(120):
        region = selected[rank]
        core = 0 if rank in (0, 30, 60, 90) else next_core[region]
        if core:
            next_core[region] += 1
        if remapped:
            core = 29 - core
        result.append(physical_core_id(region_owner(region, core), placement))
    return tuple(result)


class FrameInputs:
    """Keep the actual static writes and peer tables with the frame's last owner."""

    def __init__(self, batch):
        self.batch = batch
        self.views = []

    def write(self, view, data):
        self.batch.input(view, data=data)
        self.views.append(view)

    def retain(self, cleanup, tables=()):
        self.views.extend(tables)
        spans = tuple(storage.region("frame input", view.address, view.nbytes) for view in self.views)
        storage.begin_writes(self.batch.worker, spans)
        image = storage.Image(self.batch.worker, spans)
        # The frame stack moves between completed producers and their readers.
        # Its callback keeps the image alive even when the first batch retires.
        image.retain(self.batch.worker, cleanup)
        self.views.clear()
        return image


def allocate_frames(batch, cores, sizes):
    """Allocate per-role frames on the single L2 Device and register rollback immediately."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    memory = batch.worker.device_memory()
    cores = tuple(cores)
    counts = (sizes,) * len(cores) if isinstance(sizes, int) else tuple(sizes)
    if len(set(cores)) != len(cores) or len(counts) != len(cores):
        raise ValueError("expected one frame size per distinct physical Core")
    cleanup = ExitStack()
    batch.callback(cleanup.close)
    grouped = {}
    for core, count in zip(cores, counts, strict=True):
        if type(count) is not int or count <= 0:
            raise ValueError("frame size must be positive")
        grouped.setdefault(count, []).append(core)
    by_core = {}
    for count, owners in grouped.items():
        addresses = memory.alloc_local(tuple(owners), shape=(count,), dtype=DataType.UINT8)
        cleanup.callback(memory.free_local, addresses)
        storage.allocated(batch.worker, addresses)
        by_core.update(zip(owners, addresses, strict=True))
    return tuple(by_core[core] for core in cores), cleanup
