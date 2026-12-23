# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source reticle geometry and native model validation shared by DSv4.1 operators."""

from collections.abc import Mapping, Set
from contextlib import ExitStack

from . import fixed_global_regions as storage
from .host_binding import core_words, pack_cores
from .topology import COLUMNS, CORES, FA_GROUPS, LI_GROUPS, RETICLES, ROWS, coordinate, core_id

__all__ = [
    "allocate_workspaces",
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
    "require_die",
    "require_collective_die",
    "core_lists",
    "allocate_frames",
    "FrameInputs",
    "place_blocks",
    "pack_core_list",
    "CORE_LIST_WORDS",
    "balanced_expert_placement",
]

CORE_LIST_WORDS = core_words(ROWS * COLUMNS)

SOURCE_REVISION = "1e53e700343148eaa3e2558e289881e531afcf97"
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


def require_collective_die(worker, device_ids):
    """Match child tensor order to physical collective endpoints before any upload."""
    devices = tuple(device_ids)
    if tuple(worker._config["device_ids"]) != devices:
        raise ValueError("Collective device_ids must match Worker device order")
    return devices


def _ordered_values(values):
    if isinstance(values, (Mapping, Set, str, bytes)):
        raise ValueError("placement requires ordered rows of Core IDs")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("placement requires iterable rows of Core IDs") from exc


def core_lists(placement, counts, *, first_core=0):
    """Validate per-Device rows indexed by local logical Block."""
    counts = (counts,) * RETICLES if isinstance(counts, int) else tuple(counts)
    if len(counts) != RETICLES or any(type(n) is not int or not 0 <= n <= ROWS * COLUMNS for n in counts):
        raise ValueError("expected one Block count in [0, 30] per Device")
    rows = (
        tuple(tuple(range(first_core, first_core + count)) for count in counts)
        if placement is None
        else tuple(_ordered_values(row) for row in _ordered_values(placement))
    )
    if len(rows) != RETICLES:
        raise ValueError("placement requires one Core list per Device")
    for row, count in zip(rows, counts, strict=True):
        if len(row) != count or any(type(core) is not int or not 0 <= core < ROWS * COLUMNS for core in row):
            raise ValueError(f"placement requires {count} valid physical Core IDs per Device")
        if len(set(row)) != count:
            raise ValueError("placement requires distinct physical Cores within each Device")
    return rows


def place_blocks(defaults, placement):
    """Keep each logical rank on its child, applying rows in local submission order."""
    defaults = tuple(defaults)
    local = [[] for _ in range(RETICLES)]
    for child, core in defaults:
        local[child].append(core)
    rows = core_lists(local if placement is None else placement, tuple(map(len, local)))
    by_child = tuple(map(iter, rows))
    return tuple((child, next(by_child[child])) for child, _ in defaults)


def pack_core_list(row):
    """Match CoreList in core_placement.h: twelve 5-bit Core IDs per scalar."""
    return pack_cores(row, capacity=ROWS * COLUMNS, core_limit=ROWS * COLUMNS)


def balanced_expert_placement(device_ids=(0, 1, 2, 3), *, remapped=False, placement=None):
    """Map source ranks to balanced Core owners, keeping four expert roots apart.

    This Host binding has no source mathematical counterpart. Source rank order
    stays unchanged: 0..79 occupy twenty Cores per Device and 80..119 ten more.
    The optional remap reverses all 120 physical Core owners, including roots.
    """
    devices = tuple(int(device) for device in device_ids)
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("expert placement requires four distinct physical Devices")
    physical = tuple(reversed(devices)) if remapped else devices
    selected = {0: 0, 30: 1, 60: 2, 90: 3}
    counts = [1, 1, 1, 0]
    for rank in range(80):
        if rank not in selected:
            child = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = child
            counts[child] += 1
    counts[3] += 1
    for rank in range(80, 120):
        if rank not in selected:
            child = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = child
            counts[child] += 1
    next_core = [1] * 4
    result = []
    for rank in range(120):
        child = selected[rank]
        core = 0 if rank in (0, 30, 60, 90) else next_core[child]
        if core:
            next_core[child] += 1
        if remapped:
            core = 29 - core
        # Child indices always refer to the original selected Device list.
        actual_child = devices.index(physical[child])
        result.append((actual_child, core, physical[child]))
    slots = place_blocks(((child, core) for child, core, _ in result), placement)
    return tuple((child, core, devices[child]) for child, core in slots)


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


def allocate_frames(batch, memories, rows, sizes):
    """Allocate per-role frames in launch order and register rollback immediately."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    cleanup = ExitStack()
    batch.callback(cleanup.close)
    windows = []
    for child, (memory, cores) in enumerate(zip(memories, rows, strict=True)):
        counts = (sizes,) * len(cores) if isinstance(sizes, int) else sizes[child]
        if len(set(cores)) != len(cores) or len(counts) != len(cores):
            raise ValueError("expected one frame size per distinct physical Core")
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
        windows.append(tuple(by_core[core] for core in cores))
    return tuple(windows), cleanup


def allocate_workspaces(batch, *stages):
    """Finalize per-Core workspace after all stages have allocated their I/O."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    requests = {}
    for stage in stages:
        if stage["batch"] is not batch or "workspace" in stage:
            raise ValueError("workspace requires an unbound stage from the current batch")
        stage["workspace"] = {}
        for child, core in stage["workspace_cores"]:
            requests.setdefault(child, {}).setdefault(core, []).append(stage["workspace"])

    # Workspace lives only as long as this batch. Retaining an output for the
    # next batch must not retain the producer's temporary allocation.
    for child, by_core in requests.items():
        memory = batch.worker.device_memory(worker_id=child)
        addresses = memory.alloc_remaining_local(tuple(by_core))
        batch.callback(memory.free_local, addresses)
        storage.allocated(batch.worker, addresses)
        for (core, users), address in zip(by_core.items(), addresses, strict=True):
            units, extra = divmod(address.nbytes // 128, len(users))
            if not units:
                raise MemoryError(f"No aligned workspace for {len(users)} stages on child {child}, Core {core}")
            start = 0
            for index, workspace in enumerate(users):
                size = (units + (index < extra)) * 128
                target = address + start
                owner = dict(child=child, core=core)
                workspace[child, core] = batch.view(target.tensor((size,), DataType.UINT8), address=target, **owner)
                # Reset only the deployment marker. C++ initializes the used prefix on first launch.
                batch.workspace(target.tensor((1,), DataType.UINT8), address=target, data=0, **owner)
                rest = target + 1
                batch.workspace(rest.tensor((size - 1,), DataType.UINT8), address=rest, **owner)
                start += size
