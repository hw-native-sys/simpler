# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Per-Core SRAM workspace allocation for standalone operators and composed layers."""

from . import fixed_global_regions
from .deployment import allocate_frames
from .topology import device_id


def require_device_order(worker, device_ids):
    """Validate the single L2 Device selected by the Worker before allocation."""
    return (device_id(worker, device_ids),)


def _available_bytes(worker, window, *, batch=None):
    """Find the largest contiguous range usable by alloc_local without overlapping fixed or root-aliased ranges."""
    # Read the same reservations as alloc_local, including borrowed root inputs.
    # alloc_local places at the lowest free gap that fits; cap each gap before
    # any fixed_global_regions retained/active image or root-aliased batch view
    # (e.g. cand_pool / selection_fa fixed outputs) so alloc_local never spans
    # across a fixed cache or selection header.
    with worker._fixed_memory_lock:
        occupied = [
            (offset, size)
            for _, origin, offset, size in worker._fixed_allocations.values()
            if origin == window.identity
        ]
        occupied.extend(
            (offset, size) for origin, offset, size in worker._fixed_input_ranges if origin == window.identity
        )
    fixed = list(fixed_global_regions.occupied_ranges(worker, window))
    if batch is not None:
        fixed.extend(
            (view.offset, view.offset + view.span)
            for view in batch._roles
            if view.window.identity == window.identity
            and view.tensor.buffer.identity == window.identity
            and view.span > 0
        )
        fixed.sort()
    cursor = 0
    gaps = []
    for offset, size in sorted(occupied) + [(window.nbytes, 0)]:
        if offset > cursor:
            gaps.append((cursor, offset))
        cursor = (max(cursor, offset + size) + 127) // 128 * 128
    best = 0
    max_earlier = 0
    for start, end in gaps:
        limit = end
        for fixed_start, fixed_end in fixed:
            if fixed_end <= start:
                continue
            if fixed_start <= start:
                limit = start
                break
            limit = min(limit, fixed_start)
            break
        safe = (limit - start) // 128 * 128
        if safe > max_earlier:
            best = max(best, safe)
        max_earlier = max(max_earlier, (end - start) // 128 * 128)
    return best


def allocate_workspaces(batch, *stages, bytes_per_stage=None):
    """Split free SRAM by default, or reserve a fixed share for each stage in a multi-layer batch."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    if bytes_per_stage is not None and (
        type(bytes_per_stage) is not int or bytes_per_stage <= 0 or bytes_per_stage % 128
    ):
        raise ValueError("workspace share must be a positive multiple of 128 bytes")
    requests = {}
    for stage in stages:
        if stage["batch"] is not batch or "workspace" in stage:
            raise ValueError("workspace requires an unbound stage from the current batch")
        stage["workspace"] = {}
        for child, core in stage["workspace_cores"]:
            if child != 0:
                raise ValueError("DSv4.1 single-Device workspace requires child 0")
            requests.setdefault(core, []).append(stage["workspace"])
    if not requests:
        return

    # Workspace lives only as long as this batch. Retaining an output for the
    # next batch must not retain the producer's temporary allocation.
    memory = batch.worker.device_memory()
    cores = tuple(requests)
    sizes = []
    for core in cores:
        if bytes_per_stage is not None:
            sizes.append(bytes_per_stage * len(requests[core]))
            continue
        size = _available_bytes(batch.worker, memory.get_base_addr(coreid=core), batch=batch)
        if size < 128 * len(requests[core]):
            raise MemoryError(f"No aligned workspace on Core {core}")
        sizes.append(size)
    addresses, _ = allocate_frames(batch, cores, sizes)
    for core, address in zip(cores, addresses, strict=True):
        users = requests[core]
        units, extra = divmod(address.nbytes // 128, len(users))
        start = 0
        for index, workspace in enumerate(users):
            size = (units + (index < extra)) * 128
            target = address + start
            owner = dict(child=0, core=core)
            workspace[0, core] = batch.view(target.tensor((size,), DataType.UINT8), address=target, **owner)
            # Reset only the deployment marker. C++ initializes the used prefix on first launch.
            batch.workspace(target.tensor((1,), DataType.UINT8), address=target, data=0, **owner)
            rest = target + 1
            batch.workspace(rest.tensor((size - 1,), DataType.UINT8), address=rest, **owner)
            start += size
