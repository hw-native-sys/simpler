# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Per-Core SRAM workspace allocation for standalone operators and composed layers."""

from .deployment import allocate_frames, require_device_order
from .fixed_global_regions import retained_intervals

__all__ = ["allocate_workspaces", "require_device_order"]


def _available_bytes(worker, window, claims):
    """Find the largest contiguous range usable by alloc_local in this application window."""
    # Read the same reservations as alloc_local, including borrowed root inputs.
    # The allocator remains responsible for the actual reservation and validation.
    with worker._fixed_memory_lock:
        occupied = [
            (offset, size)
            for _, origin, offset, size in worker._fixed_allocations.values()
            if origin == window.identity
        ]
        occupied.extend(
            (offset, size) for origin, offset, size in worker._fixed_input_ranges if origin == window.identity
        )
    cursor = largest = skipped = 0
    for offset, size in sorted(occupied) + [(window.nbytes, 0)]:
        # alloc_local uses first fit and cannot see fixed cache claims. A later
        # hole is reachable only if the request exceeds every earlier hole.
        gap = max(0, offset - cursor) // 128 * 128
        if gap > skipped:
            start = window.base + cursor
            limit = next((a for a, b in claims if b > start), start + gap)
            usable = min(gap, (limit - start) // 128 * 128)
            if usable > skipped:
                largest = usable
            skipped = gap
        cursor = (max(cursor, offset + size) + 127) // 128 * 128
    return largest // 128 * 128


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
            requests.setdefault(child, {}).setdefault(core, []).append(stage["workspace"])

    # Workspace lives only as long as this batch. Retaining an output for the
    # next batch must not retain the producer's temporary allocation.
    children = sorted(requests)
    memories = tuple(batch.worker.device_memory(worker_id=child) for child in children)
    rows = tuple(tuple(requests[child]) for child in children)
    claims = retained_intervals(batch.worker)
    # Fixed root outputs (e.g. Scan selection headers) are planned before
    # initialization and do not yet appear in the Worker allocation ledger.
    roots = ((v.base, v.base + v.span) for v in batch._roles if v.tensor.buffer.identity == v.window.identity)
    claims = sorted((*claims, *roots))
    sizes = []
    for child, memory, cores in zip(children, memories, rows, strict=True):
        counts = []
        for core in cores:
            if bytes_per_stage is not None:
                counts.append(bytes_per_stage * len(requests[child][core]))
                continue
            size = _available_bytes(batch.worker, memory.get_base_addr(coreid=core), claims)
            if size < 128 * len(requests[child][core]):
                raise MemoryError(f"No aligned workspace on child {child}, Core {core}")
            counts.append(size)
        sizes.append(counts)
    windows, _ = allocate_frames(batch, memories, rows, sizes)
    for child, cores, addresses in zip(children, rows, windows, strict=True):
        for core, address in zip(cores, addresses, strict=True):
            users = requests[child][core]
            units, extra = divmod(address.nbytes // 128, len(users))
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
