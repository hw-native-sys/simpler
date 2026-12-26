# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind certified compact Q, Window and Scan results to the ordered five-lane reduction."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType

from .....common import fixed_global_regions as storage
from .....common.c1_cache import cache_slots
from .....common.deployment import FA_GROUPS, allocate_frames
from .....common.peer_binding import prepare_sram_peers
from .....common.topology import REGION_CORES, physical_core_id
from .deploy import compact_rows
from .layout import GATHERED_O, MASK_BYTES, PAIR_BYTES, PARTIAL_O, SINK_BYTES, WORKSPACE_BYTES


@dataclass(frozen=True)
class PagedFields:
    cores: tuple
    allocations: tuple
    cleanup: object
    workspaces: dict
    bindings: dict
    roles: tuple
    pool: tuple
    source: object = None


def _assign(token, selection, count, page_sites, row, *, fixed, child=None):
    """Give distinct nonempty cache segments to available selection sources, keeping each half's output fixed."""
    child = token // 2 if child is None else child
    if any(site[0] != child for site in selection):
        raise ValueError("a paged reader requires local Device Scan completion")
    cores = list(row)
    active = list(range(1, (count + 127) // 128 + 1))
    if not fixed:
        for source, lane in zip(sorted(core for _, core in selection if core in row), active, strict=False):
            old = cores.index(source)
            new = old // 5 * 5 + lane
            cores[old], cores[new] = cores[new], cores[old]
    roots = tuple(cores[5 * h : 5 * h + 5].index(row[5 * h]) for h in (0, 1))
    primary = {}
    for lane in active:

        def cost(half):
            site = child, cores[5 * half + lane]
            return site not in selection, site not in page_sites, half

        primary[lane] = min((0, 1), key=cost)
    return cores, roots, primary


def _sources(batch, front, devices, name, shape, dtype):
    descriptor = front["outputs"][name]
    if (
        front["batch"] is not batch
        or front["worker"] is not batch.worker
        or descriptor["layout"] != "fa_source_owner_order"
        or tuple(descriptor["device_ids"]) != devices
    ):
        raise ValueError("attention producer belongs to another Worker or mapping")
    sources = {}
    for group in FA_GROUPS:
        for owner in group:
            core = physical_core_id(owner, front.get("physical_cores"))
            panel = owner // 30
            source = descriptor["operands"][panel][core]
            endpoint = front.outputs[name][owner]
            if (
                (source.child, source.core, source.device) != (0, core, devices[0])
                or (endpoint.child, endpoint.core, endpoint.device_id) != (0, core, devices[0])
                or source.base != endpoint.address.base
                or source.nbytes != endpoint.nbytes
                or not source.contiguous
                or tuple(source.tensor.shapes) != shape
                or source.tensor.dtype != dtype.value
                or source.tensor != descriptor["windows"][panel][core]
            ):
                raise ValueError(f"invalid completed {name} replica")
            # This is the actual in-graph writer, not a second borrowed input.
            batch.indirect_input(source)
            sources[0, core] = source
    return sources


def _window(visible, remote):
    if not remote:
        return visible, np.empty(0, "<i4")
    return compact_rows(visible)


def _plan(batch, inputs, devices, cores):
    front, scan, main = inputs["front"], inputs["scan"], inputs["main_cache"]
    if scan.batch is not batch or scan.device_ids != devices:
        raise ValueError("paged attention requires this batch's Scan result")
    q = _sources(batch, front, devices, "query", (32, 512), DataType.BFLOAT16)
    window = _sources(batch, front, devices, "window", (256, 544), DataType.UINT8)
    table = np.asarray(inputs["table"])
    pages = main["pages"]
    if table.ndim != 1 or table.dtype.kind not in "iu" or not np.array_equal(main["table"], table):
        raise ValueError("paged attention needs the main cache producer's page order")
    pages["image"].verify(batch.worker, devices, pages, words=table, batch=batch)
    sites = {site: rank for rank, site in pages["owner_placement"].items()}
    slots = main["pool"]["shape"][0]
    visible = np.asarray(inputs["visible"])
    if visible.shape != (8, 128) or visible.dtype.kind not in "iu" or np.any(visible < -1) or np.any(visible >= 256):
        raise ValueError("Window slots must be -1 or row indices in the producer's 256 records")
    rows, sizes = [[] for _ in cores], [[] for _ in cores]
    roles = [0] * len(cores)
    plans = {}
    for t in range(8):
        panel = t // 2
        child = 0
        selection = scan.selection[t]
        f = scan.frames[t, 0]
        if set(selection) != {f.merge, f.root} or any(
            (view.child, view.core) != site or view.nbytes != 4 * (f.count + 1) for site, view in selection.items()
        ):
            raise ValueError("attention needs the exact Scan selection header on its producer")
        cache_slots(table, slots, 0, f.visible)
        first = 10 * (t % 2)
        assigned, roots, primary = _assign(
            t, selection, f.count, sites, cores[panel][first : first + 10], fixed=inputs["fixed_receivers"], child=child
        )
        rows[panel].extend(assigned)
        for h in (0, 1):
            root = roots[h]
            roles[panel] |= root << (20 + 3 * (2 * (t % 2) + h))
            group = tuple((0, physical_core_id(o, front.get("physical_cores"))) for o in FA_GROUPS[2 * t + h])
            for lane in range(5):
                key = t, h, lane
                core = assigned[5 * h + lane]
                site = child, core
                query = q[site] if site in group else q[group[0]]
                start = 128 * (lane - 1) if lane else 0
                count = max(0, min(128, f.count - start)) if lane else 128
                reader = primary.get(lane) == h
                if lane and count:
                    roles[panel] |= 1 << (first + 5 * h + lane)
                    if reader:
                        roles[panel] |= h << (32 + 4 * (t % 2) + lane - 1)
                remote = lane == 0 and site not in window
                slots_in_lane, unique = _window(visible[t].astype("<i4"), remote) if lane == 0 else (None, ())
                local_id = reader and site in selection
                role = (
                    (t % 2)
                    | h << 1
                    | reader << 2
                    | root << 3
                    | remote << 6
                    | local_id << 7
                    | start << 8
                    | f.visible << 18
                )
                words = (f.visible + 127) // 128 if reader else 0
                extra = (WORKSPACE_BYTES if lane == root else GATHERED_O) + SINK_BYTES + MASK_BYTES
                size = extra + (512 + 4 * len(unique) if not lane else PAIR_BYTES if reader else 0)
                sizes[panel].append(size)
                plans[key] = dict(
                    size=size,
                    root=root,
                    extra=extra,
                    query=query.tensor,
                    metadata=(1, 1, 2, words, slots, count, role, len(unique)),
                    window=window.get(site, window[group[0]]).tensor if not lane else None,
                    visible=slots_in_lane,
                    unique=unique,
                    source=selection[site if local_id else f.root] if reader else None,
                    rank=sites.get(site),
                )
    return plans, tuple(map(tuple, rows)), sizes, tuple(roles)


def _pages(batch, memory, cleanup, plan, child, core, table, pages, initialized):
    count = plan["metadata"][3]
    rank = plan["rank"]
    if rank is not None:
        address = pages["endpoints"][rank].address
        return batch.view(address.tensor((count,), DataType.UINT32), child=child, core=core, address=address).tensor
    allocation = memory.alloc_local((core,), shape=(count,), dtype=DataType.UINT32)
    cleanup.callback(memory.free_local, allocation)
    storage.allocated(batch.worker, allocation)
    address = allocation[0]
    page_view = batch.view(address.tensor((count,), DataType.UINT32), child=child, core=core, address=address)
    batch.input(page_view, data=table[:count].tobytes())
    initialized.append(page_view)
    return page_view.tensor


def allocate_fields(batch, memories, rows, sizes, roles, *, publish=False):
    if len(memories) != 1:
        raise ValueError("paged attention requires one Device memory view")
    check_groups(rows, roles, publish=publish)
    flat, cleanup = allocate_frames(
        batch, tuple(k for row in rows for k in row), tuple(n for row in sizes for n in row)
    )
    return tuple(flat[i : i + 20] for i in range(0, 80, 20)), cleanup


def check_groups(rows, roles, *, publish=False):
    """Count the K134 Groups that share the cross-region pool in this Task."""
    capacity = 8
    all_regions = {core // REGION_CORES for row in rows for core in row}
    crossing_pairs = {}
    crossing_heads = {}
    for panel, (row, mask) in enumerate(zip(rows, roles, strict=True)):
        for head in range(4):
            start = 5 * head
            regions = {row[i] // REGION_CORES for i in range(start, start + 5)}
            if len(regions) > 1:
                crossing_heads[4 * panel + head] = sorted(regions)
        for token in range(2):
            start = 10 * token
            regions = {row[i] // REGION_CORES for i in range(start, start + 10) if mask & (1 << i)}
            if len(regions) > 1:
                crossing_pairs[2 * panel + token] = sorted(regions)
    required = len(crossing_pairs) + len(crossing_heads) + int(publish and len(all_regions) > 1)
    if required > capacity:
        raise ValueError(
            f"K134 needs {required} cross-region Group slots, capacity {capacity}. "
            f"Head regions: {crossing_heads}. Token pair regions: {crossing_pairs}. "
            f"Attention Group regions: {sorted(all_regions)}"
        )


def fields(batch, inputs, devices, cores, memories, workspace, initialized, *, publish=False):
    sink = np.asarray(inputs["sink"], "<f4")
    if sink.shape != (64,):
        raise ValueError("paged attention requires a sink per head")
    plans, rows, sizes, roles = _plan(batch, inputs, devices, cores)
    frames, cleanup = allocate_fields(batch, memories, rows, sizes, roles, publish=publish)
    workspaces = {}
    for t, h, lane in plans:
        panel, local = t // 2, 10 * (t % 2) + 5 * h + lane
        workspaces[t, h, lane] = frames[panel][local]
    main = inputs["main_cache"]
    for (t, h, lane), plan in plans.items():
        panel, local = t // 2, 10 * (t % 2) + 5 * h + lane
        child = 0
        address = workspaces[t, h, lane]
        core = rows[panel][local]

        def field(offset, shape, dtype=DataType.UINT8):
            start = address + offset
            return batch.view(start.tensor(shape, dtype), address=start, child=child, core=core)

        def static(offset, data, dtype):
            view = field(offset, data.shape, dtype)
            batch.input(view, data=data.tobytes())
            initialized.append(view)

        root = lane == plan["root"]
        end = WORKSPACE_BYTES if root else GATHERED_O
        count = plan["metadata"][5]
        valid = np.arange(128) < count if lane else plan["visible"] >= 0
        workspace(batch, field, initialized, compact=True, root=root)
        static(0, np.array(plan["metadata"], "<u8"), DataType.UINT64)
        static(end, sink[32 * h : 32 * h + 32], DataType.FLOAT32)
        static(end + SINK_BYTES, np.where(valid, 0.0, -np.inf).astype("<f4"), DataType.FLOAT32)
        extra = plan["extra"]
        if not lane:
            static(extra, plan["visible"], DataType.INT32)
            if len(plan["unique"]):
                static(extra + 512, plan["unique"], DataType.INT32)
        else:
            plan["window"] = address.tensor((1,), DataType.UINT8)
        if plan["source"] is None:
            plan["pages"] = address.tensor((1,), DataType.UINT32)
            continue
        plan["pages"] = _pages(
            batch, memories[child], cleanup, plan, child, core, main["table"], main["pages"], initialized
        )
        other = workspaces[t, 1 - h, lane] + PARTIAL_O
        records = batch.view(
            other.tensor((320 * count,), DataType.UINT8),
            address=other,
            child=child,
            core=rows[panel][10 * (t % 2) + 5 * (1 - h) + lane],
        )
        # The partial-output interval is already a runtime write, including this earlier receive phase.
        directory = field(extra, (PAIR_BYTES,))
        initialized.append(directory)
        prepare_sram_peers(
            batch,
            name=f"attention.pair[{t},{h},{lane}]",
            sources=(plan["source"], records),
            targets=(directory,),
        )
    return PagedFields(rows, frames, cleanup, workspaces, plans, roles, main["pool"]["home_tensors"])
