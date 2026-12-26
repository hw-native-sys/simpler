# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind projection records, ordered Scan shards and their terminal storage."""

from __future__ import annotations

import struct
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import collective_reqs as reqs
from .....common import fixed_global_regions as storage
from .....common import host_binding
from .....common.candidate_pool import require_candidates
from .....common.deployment import CORES, LI_GROUPS, FrameInputs, allocate_frames, pack_core_list, require_die
from .....common.index_scan_inputs import (
    CAND_POOL,
    SELECTION,
    bind_id_rows,
    bind_scan_query,
    scan_context,
    scan_page_slice,
)
from .....common.index_traffic import track_transfers
from .....common.peer_binding import prepare_sram_peers
from .....common.tensor_transfer import Endpoint
from .....common.topology import CORES_PER_DEVICE, scope_placement
from . import layout as L
from .cache import PoolUpload, bind_cache, cache_operand, plan_cache

DEVICE_IDS = (0, 1, 2, 3)


class RetrievalMode(Enum):
    C1 = "c1"
    C2 = "c2"


@dataclass
class Deployment:
    batch: object
    cleanup: ExitStack
    terminals: ExitStack
    task_args: tuple
    outputs: dict
    output_addresses: dict
    traffic_ranges: dict
    device_ids: tuple
    next_global_offset: int
    frames: dict
    arenas: dict
    selection: dict
    cache_sources: dict
    pool_upload: PoolUpload | None
    candidate_publication: object
    fixed_regions: tuple
    fixed_writes: tuple
    candidate_inputs: object
    images: tuple
    candidate_cache: object = None
    signature: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.batch,
            self.batch.worker,
            self.device_ids,
            self.fixed_regions,
            self.fixed_writes,
            self.images,
            self.candidate_publication,
            id(self.candidate_cache),
            tuple(self.outputs.get("selection_fa", {}).items()),
            tuple(self.outputs.get("cand_pool", {}).items()),
            tuple(self.output_addresses["candidate_blocks"].items()),
            tuple(storage.arguments(args) for args in self.task_args),
        )

    def __post_init__(self):
        self.signature = self._signature()

    def validate(self, *, permit=None):
        if self.pool_upload is not None:
            raise ValueError("the persistent main pool is not initialized")
        for image, revision in self.images:
            image.require(self.batch.worker, revision)
        if self.candidate_publication is not None:
            if (
                require_candidates(self.batch.worker, self.device_ids, self.candidate_inputs)
                is not self.candidate_publication
            ):
                raise ValueError("Scan candidate source changed before submission")
        if self.signature != self._signature():
            raise ValueError("Scan changed its physical task operands")
        storage.preflight(self.batch.worker, self.fixed_writes, permit=permit)
        if permit is not None:
            permit.expect(self.fixed_writes)


@dataclass(frozen=True)
class Projection:
    """Post operands consumed in the same native graph as their writers."""

    batch: object
    layout: object
    operands: dict

    def validate(self, worker, inputs):
        if self.batch.worker is not worker or inputs.get("query_rows") != 1:
            raise ValueError("in-graph Scan requires its actual projection batch and one local row")
        required = {(t, s) for t, rows in enumerate(self.layout.rows) for s, n in enumerate(rows) if n}
        for name, shape, dtype in (
            ("scan_q", (1, 2176), DataType.UINT8),
            ("scan_weights", (1, 32), DataType.BFLOAT16),
        ):
            if set(inputs[name]) != required or set(self.operands[name]) != required:
                raise ValueError(f"{name}: in-graph Scan requires exactly its active stripes")
            for key, view in self.operands[name].items():
                ep = inputs[name][key]
                if (
                    not isinstance(ep, Endpoint)
                    or (view.child, view.core, view.device) != (ep.child, ep.core, ep.device_id)
                    or view.nbytes != ep.nbytes
                    or view.tensor != ep.tensor(shapes=shape, dtype=dtype)
                    or not view.contiguous
                    or view.address is None
                ):
                    raise ValueError(f"{name}: in-graph Scan lost the exact producer view at {key}")
                self.batch.indirect_input(view)


@dataclass
class ScanPlan:
    worker: object
    inputs: dict
    device_ids: tuple
    memories: tuple
    workspace_offset: int
    c1: bool
    rescan: bool
    live: list
    initializers: list
    selection_fa: dict
    candidates: dict
    pool: dict
    split_table: np.ndarray
    sources: dict
    headers: dict
    context: dict | None
    slots: dict
    projection: Projection | None = None

    def fixed_outputs(self):
        """Yield each complete fixed endpoint and its runtime prefix in publication order."""
        start, ratio = self.inputs["start"], self.inputs["ratio"]
        for (token, _, _), ep in self.selection_fa.items():
            yield "selection_fa", ep, L.header_bytes((start + token + 1) // ratio)
        candidates = self.pool or self.candidates
        for token, group in enumerate(LI_GROUPS):
            size = L.header_bytes((start + token + 1) // ratio, blocks=True)
            for owner in group:
                if owner in candidates:
                    yield "cand_pool" if self.pool else "candidate_blocks", candidates[owner], size

    @property
    def outputs(self):
        return [(name, ep) for name, ep, _ in self.fixed_outputs()]

    @property
    def writes(self):
        return [*self.initializers, *self.outputs]

    def preflight(self, global_offset, *, replacing=False):
        ranges = [storage.region(name, e.address, e.nbytes) for name, e in self.writes]
        if self.initializers and not self.rescan:
            offset = self.inputs.get("pool_offset", global_offset)
            n = np.asarray(self.inputs["read_only_cache"]["pool"]).nbytes
            ranges.append(storage.global_region("main pool", self.memories, self.device_ids, offset, n))
        storage.preflight(self.worker, ranges, disjoint=True, replacing=replacing)


def _scan_blocks(start, ratio):
    if ratio not in (1, 2) or type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("LI expects a valid eight-token decode batch in the 128K context")
    return ((start + 8) // ratio + 7) // 8


def _scan_placement(inputs, physical):
    """Preserve the projected logical order within each Device-local token group."""
    placement = {}
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            if "scan_q" in inputs:
                query = inputs["scan_q"][token, stripe]
                if not isinstance(query, Endpoint):
                    raise ValueError("scan Q requires an actual projected Endpoint")
                placement[token, stripe] = query.child, query.core
            else:
                placement[token, stripe] = divmod(physical[owner], CORES_PER_DEVICE)
        if len({placement[token, stripe][0] for stripe in range(15)}) != 1:
            raise ValueError("the fifteen stripes of each scan token must share one Device")
    if set(placement.values()) != {(child, core) for child in range(4) for core in range(30)}:
        raise ValueError("projected Q must cover all 120 scan Cores exactly once")
    return placement


def _candidate_headers(cand_pool, start, ratio):
    if cand_pool is None:
        return {}
    if isinstance(cand_pool, dict):
        if set(cand_pool) != set(range(CORES)):
            raise ValueError("cand_pool requires a local header on each scan Core")
        return {}
    rows = tuple(np.asarray(row) for row in cand_pool)
    if any(row.size and (row.dtype.kind not in "iu" or np.any(row < 0) or np.any(row > 0x7FFFFFFF)) for row in rows):
        raise ValueError("invalid candidate block IDs")
    headers = bind_id_rows("cand_pool", CAND_POOL, rows, 3)
    for token, group in enumerate(LI_GROUPS):
        row = headers[group[0]][0]
        if np.any(row[1 : 1 + row[0]] >= ((start + token + 1) // ratio + 7) // 8):
            raise ValueError("candidate block exceeds visible history")
    return headers


def _projected_placement(worker, inputs, physical, projection, c1):
    if projection is None:
        return _scan_placement(inputs, physical)
    if (
        inputs["ratio"] != (1 if c1 else 2)
        or inputs["start"] != projection.layout.start
        or "index_cache" not in inputs
        and not (c1 and inputs.get("cand_pool") is not None)
    ):
        raise ValueError("in-graph Scan requires the planned batch and cache")
    projection.validate(worker, inputs)
    placement = {(t, s): x for t, row in enumerate(projection.layout.sites) for s, x in enumerate(row)}
    if (
        set(placement) != {(t, s) for t in range(8) for s in range(L.STRIPES)}
        or set(placement.values()) != {divmod(i, CORES_PER_DEVICE) for i in range(CORES)}
        or any(x[0] != t // 2 for (t, _), x in placement.items())
    ):
        raise ValueError("in-graph Scan does not cover all physical Cores")
    if c1 and any(
        tuple(projection.layout.sites[t]) != tuple(projection.layout.slots[t])
        or projection.layout.merges[t] != projection.layout.slots[t][0]
        for t in range(8)
    ):
        raise ValueError("C1 projection must retain the ordered selection and candidate sites")
    return placement


def _destinations(worker, memories, devices, workspace_offset, placement, pool_offset, full, cleanup):
    def destination(site, offset, size):
        child, core = site
        memory = memories[child]
        if cleanup is None:
            address = memory.get_base_addr(coreid=core) + offset
        else:
            addresses = memory.alloc_local((core,), shape=(size,), dtype=DataType.UINT8)
            cleanup.callback(memory.free_local, addresses)
            storage.allocated(worker, addresses)
            address = addresses[0]
        return Endpoint(address, size, child, core, devices[child])

    selection_fa, candidates, pool = {}, {}, {}
    for t, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            site = placement[t, stripe]
            if stripe < 10:
                selection_fa[t, stripe // 5, stripe % 5] = destination(site, workspace_offset + L.HEADER, 4 * SELECTION)
            if pool_offset is not None or (cleanup is not None and full):
                pool[owner] = destination(site, pool_offset, 4 * CAND_POOL)
            if full and stripe == 0:
                candidates[owner] = pool[owner] if pool else destination(site, workspace_offset + 2304, 4 * CAND_POOL)
    return selection_fa, candidates, pool


def _candidates(worker, devices, inputs, projection):
    previous = inputs.get("candidate_scan")
    if "candidate_scan" not in inputs:
        return require_candidates(worker, devices, inputs)
    if (
        projection is None
        or not isinstance(previous, Deployment)
        or previous.batch is not projection.batch
        or previous.batch.worker is not worker
        or previous.device_ids != devices
        or "cand_pool" not in previous.outputs
        or previous.outputs["cand_pool"] is not inputs.get("cand_pool")
        or previous.candidate_cache is None
        or previous.candidate_cache is not inputs.get("index_cache")
        or previous.signature != previous._signature()
    ):
        raise ValueError("pending candidates must be the full Scan outputs of this batch")
    if any(previous.frames[t, 0].visible != inputs["start"] + t + 1 for t in range(8)):
        raise ValueError("C1 rescan history must match the candidate producer")
    return None


def plan_scan(
    worker,
    inputs,
    *,
    mode: RetrievalMode,
    device_ids=DEVICE_IDS,
    workspace_offset=0,
    projection=None,
    destination_cleanup=None,
):
    if not isinstance(mode, RetrievalMode):
        raise ValueError("retrieval requires an explicit C1 or C2 mode")
    if type(workspace_offset) is not int or workspace_offset < 0 or workspace_offset % 4:
        raise ValueError("Scan page and header words need a nonnegative aligned base")
    devices = tuple(device_ids)
    memories = tuple(require_die(worker, devices))
    physical = scope_placement(inputs.get("scope_owners"))
    ratio, start = inputs["ratio"], inputs["start"]
    blocks = _scan_blocks(start, ratio)
    cand_pool = inputs.get("cand_pool")
    rescan = cand_pool is not None
    c1 = mode is RetrievalMode.C1
    if rescan and not c1:
        raise ValueError("only C1 supports candidate rescoring")
    _candidates(worker, devices, inputs, projection)
    headers = _candidate_headers(cand_pool, start, ratio)
    placement = _projected_placement(worker, inputs, physical, projection, c1)
    pool_offset = inputs.get("candidate_offset")
    if pool_offset is not None and (
        not c1 or ratio != 1 or rescan or type(pool_offset) is not int or pool_offset < 0 or pool_offset % 4
    ):
        raise ValueError("candidate_offset requires a full C1 scan and an aligned SRAM destination")
    sites = tuple(divmod(owner, CORES_PER_DEVICE) for owner in physical[:8])
    if "index_cache" not in inputs and "scan_q" not in inputs and inputs.get("scope_owners") is None:
        sites = L.host_cache_sites(inputs, placement, headers=headers)
    sp, sources, live, cache_writes = plan_cache(
        worker,
        inputs,
        memories,
        devices,
        sites,
        workspace_offset,
        blocks,
        batch=None if projection is None else projection.batch,
    )
    context = None if "scan_q" in inputs else scan_context(inputs)
    rows = inputs.get("query_rows", 1)
    slots = {}
    selection_fa, candidates, pool = {}, {}, {}
    for t, group in enumerate(LI_GROUPS):
        slots[t] = (
            projection.layout.slots[t] if projection is not None else tuple(placement[t, s] for s in range(L.STRIPES))
        )
        for s, owner in enumerate(group):
            child, core = placement[t, s]
            if context is None and (projection is None or projection.layout.rows[t][s]):
                for name, minimum in (("scan_q", rows * 2176), ("scan_weights", 64)):
                    source = inputs[name][t, s]
                    if (
                        not isinstance(source, Endpoint)
                        or (source.child, source.core, source.device_id) != (child, core, devices[child])
                        or source.nbytes < minimum
                    ):
                        raise ValueError("scan query/weight differs from its projected Core")
                    if name == "scan_q":
                        bind_scan_query(source, rows)
                    live.append((f"{name}[{owner}]", source))
            if isinstance(cand_pool, dict):
                src = cand_pool[owner]
                if (
                    not isinstance(src, Endpoint)
                    or src.nbytes != CAND_POOL * 4
                    or (src.child, src.core) != (child, core)
                ):
                    raise ValueError("each scan requires a complete cand_pool header on its own Core")
                live.append((f"cand_pool[{owner}]", src))
    if c1:
        selection_fa, candidates, pool = _destinations(
            worker,
            memories,
            devices,
            workspace_offset,
            placement,
            pool_offset,
            ratio == 1 and not rescan,
            destination_cleanup,
        )
    plan = ScanPlan(
        worker,
        inputs,
        devices,
        memories,
        workspace_offset,
        c1,
        rescan,
        live,
        cache_writes,
        selection_fa,
        candidates,
        pool,
        sp,
        sources,
        headers,
        context,
        slots,
        projection,
    )
    host_binding.validate(memories, devices, live=cache_writes, writes=plan.outputs)
    host_binding.validate(memories, devices, live=live, writes=plan.writes)
    return plan


def _panel(frame, table):
    f = frame.fragment
    # The public score view observes the whole last physical block and its padded matrix.
    rows = L.align(f.rows, 8) if frame.flags & L.OBSERVE else f.rows
    staged = []
    for offset in range(0, rows, 128):
        start = 8 * f.first + offset
        if (
            frame.flags & L.LOCAL_CACHE
            and not frame.flags & L.RESCAN
            and offset + 128 <= rows
            and int(table[start // 128]) + int(start % 128 != 0) == int(table[(start + 127) // 128])
        ):
            continue
        staged.append(offset)
    if staged:
        frame.reserve("codes", 8192, 64)
        frame.reserve("scales", 512)
        if len(staged) == 1 and rows % 128 and not frame.flags & L.RESCAN:
            frame.flags |= L.PREPADDED
            frame.tail = rows % 128


def _token_sites(plan, t, fragments, cache_sites, receivers, fixed_receivers):
    slots = plan.slots[t]
    if plan.projection is not None:
        layout = plan.projection.layout
        sites, merge = layout.sites[t], layout.merges[t]
        if (
            tuple(f.rows for f in fragments) != layout.rows[t]
            or set(sites) != set(slots)
            or merge not in sites
            or cache_sites != layout.cache_sites
        ):
            raise ValueError("Scan and its in-graph producers disagree on the physical stripe plan")
    elif plan.c1 or plan.inputs["ratio"] == 1:
        sites, merge = slots, slots[0]
        if (
            not plan.rescan
            and plan.inputs["ratio"] == 1
            and plan.inputs.get("scope_owners") is None
            and not plan.inputs.get("observe_scores")
            and plan.context is not None
        ):
            sites = L.full_sites(slots, fragments, cache_sites)
    else:
        sites, merge = L.choose_sites(
            slots,
            fragments,
            cache_sites,
            pinned=plan.inputs.get("observe_scores")
            or plan.inputs.get("scope_owners") is not None
            or (plan.context is None and receivers is None),
            receivers=receivers,
            fixed_receivers=fixed_receivers,
        )
    return sites, merge


def _plan_headers(plan, frame, receiver):
    blocks = frame.flags & L.CANDIDATES
    if plan.c1:
        # At base zero the existing control record precedes the two fixed public outputs.
        if plan.projection is None and not plan.workspace_offset and receiver < 10:
            frame.reserve("selection_out", 4 * SELECTION)
            if not receiver and blocks and not plan.pool:
                frame.reserve("candidate_out", 4 * CAND_POOL, 128)
        if receiver < 10:
            frame.reserve("header", 40 if receiver == 0 else 80, 8)
        if frame.flags & L.POOL_REPLICA:
            frame.reserve("block", 80, 8)
        elif receiver == 0 and blocks:
            frame.reserve("block", 40, 8)
    elif frame.site == frame.root:
        frame.reserve("header", 4 * SELECTION, 4)
        if blocks:
            frame.reserve("block", 4 * CAND_POOL, 4)
    elif frame.site == frame.merge:
        frame.reserve("header", 4 * (1 + frame.count), 4)


def _plan_token(plan, t, cache_sites, *, receivers, fixed_receivers):
    inputs = plan.inputs
    v = (inputs["start"] + t + 1) // inputs["ratio"]
    slots = plan.slots[t]
    fragments = L.partition(v, rescan=plan.rescan)
    observe = bool(inputs.get("observe_scores"))
    blocks = inputs["ratio"] == 1 and not plan.rescan
    sites, merge = _token_sites(plan, t, fragments, cache_sites, receivers, fixed_receivers)
    root = slots[0]
    total = min(v, L.STRIPES * (SELECTION - 1)) if plan.rescan else sum(f.take for f in fragments)
    block_total = (v + 7) // 8 if blocks else 0
    summaries = sum(f.take > 0 and x != merge for f, x in zip(fragments, sites, strict=True))
    if plan.rescan and v:
        summaries = L.STRIPES - 1
    rows = plan.sources["split_k"][0].nbytes // 64
    limit = _scan_blocks(inputs["start"], inputs["ratio"])
    if plan.rescan:
        limit = min(limit, CAND_POOL - 1)
    score_count = max(16, 1 << (max(1, (limit + 14) // 15) - 1).bit_length()) * 8
    for s, (f, x) in enumerate(zip(fragments, sites, strict=True)):
        receiver = slots.index(x)
        flags = (
            L.ACTIVE * bool(f.rows)
            | L.MERGE * (x == merge)
            | L.ROOT * (x == root)
            | L.C1 * plan.c1
            | L.RESCAN * plan.rescan
            | L.GATHER * bool(summaries)
            | L.RETURN * (root != merge)
            | L.LOCAL_CACHE * (x in cache_sites)
            | L.OBSERVE * observe
            | L.CANDIDATES * blocks
            | L.FA_REPLICA * (plan.c1 and 0 < receiver < 10)
            | L.POOL_REPLICA * (bool(plan.pool) and receiver != 0)
        )
        pages = (
            slice(0, len(plan.split_table)) if plan.rescan else scan_page_slice(inputs["start"], inputs["ratio"], t, s)
        )
        frame = L.Frame(
            t,
            s,
            flags,
            v,
            f,
            sites,
            merge,
            root,
            total,
            pages.start,
            pages.stop - pages.start if f.rows else 0,
            rows,
            f.end - f.first if blocks else 0,
        )
        full = flags & (L.ACTIVE | L.MERGE | L.ROOT | L.C1 | L.OBSERVE)
        frame.reserve("meta", 128 if full else 16, 8)
        _plan_headers(plan, frame, receiver)
        if f.rows:
            frame.reserve("cache", 80, 8)
            if not (flags & L.LOCAL_CACHE):
                raw_pages = plan.split_table if plan.rescan else plan.split_table[pages]
                unique_pages = tuple(sorted({int(p) for p in raw_pages}))
                frame.unique_pages = unique_pages
                frame.cache_rows = len(unique_pages) * 128
                frame.reserve("local_k", len(unique_pages) * 8192, 64)
                frame.reserve("local_s", len(unique_pages) * 512, 64)
        score_rows = score_count if observe else f.rows
        frame.reserve("maxima", 2 * frame.block_capacity, 2)
        frame.reserve("indices", 4 * f.rows * plan.rescan, 4)
        frame.reserve("scores", 2 * score_rows, 4 if plan.rescan else 2)
        if f.rows:
            if x != merge:
                frame.reserve("ids", 4 * f.take, 4)
                frame.reserve("values", 2 * f.take, 2)
                frame.reserve("block_pairs", 6 * frame.block_capacity, 4)
            _panel(frame, plan.split_table)
        if x == merge:
            frame.reserve("summaries", 40 * summaries, 8)
            frame.reserve("return", 40 * (root != merge), 8)
            frame.reserve("compact_ids", 4 * (total + block_total), 4)
            frame.reserve("compact_scores", 2 * (total + block_total), 2)
            if f.rows:
                prefix = sum(part.take for part in fragments[:s])
                frame.slots["ids"] = frame.offset("compact_ids") + 4 * prefix, 4 * f.take
                frame.slots["values"] = frame.offset("compact_scores") + 2 * prefix, 2 * f.take
        bound = max(f.rows, total if x == merge else 0, block_total if x == merge else 0)
        frame.finish(bound)
        yield frame


def _operand(batch, e, *, write=False, shape=None, dtype=DataType.UINT8):
    value = e.tensor(shapes=shape, dtype=dtype)
    if write:
        return batch.view(value, child=e.child, core=e.core, address=e.address)
    return batch.input(value, child=e.child, core=e.core)


def _frame_outputs(plan, frame, arena):
    """Use the original allocation identity for the fixed outputs inside a zero-base frame."""
    token = frame.token
    receiver = plan.slots[token].index(frame.site)

    def locate(targets, key, name):
        ep = arena.slice(*frame.slots[name])
        if not host_binding.same_span(ep, targets[key]):
            raise ValueError("Scan fixed header overlaps an existing low SRAM allocation")
        targets[key] = ep

    locate(plan.selection_fa, (token, receiver // 5, receiver % 5), "selection_out")
    if "candidate_out" in frame.slots:
        locate(plan.candidates, LI_GROUPS[token][0], "candidate_out")


def _reserve_outputs(batch, plan):
    regions, writes = [], []
    for name, e, live in plan.fixed_outputs():
        regions.append(storage.region(name, e.address, e.nbytes))
        writes.append(storage.region(name, e.address, live))
        batch.indirect_input(_operand(batch, e, write=True))
        batch.output(_operand(batch, e.slice(0, live), write=True))
        if live < e.nbytes:
            tail = _operand(batch, e.slice(live, e.nbytes - live), write=True)
            batch.input(tail, data=b"\xff" * tail.nbytes)
    return tuple(regions), tuple(writes)


def _allocate(plan, cleanup, site, n):
    child, core = site
    memory = plan.memories[child]
    alloc = memory.alloc_local((core,), shape=(n,), dtype=DataType.UINT8)
    cleanup.callback(memory.free_local, alloc)
    storage.allocated(plan.worker, alloc)
    return Endpoint(alloc[0], n, child, core, plan.device_ids[child])


def _candidate(batch, plan, cleanup, frame, immutable):
    owner = LI_GROUPS[frame.token][frame.stripe]
    if plan.headers:
        data = plan.headers[owner].tobytes()
        ep = _allocate(plan, cleanup, frame.site, len(data))
        view = _operand(batch, ep, write=True, dtype=DataType.INT32, shape=(1, CAND_POOL))
        batch.input(view, data=data)
        immutable.append(view)
        return view.tensor
    ep = plan.inputs["cand_pool"][owner]
    if "candidate_scan" in plan.inputs:
        return _operand(batch, ep, write=True, dtype=DataType.INT32, shape=(1, CAND_POOL)).tensor
    return ep.protected_input(batch, shapes=(1, CAND_POOL), dtype=DataType.INT32).tensor


def _inputs(batch, plan, cleanup, frame, local_pages, addresses, immutable):
    t, s = frame.token, frame.stripe
    origin = plan.slots[t].index(frame.site)

    def store(payload, dtype, shape):
        ep = _allocate(plan, cleanup, frame.site, len(payload))
        view = _operand(batch, ep, write=True, dtype=dtype, shape=shape)
        batch.input(view, data=payload)
        immutable.append(view)
        return ep, view.tensor

    stride = 0
    if plan.projection is not None:
        operands = plan.projection.operands
        weight = plan.inputs["scan_weights"][t, s]
        q = operands["scan_q"][t, s].tensor
        w = operands["scan_weights"][t, s].tensor
    elif plan.context is None:
        rows = plan.inputs.get("query_rows", 1)
        query = plan.inputs["scan_q"][t, origin]
        weight = plan.inputs["scan_weights"][t, origin]
        stride = bind_scan_query(query, rows)
        q = _operand(batch, query, shape=(rows, 2176)).tensor
        w = _operand(batch, weight, shape=(1, 32), dtype=DataType.BFLOAT16).tensor
    else:
        weight, w = store(host_binding.encode_bf16(plan.context["weight"][t]), DataType.BFLOAT16, (1, 32))
        addresses["scan_weights"][LI_GROUPS[t][origin]] = weight
        q = (
            store(plan.context["query"][t].tobytes(), DataType.UINT8, (1, 2176))[1]
            if frame.fragment.rows
            else weight.tensor()
        )
    if frame.page_count:
        start, n = (0, len(plan.split_table)) if plan.rescan else (frame.page_start, frame.page_count)
        if frame.unique_pages:
            remapped = np.asarray(
                [frame.unique_pages.index(int(p)) for p in plan.split_table[start : start + n]], dtype="<u4"
            )
            pages = store(remapped.tobytes(), DataType.UINT32, (n,))[1]
        elif frame.site in local_pages:
            binding, rank = local_pages[frame.site]
            pages = cache_operand(batch, binding, rank, first=start, words=n).tensor
        else:
            pages = store(plan.split_table[start : start + n].tobytes(), DataType.UINT32, (n,))[1]
    else:
        pages = weight.tensor(shapes=(1,), dtype=DataType.UINT32)
    candidates = (
        _candidate(batch, plan, cleanup, frame, immutable)
        if plan.rescan
        else weight.tensor(shapes=(1,), dtype=DataType.INT32)
    )
    return (q, w, pages, candidates), stride


def _initialize(batch, frame, arena, stride, immutable):
    def view(offset, n):
        return _operand(batch, arena.slice(offset, n), write=True)

    def runtime(start, n, *, output=False):
        if n:
            register = batch.output if output else batch.workspace
            register(view(start, n))

    def stable(start, n):
        operand = view(start, n)
        immutable.append(operand)
        return operand

    meta = np.asarray(frame.words(stride), "<u4")
    batch.input(stable(0, meta.nbytes), data=meta.tobytes())
    for name, (start, n) in frame.slots.items():
        if name in ("meta", "cache", "summaries", "return", "selection_out", "candidate_out"):
            continue
        if name in ("ids", "values") and frame.flags & L.MERGE:
            continue
        if frame.flags & L.C1 and name in ("header", "block"):
            continue
        if name in ("header", "block"):
            live = L.header_bytes(frame.visible, blocks=name == "block")
            runtime(start, live, output=True)
            if live < n:
                batch.input(stable(start + live, n - live), data=b"\xff" * (n - live))
        elif name in ("codes", "scales") and frame.tail:
            live = frame.tail * (64 if name == "codes" else 4)
            runtime(start, live)
            tail = stable(start + live, n - live)
            if name == "codes":
                batch.input(tail, data=0)
            else:
                batch.input(tail, data=b"\x7f" * tail.nbytes)
        elif name == "scratch":
            for offset, size in L.scratch_writes(frame):
                runtime(start + offset, size)
            if frame.flags & L.MERGE and not frame.flags & (L.C1 | L.CANDIDATES) and frame.count % 32:
                first = L.sentinel_offset(frame.capacity) + 4 * frame.count
                count = 32 - frame.count % 32
                batch.input(stable(start + first, 4 * count), data=np.full(count, 0x7FFFFFFF, "<i4").tobytes())
        elif name == "scores" and frame.flags & L.OBSERVE:
            live = 2 * L.align(frame.fragment.rows, 128)
            runtime(start, live, output=True)
            if live < n:
                batch.input(stable(start + live, n - live), data=0)
        else:
            runtime(start, n)


def _remote_packets(batch, t, token, merger, arenas):
    packets = []
    for other in token:
        if other.stripe == merger:
            continue
        if not other.fragment.rows:
            # The rescan directory is indexed by stripe. Empty entries retain their real control prefix.
            if other.flags & L.RESCAN:
                packets.append(_operand(batch, arenas[t, other.stripe].slice(0, 16), write=True))
            continue
        end = other.offset("values") + 2 * other.fragment.take
        if other.block_capacity:
            end = other.offset("block_pairs") + 6 * other.block_capacity
        packet = arenas[t, other.stripe].slice(other.offset("ids"), end - other.offset("ids"))
        packets.append(_operand(batch, packet, write=True))
    return packets


def _append_cache_runs(ks, a, local_k, local_s, unique_pages, cache_transfers):
    run_idx = 0
    while run_idx < len(unique_pages):
        p_start = unique_pages[run_idx]
        run_len = 1
        while run_idx + run_len < len(unique_pages) and unique_pages[run_idx + run_len] == p_start + run_len:
            run_len += 1
        cache_transfers.append(
            (
                ks[0].child,
                ks[0].core,
                ks[0].address,
                p_start * 8192,
                a.child,
                a.core,
                local_k.address,
                run_idx * 8192,
                run_len * 8192,
            )
        )
        cache_transfers.append(
            (
                ks[1].child,
                ks[1].core,
                ks[1].address,
                p_start * 512,
                a.child,
                a.core,
                local_s.address,
                run_idx * 512,
                run_len * 512,
            )
        )
        run_idx += run_len


def _bind_c1_tables(batch, table, plan, t, group, x, live, selection):
    receiver = plan.slots[t].index(x.site)
    if receiver < 10:
        local = plan.selection_fa[t, receiver // 5, receiver % 5]
        out = [_operand(batch, local.slice(0, live), write=True)]
        if receiver:
            out.append(selection[t][x.root])
        table("header", out)
    if "block" in x.slots:
        size = L.header_bytes(x.visible, blocks=True)
        out = [_operand(batch, plan.candidates[group[0]].slice(0, size), write=True)]
        if receiver:
            out.insert(0, _operand(batch, plan.pool[group[receiver]].slice(0, size), write=True))
        table("block", out)


def _directories(batch, plan, frames, arenas, views, addresses, immutable):
    selection = {}
    actual = {}
    cache_transfers = []
    replicas = {(v.child, v.core): rank for rank, v in views["split_k"].items()}
    local = {x.site for x in frames.values() if x.fragment.rows}
    # Share nonlocal reads across the replicas which have no scoring reader at their own site.
    remote = iter(sorted(rank for site, rank in replicas.items() if site not in local)) if plan.rescan else iter(())
    for t, group in enumerate(LI_GROUPS):
        token = [frames[t, s] for s in range(L.STRIPES)]
        root = token[0].sites.index(token[0].root)
        merger = token[0].sites.index(token[0].merge)
        if plan.c1:
            header = plan.selection_fa[t, 0, 0]
            if group[0] in plan.candidates:
                addresses["candidate_blocks"][group[0]] = plan.candidates[group[0]]
        else:
            header = arenas[t, root].slice(token[root].offset("header"), 4 * SELECTION)
            if token[root].flags & L.CANDIDATES:
                addresses["candidate_blocks"][group[0]] = arenas[t, root].slice(
                    token[root].offset("block"), 4 * CAND_POOL
                )
        addresses["selected_positions"][group[0]] = header
        live = 4 * (token[0].count + 1)
        selection[t] = {token[0].root: _operand(batch, header.slice(0, live), write=True)}
        if root != merger:
            src = arenas[t, merger].slice(token[merger].offset("header"), live)
            selection[t][token[0].merge] = _operand(batch, src, write=True)
        for x in token:
            s = x.stripe
            a = arenas[t, s]

            def table(name, sources):
                start, size = x.slots[name]
                target = _operand(batch, a.slice(start, size), write=True)
                immutable.append(target)
                prepare_sram_peers(batch, name=f"Scan.{name}[{t},{s}]", sources=sources, targets=(target,))

            if x.fragment.rows:
                rank = replicas.get(x.site)
                if rank is not None:
                    ks = tuple(views[name][rank] for name in ("split_k", "split_s"))
                    table("cache", ks)
                    actual[t, s] = ks
                else:
                    rank = next(remote, (30 * x.site[0] + x.site[1]) % 8)
                    ks = tuple(views[name][rank] for name in ("split_k", "split_s"))
                    actual[t, s] = ks
                    local_k = a.slice(*x.slots["local_k"])
                    local_s = a.slice(*x.slots["local_s"])
                    table("cache", (_operand(batch, local_k, write=True), _operand(batch, local_s, write=True)))
                    _append_cache_runs(ks, a, local_k, local_s, x.unique_pages, cache_transfers)
            if "summaries" in x.slots:
                table("summaries", _remote_packets(batch, t, token, merger, arenas))
            if "return" in x.slots:
                table("return", [selection[t][x.root]])
            if plan.c1:
                _bind_c1_tables(batch, table, plan, t, group, x, live, selection)
    return selection, actual, cache_transfers


def _collect_outputs(plan, outputs, addresses, frames, arenas):
    for name, entries in addresses.items():
        if entries:
            if name in ("selected_positions", "candidate_blocks"):
                outputs[name] = {owner: e.tensor(shapes=(1, e.nbytes)) for owner, e in entries.items()}
            else:
                outputs[name] = {
                    owner: e.tensor(
                        shapes=(1, 32) if name == "scan_weights" else (e.nbytes // 16, 8), dtype=DataType.BFLOAT16
                    )
                    for owner, e in entries.items()
                }
    summaries = []
    counters = []
    for key, frame in frames.items():
        arena = arenas[key]
        if frame.fragment.rows:
            for field in ("ids", "values", "block_pairs"):
                if field in frame.slots:
                    summaries.append(arena.slice(*frame.slots[field]))
        if frame.capacity:
            counters.append(arena.slice(frame.offset("scratch") + L.counter_offset(frame.capacity), 4))
    ranges = track_transfers(
        **{name: tuple(plan.sources[name].values()) for name in ("split_k", "split_s")},
        scan_summary=summaries,
        local_candidates=counters,
        selected_positions=tuple(addresses["selected_positions"].values()),
    )
    if "combined_k" in outputs:
        ranges.update(track_transfers(combined_k=tuple(outputs["combined_k"]["endpoints"].values())))
    return ranges


def _arguments(arenas, fields, cache_plans, device_ids):
    tasks = []
    for child in range(4):
        task = TaskArgs()
        cores = []
        for key, a in arenas.items():
            if child != a.child:
                continue
            cores.append(a.core)
            task.add_tensor(a.tensor(), TensorArgType.INOUT)
            for value in fields[key]:
                task.add_tensor(value, TensorArgType.INPUT)
            task.add_tensor(cache_plans[child][a.core], TensorArgType.INPUT)
        if sorted(cores) != list(range(30)):
            raise ValueError("Scan must cover each physical Core once")
        for word in (*pack_core_list(cores), *device_ids):
            task.add_scalar(word)
        tasks.append(task)
    return tuple(tasks)


def _prepare_frame(batch, plan, frame, owner, cleanup, local_pages, addresses, immutable):
    empty = (plan.projection is not None or plan.rescan) and not frame.fragment.rows
    arena = None
    if "selection_out" in frame.slots:
        arena = _allocate(plan, owner, frame.site, frame.length)
        _frame_outputs(plan, frame, arena)
    if not empty:
        inputs, stride = _inputs(batch, plan, cleanup, frame, local_pages, addresses, immutable)
    if arena is None:
        arena = _allocate(plan, owner, frame.site, frame.length)
    if empty:
        # The merger reads a complete rescan header even when its own score stripe is empty.
        inputs = (
            arena.tensor(shapes=(1,), dtype=DataType.UINT8),
            arena.tensor(shapes=(1,), dtype=DataType.BFLOAT16),
            arena.tensor(shapes=(1,), dtype=DataType.UINT32),
            _candidate(batch, plan, cleanup, frame, immutable)
            if plan.rescan
            else arena.tensor(shapes=(1,), dtype=DataType.INT32),
        )
        stride = 0
    frame.locate_scratch(arena.address.base)
    _initialize(batch, frame, arena, stride, immutable)
    return arena, inputs


def prepare(batch, plan: ScanPlan, *, global_offset=0, receivers=None, fixed_receivers=False):  # noqa: PLR0912, PLR0915
    """Bind every argument and future output in the caller's initialization transaction."""
    if batch.worker is not plan.worker:
        raise ValueError("Scan plan belongs to another Worker")
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("scan GM offset must be a nonnegative aligned byte offset")
    cleanup = ExitStack()
    terminals = ExitStack()
    cleanup.callback(terminals.close)
    batch.callback(cleanup.close)
    publication = _candidates(batch.worker, plan.device_ids, plan.inputs, plan.projection)
    plan.preflight(global_offset)
    if plan.projection is None:
        for name, e in plan.live:
            if publication is not None and name.startswith(("cand_pool[", "index_cache.")):
                e.protected_input(batch)
            else:
                _operand(batch, e)
    elif plan.projection.batch is not batch:
        raise ValueError("Scan cannot take an in-graph projection from a different batch")
    outputs, views, local_pages, global_offset, upload, images = bind_cache(batch, plan, global_offset)
    if plan.projection is not None and (not plan.rescan or "candidate_scan" in plan.inputs):
        if (
            len(images) != (1 if plan.rescan else 2)
            or any(image.staged is not batch for image in images)
            or upload is not None
        ):
            raise ValueError("Scan needs the matching in-graph caches from the current batch")
        # The cache writer publishes the images after successful initialization
        # and owns them through the terminal wait, including any replay.
        images = ()
    if plan.c1:
        outputs["selection_fa"] = plan.selection_fa
        if plan.pool:
            outputs["cand_pool"] = plan.pool
    addresses = {key: {} for key in ("selected_positions", "candidate_blocks", "scan_weights", "scan_scores")}
    frames, arenas, fields = {}, {}, {}
    immutable = []
    cache_sites = {(v.child, v.core) for v in views["split_k"].values()}
    for t in range(8):
        receiver = None if receivers is None else receivers[t]
        for x in _plan_token(plan, t, cache_sites, receivers=receiver, fixed_receivers=fixed_receivers):
            key = t, x.stripe
            owner = terminals if x.flags & L.ROOT and not plan.c1 else cleanup
            a, fields[key] = _prepare_frame(batch, plan, x, owner, cleanup, local_pages, addresses, immutable)
            frames[key], arenas[key] = x, a
            if x.flags & L.OBSERVE:
                start, n = x.slots["scores"]
                addresses["scan_scores"][LI_GROUPS[t][x.stripe]] = a.slice(start, n)
    fixed_regions, fixed_writes = _reserve_outputs(batch, plan)
    tails = storage.stable_parts(fixed_regions, fixed_writes)
    selection, actual, cache_transfers = _directories(batch, plan, frames, arenas, views, addresses, immutable)
    slots = tuple((c, k) for c in range(4) for k in range(30))
    ordered = sorted(slots, key=lambda s: (plan.device_ids[s[0]], s[1]))
    ranks = {s: i for i, s in enumerate(ordered)}
    bases = {(c, k): plan.memories[c].get_base_addr(coreid=k).base for c, k in slots}
    outgoing = Counter((t[0], t[1]) for t in cache_transfers if t[-1])
    lengths = {s: (16 + 20 * outgoing[s] + 63) & ~63 for s in slots}
    c1_hdr_len = reqs.align_up(916, 64) if plan.c1 else 0
    c1_site_info = {}
    if plan.c1:
        for t, group in enumerate(LI_GROUPS):
            token_frames = [frames[t, s] for s in range(L.STRIPES)]
            fa_bytes = 4 * (token_frames[0].count + 1)
            has_pool = bool(plan.pool)
            pool_bytes = L.header_bytes(token_frames[0].visible, blocks=True) if has_pool else 0
            by_rec = {plan.slots[t].index(x.site): (x.stripe, x.site) for x in token_frames}
            for rec, (st, site) in by_rec.items():
                ws = (
                    (reqs.align_up(fa_bytes, 64) + (reqs.align_up(pool_bytes, 64) if has_pool else 0))
                    if rec == 0
                    else 0
                )
                c1_site_info[site] = (t, rec, st, fa_bytes, has_pool, pool_bytes, ws, by_rec, group)
    plan_rows = tuple(tuple(range(30)) for _ in range(4))
    plan_sizes = tuple(
        tuple(lengths[c, k] + 64 + (c1_hdr_len + c1_site_info[c, k][6] + 64 if plan.c1 else 0) for k in range(30))
        for c in range(4)
    )
    plan_wins, plan_cleanup = allocate_frames(batch, plan.memories, plan_rows, plan_sizes)
    addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}
    notify = {s: addrs[s] + lengths[s] for s in slots}
    sends = {s: [] for s in slots}
    incoming = dict.fromkeys(slots, 0)
    for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in cache_transfers:
        if not sz:
            continue
        src, dst = (sc, sk), (dc, dk)
        cnt = notify[dst].base - bases[dst] if src != dst else 0
        if src != dst:
            incoming[dst] += sz
        sends[src].append((ranks[dst], src_a.base - bases[src] + delta, dst_a.base - bases[dst] + off, sz, cnt))
    c1_blobs = {}
    if plan.c1:
        for t, group in enumerate(LI_GROUPS):
            token_frames = [frames[t, s] for s in range(L.STRIPES)]
            fa_bytes = 4 * (token_frames[0].count + 1)
            has_pool = bool(plan.pool)
            pool_bytes = L.header_bytes(token_frames[0].visible, blocks=True) if has_pool else 0
            by_rec = {plan.slots[t].index(x.site): (x.stripe, x.site) for x in token_frames}
            fa_idx = struct.pack("<10I", *(4 * by_rec[r][0] for r in range(10)))
            fa_bufs = []
            for r in range(10):
                _, m = by_rec[r]
                wb = bases[m]
                c1_base = addrs[m].base - wb + lengths[m] + 64
                if r == 0:
                    src_off = plan.selection_fa[t, 0, 0].address.base - wb
                    dst_off = c1_base + c1_hdr_len
                    fa_bufs.append(reqs.pack_buffer(src_off, fa_bytes, dst_off, fa_bytes, 0, 0, 0, 0))
                else:
                    dst_off = plan.selection_fa[t, r // 5, r % 5].address.base - wb
                    n_off = c1_base + c1_hdr_len
                    fa_bufs.append(reqs.pack_buffer(0, 0, dst_off, fa_bytes, 0, 0, n_off, 1))
            if has_pool:
                pool_idx = struct.pack("<15I", *(4 * by_rec[r][0] for r in range(15)))
                pool_bufs = []
                for r in range(15):
                    _, m = by_rec[r]
                    wb = bases[m]
                    c1_base = addrs[m].base - wb + lengths[m] + 64
                    if r == 0:
                        src_off = plan.candidates[group[0]].address.base - wb
                        dst_off = c1_base + c1_hdr_len + reqs.align_up(fa_bytes, 64)
                        pool_bufs.append(reqs.pack_buffer(src_off, pool_bytes, dst_off, pool_bytes, 0, 0, 0, 0))
                    else:
                        dst_off = plan.pool[group[r]].address.base - wb
                        n_off = c1_base + c1_hdr_len + 16
                        pool_bufs.append(reqs.pack_buffer(0, 0, dst_off, pool_bytes, 0, 0, n_off, 1))
                pool_blob = pool_idx + b"".join(pool_bufs)
            else:
                pool_blob = bytes(60 + 480)
            c1_blobs[t] = (fa_bytes, has_pool, pool_bytes, fa_idx + b"".join(fa_bufs), pool_blob)

    plan_init = FrameInputs(batch)
    cache_plans = []
    for c in range(4):
        cache_plans.append([])
        for k in range(30):
            s = (c, k)
            n, a, cnt_a = lengths[s], addrs[s], notify[s]
            no = cnt_a.base - bases[s] if incoming[s] else 0
            c1_off = n + 64 if plan.c1 else 0
            payload = struct.pack("<4I", len(sends[s]), no, incoming[s], c1_off) + b"".join(
                struct.pack("<5I", *x) for x in sends[s]
            )
            plan_init.write(
                batch.view(a.tensor((n,), DataType.UINT8), address=a, child=c, core=k), payload.ljust(n, b"\0")
            )
            batch.workspace(batch.view(cnt_a.tensor((64,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
            total_len = n + 64
            if plan.c1:
                t, rec, _, fa_bytes, has_pool, pool_bytes, ws, _, _ = c1_site_info[s]
                _, _, _, fa_blob, pool_blob = c1_blobs[t]
                c1_hdr = (
                    struct.pack(
                        "<4I",
                        1 if rec < 10 else 0,
                        fa_bytes if rec < 10 else 0,
                        1 if has_pool else 0,
                        pool_bytes if has_pool else 0,
                    )
                    + (fa_blob if rec < 10 else bytes(40 + 320))
                    + (pool_blob if has_pool else bytes(60 + 480))
                )
                c1_a = a + c1_off
                plan_init.write(
                    batch.view(c1_a.tensor((c1_hdr_len,), DataType.UINT8), address=c1_a, child=c, core=k),
                    c1_hdr.ljust(c1_hdr_len, b"\0"),
                )
                if ws:
                    ws_a = c1_a + c1_hdr_len
                    batch.workspace(batch.view(ws_a.tensor((ws,), DataType.UINT8), address=ws_a, child=c, core=k))
                c1_na = c1_a + c1_hdr_len + ws
                batch.workspace(batch.view(c1_na.tensor((64,), DataType.UINT8), address=c1_na, child=c, core=k), data=0)
                total_len += c1_hdr_len + ws + 64
            cache_plans[c].append(a.tensor((total_len,), DataType.UINT8))
    plan_init.retain(plan_cleanup)
    cleanup.callback(plan_cleanup.pop_all().close)
    # Keep static fields separate from runtime writes, including on in-graph cache paths.
    static = [storage.region("Scan input", v.address, v.nbytes) for v in immutable]
    images = (*images, storage.Image(batch.worker, (*static, *tails), batch=batch))
    ranges = _collect_outputs(plan, outputs, addresses, frames, arenas)
    bound = Deployment(
        batch,
        cleanup,
        terminals,
        _arguments(arenas, fields, cache_plans, plan.device_ids),
        outputs,
        addresses,
        ranges,
        plan.device_ids,
        global_offset,
        frames,
        arenas,
        selection,
        actual,
        upload,
        publication,
        fixed_regions,
        fixed_writes,
        plan.inputs if publication is not None else None,
        tuple((image, image.revision) for image in images),
        candidate_cache=plan.inputs.get("index_cache") if plan.pool else None,
    )
    storage.activate_batch(batch, images)
    return bound
