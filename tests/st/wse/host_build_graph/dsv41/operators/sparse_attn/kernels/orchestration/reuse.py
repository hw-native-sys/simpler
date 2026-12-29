# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind selected cache rows, page images and their paired attention receivers."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType

from .....common import fixed_global_regions as storage
from .....common import host_binding
from .....common.c1_cache import cache_slots
from .....common.deployment import FA_GROUPS
from .....common.index_scan_inputs import SELECTION, bind_id_rows, query_groups
from .....common.peer_binding import prepare_sram_peers
from .....common.tensor_transfer import Endpoint
from .....common.topology import physical_core_id
from ....retrieval.kernels.orchestration.cache import reserve_pool
from . import paged
from .deploy import compact_rows
from .layout import DYNAMIC_COUNTS, GATHERED_O, MASK_BYTES, PAIR_BYTES, QUERY, REUSE, SINK_BYTES, WORKSPACE_BYTES

HEADER_BYTES = SELECTION * 4
LOCAL_SEGMENT = 0
TOKEN_ROOT = 1
LOCAL_HEADER = 2


def _keys():
    return ((t, h, lane) for t in range(8) for h in range(2) for lane in range(5))


def _headers(ids):
    rows = tuple(np.asarray(row) for row in ids)
    for row in rows:
        if row.size and (row.dtype.kind not in "iu" or np.any(row < 0) or np.any(row > 0x7FFFFFFF)):
            raise ValueError("invalid selection_fa row")
    shards = bind_id_rows("selection_fa", SELECTION, rows, 2)
    return tuple(shards[group[0]] for group in query_groups(2))


def _local_headers(selection):
    """Require independently supplied Host replicas to agree before choosing a source."""
    for receivers in query_groups(2):
        first = np.asarray(selection[receivers[0]])
        if first.shape != (1, SELECTION) or first.dtype != np.dtype("<i4"):
            raise ValueError("selection_fa requires one i32[1,513] header per receiver")
        count = int(first[0, 0])
        if not 0 <= count < SELECTION or np.any(first[0, 1 + count :] != -1):
            raise ValueError("invalid selection_fa count or padding")
        ids = first[0, 1 : 1 + count]
        if np.any(ids < 0) or len(np.unique(ids)) != count:
            raise ValueError("selection_fa requires distinct nonnegative IDs")
        for owner in receivers[1:]:
            row = np.asarray(selection[owner])
            if row.dtype != first.dtype or not np.array_equal(row, first):
                raise ValueError("selection_fa requires consistent rows across receivers")
        yield first


def _local_endpoints(worker, devices, inputs, endpoints, nbytes, label, writes=()):
    if inputs.get("scope_owners") is not None:
        raise ValueError("scope_owners is not supported by single-device Sparse Attention")
    owners = tuple(range(120))
    if set(endpoints) != set(_keys()):
        raise ValueError(f"{label} requires all 80 local receivers")
    live = []
    for key in _keys():
        t, half, lane = key
        site = (0, physical_core_id(owners[FA_GROUPS[2 * t + half][lane]], inputs.get("core_ids")))
        ep = endpoints[key]
        if not isinstance(ep, Endpoint) or (ep.child, ep.core) != site or ep.nbytes != nbytes:
            raise ValueError(f"{label} needs its complete local SRAM binding at {site}")
        live.append((f"{label}{key}", ep))
    host_binding.validate(
        (worker.device_memory(),),
        devices,
        live=live,
        writes=writes,
    )


def check_pages(worker, inputs, devices, *, writes=()):
    pages = inputs.get("page_bindings")
    if pages is None:
        return
    count = inputs["page_count"]
    if type(count) is not int or count <= 0:
        raise ValueError("invalid page table extent")
    if isinstance(inputs.get("pool"), dict):
        # Resident calls keep exactly the prefixes consumed by the L20 reader pairs.
        if not pages or not set(pages) <= set(_keys()):
            raise ValueError("resident pages require valid attention readers")
        live = []
        for key, ep in pages.items():
            token, half, lane = key
            site = (0, physical_core_id(FA_GROUPS[2 * token + half][lane], inputs.get("core_ids")))
            if (
                not lane
                or not isinstance(ep, Endpoint)
                or (ep.child, ep.core) != site
                or not (0 < ep.nbytes <= 4 * count and ep.nbytes % 4 == 0)
            ):
                raise ValueError("resident page prefix does not belong to the primary")
            live.append((f"pages{key}", ep))
        host_binding.validate(
            (worker.device_memory(),),
            devices,
            live=live,
            writes=writes,
        )
    else:
        _local_endpoints(worker, devices, inputs, pages, 4 * count, "pages", writes)


@dataclass(frozen=True)
class Selection:
    form: int
    counts: tuple
    headers: tuple = ()
    roots: tuple = ()
    endpoints: dict | None = None
    visible: tuple = ()
    lease: object = None


def _selection(batch, inputs, devices, table, slots):
    selected = inputs.get("selection_fa")
    roots = inputs.get("selection_sources")
    scan = inputs.get("selection_scan")
    if "selection_offset" in inputs or (roots is not None and ("roots" in inputs or selected is not None)):
        raise ValueError("selection needs one ordered source per token")
    if roots is not None:
        if (
            len(roots) != 8
            or any(not isinstance(ep, Endpoint) or ep.nbytes != HEADER_BYTES for ep in roots)
            or len({(ep.child, ep.core) for ep in roots}) != 8
        ):
            raise ValueError("selection needs eight distinct complete Scan roots")
        host_binding.validate(
            (batch.worker.device_memory(),),
            devices,
            live=list(enumerate(roots)),
            writes=(),
        )
        counts = tuple(inputs["selection_counts"])
        if len(counts) != 8 or any(type(n) is not int or not 0 <= n < SELECTION for n in counts):
            raise ValueError("invalid source Scan geometry")
        lease = inputs.get("selection_lease")
        if lease is None or storage.publication(batch.worker, roots[0].address.base) is not lease:
            raise ValueError("resident Scan roots require their accepted selection lease")
        terms, actual = lease.require_reader(batch, devices, inputs["pool"])
        if (
            counts != actual
            or any(a is not b for a, b in zip(roots, terms.roots, strict=True))
            or terms.homes != tuple(inputs.get("pool_binding", ()))
            or terms.page_bytes != table.tobytes()
        ):
            raise ValueError("resident Scan roots differ from the published image")
        return Selection(TOKEN_ROOT, counts, roots=tuple(roots), lease=lease)

    if selected is not None and set(selected) == set(_keys()):
        _local_endpoints(batch.worker, devices, inputs, selected, HEADER_BYTES, "selection_fa")
        if scan is not None:
            if scan.batch is not batch or any(scan.outputs["selection_fa"][k] is not selected[k] for k in _keys()):
                raise ValueError("selection_fa does not name the current Scan outputs")
            visible = tuple(scan.frames[t, 0].visible for t in range(8))
        else:
            from .....common.candidate_pool import Selection as PublishedSelection  # noqa: PLC0415

            issued = storage.publication(batch.worker, selected[0, 0, 0].address.base)
            if not isinstance(issued, PublishedSelection):
                raise ValueError("C1 reuse requires a completed L24 publication")
            issued.verify(batch.worker, devices, inputs)
            visible = tuple(issued.scan.frames[t, 0].visible for t in range(8))
        for v in visible:
            cache_slots(table, slots, 0, v)
        return Selection(LOCAL_HEADER, tuple(min(512, v) for v in visible), endpoints=selected, visible=visible)

    if scan is not None:
        raise ValueError("Scan requires its exact 80 selection_fa endpoints")
    return _host_selection(inputs, selected, table, slots)


def _host_selection(inputs, selected, table, slots):
    if selected is None:
        headers = _headers(inputs["ids"])
    elif set(selected) == {owner for group in FA_GROUPS for owner in group}:
        headers = tuple(_local_headers(selected))
    else:
        raise ValueError("selection_fa requires 80 local headers")
    for header in headers:
        ids = header[0, 1 : 1 + int(header[0, 0])]
        if np.any(ids // 128 >= len(table)) or np.any(128 * table[ids // 128].astype("i8") + ids % 128 >= slots):
            raise ValueError("selected ID exceeds page table or pool capacity")
    counts = tuple(int(header[0, 0]) for header in headers)
    if "roots" not in inputs:
        return Selection(LOCAL_SEGMENT, counts, headers=headers)
    if inputs.get("scope_owners") is not None:
        raise ValueError("scope_owners is not supported by single-device Sparse Attention")
    owners = tuple(range(120))
    mapping = tuple(inputs["roots"])
    if len(mapping) != 8 or any(type(r) is not int or not 0 <= r < 120 for r in mapping) or len(set(mapping)) != 8:
        raise ValueError("roots must name eight distinct logical Cores")
    return Selection(
        TOKEN_ROOT,
        counts,
        headers,
        tuple((0, physical_core_id(owners[rank], inputs.get("core_ids"))) for rank in mapping),
    )


@dataclass
class Source:
    worker: object
    devices: tuple
    batch: object
    homes: tuple
    region: storage.Region
    producer: dict | None
    generation: object
    upload: object
    next_offset: int
    operands: list
    endpoints: dict
    initialized: list
    published: bool = False
    revision: int = 0
    signature: tuple = ()
    lease: object = None

    def attach(self, binding):
        binding.update(
            source=self,
            next_global_offset=self.next_offset,
            fixed_operands=tuple(self.operands),
            endpoints=self.endpoints,
        )
        self.signature = self._signature(binding)

    def _signature(self, binding):
        return (
            binding["worker"],
            binding["batch"],
            binding["device_ids"],
            self.lease,
            tuple(binding.output_endpoints),
            tuple(tuple(row.items()) for row in binding["endpoints"].values()),
            storage.arguments(binding["tasks"]),
        )

    def validate(self, binding):
        if self.upload is not None or not self.published or self.signature != self._signature(binding):
            raise ValueError("attention needs its original published pool, placement and operands")
        if self.lease is not None:
            self.lease.require_reader(self.batch, self.devices, self.producer)
        self.generation.require(self.worker, self.revision)
        if self.region not in self.generation.regions and not any(
            r.starts == self.region.starts and r.size == self.region.size for r in self.generation.regions
        ):
            raise ValueError("attention pool generation does not own the four home views")
        pool = self.producer
        if pool is not None and (
            pool["worker"] is not self.worker
            or tuple(pool["device_ids"]) != self.devices
            or pool["generation"] is not self.generation
            or tuple(pool["home_tensors"]) != self.homes
            or tuple(pool["shape"]) != tuple(self.homes[0].shapes)
            or pool["global_offset"] != self.homes[0].byte_offset
            or pool["nbytes"] != self.region.size
            or pool["memory"] != "global"
        ):
            raise ValueError("attention changed its producer pool or revision")


def _pool(batch, inputs, devices, memories, initialized):
    offset = inputs.get("global_offset", 0)
    if type(offset) is not int or offset < 0 or offset % 64:
        raise ValueError("attention GM offset must be a nonnegative aligned byte offset")
    main = inputs.get("main_cache")
    pool = inputs.get("pool") if main is None else main["pool"]
    supplied = inputs.get("pool_binding")
    generation = upload = producer = None
    if isinstance(pool, dict):
        producer = pool
        start = pool["global_offset"]
        shape = tuple(pool["shape"])
        if (
            pool["worker"] is not batch.worker
            or tuple(pool["device_ids"]) != devices
            or pool["memory"] != "global"
            or len(shape) != 2
            or shape[1] != 320
            or pool["nbytes"] != shape[0] * 320
        ):
            raise ValueError("attention requires its producer pool in this Worker")
        slots = shape[0]
        generation = pool["generation"]
        generation.require(batch.worker, generation.revision, batch=batch)
    elif supplied is not None:
        raise ValueError("a resident pool requires its producer's current generation")
    else:
        data = np.asarray(pool)
        if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != 320:
            raise ValueError("attention requires a byte pool of 320-byte records")
        start, slots = offset, len(data)
    if type(slots) is not int or slots <= 0 or inputs.get("pool_slots", slots) != slots:
        raise ValueError("invalid attention pool capacity")
    region = storage.global_region("attention pool", memories, devices, start, slots * 320)
    bases = tuple(m.get_base_addr(memory="global") + start for m in memories)
    homes = tuple(address.tensor((slots, 320), DataType.UINT8) for address in bases)
    if (
        supplied is not None
        and tuple(supplied) != homes
        or producer is not None
        and tuple(pool["home_tensors"]) != homes
    ):
        raise ValueError("pool views must name one payload on every home")
    if producer is None:
        storage.preflight(batch.worker, (region,))
        generation = storage.Image(batch.worker, (), batch=batch, deferred=region)
        upload = reserve_pool(batch, generation, bases[0], data)
        storage.activate_batch(batch, (generation,))
    end = max(offset, (start + region.size + 63) // 64 * 64)
    return Source(batch.worker, devices, batch, homes, region, producer, generation, upload, end, [], {}, initialized)


def _front_sources(batch, inputs, devices, table):
    front = inputs.get("front")
    if front is not None:
        queries = paged._sources(batch, front, devices, "query", (32, 512), DataType.BFLOAT16)
        windows = paged._sources(batch, front, devices, "window", (256, 544), DataType.UINT8)
    else:
        queries = np.asarray(inputs["query"])
        windows = np.asarray(inputs["window"])
        if queries.dtype != np.uint16 or queries.shape != (8, 64, 512):
            raise ValueError("attention requires eight sets of 64 BF16 heads")
        if windows.dtype != np.uint8 or windows.size != 256 * 544:
            raise ValueError("attention requires 256 window records of 544 bytes")
        windows = windows.reshape(256, 544)
    visible = np.asarray(inputs["visible"])
    if visible.shape != (8, 128) or visible.dtype.kind not in "iu" or np.any(visible < -1) or np.any(visible >= 256):
        raise ValueError("invalid visible positions for the 256-record window")
    page_sites = {}
    main = inputs.get("main_cache")
    if main is not None:
        pages = main["pages"]
        pages["image"].verify(batch.worker, devices, pages, words=table, batch=batch)
        page_sites = {site: r for r, site in pages["owner_placement"].items()}
    return queries, windows, visible, page_sites


def _window(source, site, fallback, visible):
    if not isinstance(source, np.ndarray) and site in source:
        return visible.astype("<i4"), source[site], False
    positions, unique = compact_rows(visible)
    if isinstance(source, np.ndarray):
        return positions, source[unique], False
    return positions, (source[fallback], unique), True


def _page_words(sel, t, lane, n, limit):
    if sel.headers:
        start = 1 + 128 * (lane - 1)
        words = int(sel.headers[t][0, start : start + n].max()) // 128 + 1
    elif sel.form == LOCAL_HEADER:
        words = (sel.visible[t] + 127) // 128
    else:
        words = (sel.counts[t] + 127) // 128 if sel.counts[t] < 512 else limit
    if not 0 < words <= limit:
        raise ValueError("selection exceeds page table")
    return words


def _plan(batch, inputs, devices, cores, sel, table, fixed):
    queries, windows, visible, page_sites = _front_sources(batch, inputs, devices, table)
    dynamic = sel.form == LOCAL_HEADER
    source_placement = inputs.get("front", {}).get("physical_cores")
    rows, sizes = [[] for _ in cores], [[] for _ in cores]
    roles = [REUSE | (DYNAMIC_COUNTS if dynamic else 0)] * 4
    plans = {}
    for t in range(8):
        reticle, first = t // 2, 10 * (t % 2)
        child = 0
        row = cores[reticle][first : first + 10]
        if sel.form == TOKEN_ROOT:
            root = sel.roots[t]
            site = root if sel.headers else (root.child, root.core)
            sources = {site} if site[0] == child else set()
        else:
            sources = set()
        ordered, outputs, primary = paged._assign(
            t, sources, sel.counts[t], page_sites, row, fixed=fixed or sel.form != TOKEN_ROOT, child=child
        )
        rows[reticle].extend(ordered)
        for h in (0, 1):
            root = outputs[h]
            roles[reticle] |= root << (20 + 3 * (2 * (t % 2) + h))
            group = tuple((0, physical_core_id(o, source_placement)) for o in FA_GROUPS[2 * t + h])
            for lane in range(5):
                key = t, h, lane
                site = child, ordered[5 * h + lane]
                index = first + 5 * h + lane
                n = 128 if not lane else min(128, max(0, sel.counts[t] - 128 * (lane - 1)))
                reader = primary.get(lane) == h
                if lane and n:
                    roles[reticle] |= 1 << index
                    if reader:
                        roles[reticle] |= h << (32 + 4 * (t % 2) + lane - 1)
                local = sel.form != TOKEN_ROOT or site in sources
                remote = False
                w = q = positions = None
                fallback = group[0]
                query_site = site if site in group else fallback
                if "front" in inputs:
                    q = queries[query_site]
                if not lane:
                    positions, w, remote = _window(windows, site, fallback, visible[t])
                words = _page_words(sel, t, lane, n, len(table)) if reader else 0
                role = (t % 2) | h << 1 | reader << 2 | root << 3 | remote << 6 | local << 7
                if lane:
                    role |= 128 * (lane - 1) << 8
                role |= sel.counts[t] << 18
                end = WORKSPACE_BYTES if lane == root else GATHERED_O
                variable = bool(dynamic and lane and n)
                extra = end + SINK_BYTES + (0 if variable else MASK_BYTES)
                size = extra
                if not lane:
                    size += 512 + (4 * len(w[1]) if remote else 0)
                elif n:
                    size += (PAIR_BYTES if reader else 0) + 320 * n + 4 * variable
                sizes[reticle].append(size)
                plans[key] = dict(
                    root=root,
                    size=size,
                    extra=extra,
                    end=end,
                    visible=positions,
                    query=q,
                    query_core=None if q is None or isinstance(q, int) else query_site[1],
                    window=w,
                    window_core=_window_core(w),
                    rank=page_sites.get(site),
                    metadata=(int(q is not None), int(q is not None), 1, words, 0, n, role, sel.form),
                )
    return plans, tuple(map(tuple, rows)), sizes, tuple(roles)


def _window_core(window):
    if isinstance(window, tuple):
        return window[0].core
    if window is not None and not isinstance(window, np.ndarray):
        return window.core
    return None


def _endpoint(view):
    return Endpoint(view.address, view.nbytes, view.child, view.core, view.device)


def _allocate(batch, source, cleanup, memories, site, data, dtype):
    child, core = site
    allocation = memories[child].alloc_local((core,), shape=data.shape, dtype=dtype)
    cleanup.callback(memories[child].free_local, allocation)
    storage.allocated(batch.worker, allocation)
    address = allocation[0]
    view = batch.view(address.tensor(data.shape, dtype), child=child, core=core, address=address)
    batch.input(view, data=np.ascontiguousarray(data).tobytes())
    source.initialized.append(view)
    source.operands.append(view)
    return view


def _input(batch, source, ep, dtype, *, pending=False):
    shape = (ep.nbytes // 4,)
    if pending:
        view = batch.view(
            ep.tensor(shapes=shape, dtype=dtype),
            child=ep.child,
            core=ep.core,
            address=ep.address,
        )
    else:
        # Completed Scan outputs are held by their publication or reader lease.
        view = ep.protected_input(batch, shapes=shape, dtype=dtype)
    source.operands.append(view)
    return view


def _roots(batch, source, cleanup, memories, selection):
    if selection.form != TOKEN_ROOT:
        return ()
    if selection.headers:
        return tuple(
            _endpoint(_allocate(batch, source, cleanup, memories, site, header, DataType.INT32))
            for site, header in zip(selection.roots, selection.headers, strict=True)
        )
    return selection.roots


def _pages(batch, source, cleanup, memories, inputs, table, plan, key, site):
    count = plan["metadata"][3]
    if "page_bindings" in inputs:
        ep = inputs["page_bindings"][key].slice(0, count * 4)
        if (ep.child, ep.core) != site:
            raise ValueError("page binding must be local to its actual primary")
        if source.producer is not None:
            return ep, _input(batch, source, ep, DataType.UINT32, pending=inputs.get("page_source") is not None)
        # A Host pool supplies the authoritative pages. The caller names
        # their final locations, which may still contain an earlier table.
        tensor = ep.tensor(shapes=(count,), dtype=DataType.UINT32)
        view = batch.view(tensor, child=ep.child, core=ep.core, address=ep.address)
        batch.input(view, data=table[:count].tobytes())
        source.initialized.append(view)
        source.operands.append(view)
        return ep, view
    if plan["rank"] is not None:
        pages = inputs["main_cache"]["pages"]
        ep = pages["endpoints"][plan["rank"]].slice(0, count * 4)
        return ep, _input(batch, source, ep, DataType.UINT32, pending=pages["image"].batch is batch)
    view = _allocate(batch, source, cleanup, memories, site, table[:count], DataType.UINT32)
    return _endpoint(view), view


def _selection_operand(batch, source, cleanup, memories, selection, inputs, key, site, roots, count):
    t, _, lane = key
    if selection.form == LOCAL_SEGMENT:
        start = 1 + 128 * (lane - 1)
        ids = selection.headers[t][0, start : start + count]
        view = _allocate(batch, source, cleanup, memories, site, ids, DataType.INT32)
        return _endpoint(view), view
    if selection.form == TOKEN_ROOT:
        ep = roots[t]
        if selection.headers:
            return ep, _input(batch, source, ep, DataType.INT32, pending=True)
    else:
        ep = selection.endpoints[key]
        if (ep.child, ep.core) != site:
            raise ValueError("selection_fa differs from the assigned compressed reader")
    return ep, _input(batch, source, ep, DataType.INT32, pending="selection_scan" in inputs)


def _inputs(batch, inputs, devices, memories, initialized):
    sink = np.asarray(inputs["sink"])
    if sink.dtype.kind != "f" or sink.size != 64:
        raise ValueError("attention requires one floating-point sink per head")
    sink = sink.astype("<f4").reshape(64)
    source = _pool(batch, inputs, devices, memories, initialized)
    slots = source.homes[0].shapes[0]
    table = np.asarray(inputs["table"])
    if (
        table.ndim != 1
        or table.dtype.kind not in "iu"
        or not len(table)
        or np.any(table < 0)
        or np.any(table >= (slots + 127) // 128)
    ):
        raise ValueError("invalid page table for compressed attention pool")
    table = table.astype("<u4")
    check_pages(batch.worker, inputs, devices)
    if "page_bindings" in inputs and inputs["page_count"] != len(table):
        raise ValueError("resident page table differs from its declared extent")
    sel = _selection(batch, inputs, devices, table, slots)
    if "page_bindings" in inputs and source.producer is not None:
        # A completed L24 selection verifies the pages in _selection.
        # An in-graph L24 rescan uses the preceding L20 publication.
        if sel.form != LOCAL_HEADER:
            raise ValueError("resident page prefixes require a C1 selection")
        if (origin := inputs.get("page_source")) is not None:
            if (
                origin["batch"] is not batch
                or origin["source"].producer is not source.producer
                or any(origin["endpoints"][key]["pages"] is not ep for key, ep in inputs["page_bindings"].items())
            ):
                raise ValueError("pending page prefixes must come from the same batch and pool")
        elif (scan := inputs.get("selection_scan")) is not None:
            if scan.candidate_publication is None:
                raise ValueError("resident page prefixes require a C1 publication")
            scan.candidate_publication.verify_pages(batch.worker, inputs)
    source.lease = sel.lease
    if source.producer is not None and source.generation.staged is None:
        # The L2 loan ends at the L3 wait. L3's output batch can live past
        # that point without retaining the completed L2 pool or Scan roots.
        owner = sel.lease.cleanup if sel.lease is not None else batch
        source.generation.retain(batch.worker, owner)
    return source, slots, sink, table, sel


def _store_window(plan, extra, static, allocate, unused):
    static(extra, plan["visible"], DataType.INT32)
    window = plan["window"]
    if isinstance(window, tuple):
        window, unique = window
        if len(unique):
            static(extra + 512, unique, DataType.INT32)
    if isinstance(window, np.ndarray):
        return allocate(window, DataType.UINT8).tensor if len(window) else unused
    return window.tensor


def fields(batch, inputs, devices, cores, memories, workspace, initialized, *, fixed, publish=False):
    source, slots, sink, table, sel = _inputs(batch, inputs, devices, memories, initialized)
    plans, rows, sizes, roles = _plan(batch, inputs, devices, cores, sel, table, fixed)
    if "page_bindings" in inputs and source.producer is not None:
        readers = {key: 4 * plan["metadata"][3] for key, plan in plans.items() if plan["metadata"][3]}
        if readers != {key: ep.nbytes for key, ep in inputs["page_bindings"].items()}:
            raise ValueError("resident prefixes differ from the actual compressed readers")
    frames, cleanup = paged.allocate_fields(batch, memories, rows, sizes, roles, publish=publish)
    roots = _roots(batch, source, cleanup, memories, sel)
    spaces = {(t, h, lane): frames[t // 2][10 * (t % 2) + 5 * h + lane] for t, h, lane in _keys()}
    for key, plan in plans.items():
        t, h, lane = key
        reticle, local = t // 2, 10 * (t % 2) + 5 * h + lane
        child = 0
        core = rows[reticle][local]
        address = spaces[key]
        endpoints = source.endpoints[key] = {}
        end, extra = plan["end"], plan["extra"]
        compact, _, _, words, _, count, role, form = plan["metadata"]
        dynamic = bool(lane and count and form == LOCAL_HEADER)
        if form == LOCAL_HEADER:
            endpoints["selection"] = sel.endpoints[key]
        if form == TOKEN_ROOT:
            endpoints["selection"] = roots[t]

        def field(offset, shape, dtype=DataType.UINT8):
            start = address + offset
            return batch.view(start.tensor(shape, dtype), child=child, core=core, address=start)

        def static(offset, data, dtype):
            view = field(offset, data.shape, dtype)
            batch.input(view, data=np.ascontiguousarray(data).tobytes())
            initialized.append(view)
            return view

        def allocate(data, dtype):
            return _allocate(batch, source, cleanup, memories, (child, core), data, dtype)

        plan["metadata"] = compact, compact, 1, words, slots, count, role, form
        static(0, np.asarray(plan["metadata"], "<u8"), DataType.UINT64)
        static(end, sink[32 * h : 32 * h + 32], DataType.FLOAT32)
        if not dynamic:
            valid = np.arange(128) < count if lane else plan["visible"] >= 0
            static(end + SINK_BYTES, np.where(valid, 0.0, -np.inf).astype("<f4"), DataType.FLOAT32)
        workspace(batch, field, initialized, compact=compact, root=lane == plan["root"])
        if not compact:
            padded = np.zeros((4, 16, 512), "<u2")
            padded[:, :8] = inputs["query"][t, 32 * h : 32 * (h + 1)].reshape(4, 8, 512)
            plan["query"] = static(QUERY, padded.reshape(64, 512), DataType.BFLOAT16).tensor
        plan["pages"] = address.tensor((1,), DataType.UINT32)
        unused = address.tensor((1,), DataType.UINT8)
        if not lane:
            plan["window"] = _store_window(plan, extra, static, allocate, unused)
            continue

        plan["window"] = unused
        if not count:
            continue
        records = field(extra + (PAIR_BYTES if words else 0), (count, 320))
        batch.output(records)
        endpoints["records"] = _endpoint(records)
        if dynamic:
            length = field(plan["size"] - 4, (1,), DataType.UINT32)
            batch.output(length)
        else:
            length = field(40, (1,), DataType.UINT32)
        endpoints["count"] = _endpoint(length)
        if not words:
            if dynamic:
                ep = sel.endpoints[key]
                if (ep.child, ep.core) != (child, core):
                    raise ValueError("paired reader needs its local selection count")
                view = _input(batch, source, ep.slice(0, 4), DataType.INT32, pending="selection_scan" in inputs)
                plan["window"] = ep.slice(0, 4).tensor()
                batch.indirect_input(view)
            continue
        site = child, core
        endpoints["pages"], pages = _pages(batch, source, cleanup, memories, inputs, table, plan, key, site)
        plan["pages"] = pages.tensor
        endpoints["selection"], ids = _selection_operand(
            batch, source, cleanup, memories, sel, inputs, key, site, roots, count
        )
        other = t, 1 - h, lane
        other_core = rows[reticle][10 * (t % 2) + 5 * (1 - h) + lane]
        destination = spaces[other] + plans[other]["extra"]
        paired = batch.view(
            destination.tensor((count, 320), DataType.UINT8), address=destination, child=child, core=other_core
        )
        directory = field(extra, (PAIR_BYTES,))
        prepare_sram_peers(batch, name=f"attention.reuse{key}", sources=(ids, paired), targets=(directory,))
        initialized.append(directory)
        endpoints["directory"] = _endpoint(directory)
    return paged.PagedFields(
        rows,
        frames,
        cleanup,
        spaces,
        plans,
        roles,
        source.homes,
        source,
    )
