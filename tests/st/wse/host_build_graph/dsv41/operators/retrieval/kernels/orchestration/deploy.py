# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C1 and C2 full-history scans and C1 candidate rescoring on 15 Cores per token."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.c1_cache import bind_index_cache, bind_main_cache, cache_outputs
from .....common.deployment import CORES, LI_GROUPS, require_die
from .....common.exchange import native as exchange
from .....common.host_binding import encode_bf16
from .....common.index_scan_inputs import (
    CAND_POOL,
    SELECTION,
    bind_id_rows,
    bind_scan_query,
    scan_context,
    scan_page_slice,
)
from .....common.index_traffic import track_transfers
from .....common.operator_tasks import Pipeline
from .....common.tensor_transfer import Endpoint
from .....common.topology import CORES_PER_DEVICE, scope_placement
from .layout import (
    LOCAL_CANDIDATES,
    PREFIX,
    SCORES,
    align,
    block_output_offset,
    received_offset,
    selected_offset,
    summary_offset,
    workspace_bytes,
)

DEVICE_IDS = (0, 1, 2, 3)


class RetrievalMode(Enum):
    C1 = "c1"
    C2 = "c2"


def upload(worker, address, data):
    payload = data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes()
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


@dataclass
class Deployment:
    task_args: tuple
    core_rows: tuple
    publications: tuple
    peer_bindings: tuple
    outputs: dict
    output_addresses: dict
    traffic_ranges: dict
    device_ids: tuple
    next_global_offset: int

    @property
    def counts(self):
        return set().union(*(plan.counts for plan in self.publications))

    def native_tasks(self, program):
        if self.counts:
            raise ValueError("native retrieval requires directly visible peer SRAM")
        plan = Pipeline(self.device_ids, program)
        plan.retain.extend(self.peer_bindings)
        for child, chip in enumerate(plan.chips):
            args = self.task_args[child]
            tables = [args.tensor(i) for i in range(150, 154)]
            blocks = []
            # Both tokens execute the same summary and selection collectives.
            # Keep their source tables separate and share the four PE barriers.
            for i, core in enumerate(self.core_rows[child]):
                fields = [args.tensor(5 * i + j) for j in range(5)]
                blocks.append((core, fields + tables, (0,)))
            chip.add(138, blocks, writes=(0,), groups=4)
        return plan, {138: program.core}

    def launch(self, orch, handles, config, *, dependencies=()):
        ready = tuple(
            item
            for plan in self.publications
            for item in plan.launch(orch, handles["exchange"], config, dependencies=dependencies)
        )
        tasks = [host_binding.invocation_args(args, (*dependencies, *ready)) for args in self.task_args]
        return orch.submit_next_level_group(handles["scan"], tasks, config, workers=list(range(4)))


def _scan_blocks(start, ratio):
    if ratio not in (1, 2) or type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("LI expects a valid eight-token decode batch in the 128K context")
    return ((start + 8) // ratio + 7) // 8


def scan_geometry(start, ratio):
    return _geometry(_scan_blocks(start, ratio), ratio, rescan=False)


def _geometry(blocks, ratio, *, rescan):
    if rescan:
        blocks = min(blocks, CAND_POOL - 1)
    padded = 1 << (max(1, (blocks + 14) // 15) - 1).bit_length()
    local_k = min(SELECTION - 1, padded * 8)
    local_b = min(CAND_POOL - 1, padded) if ratio == 1 and not rescan else 0
    capacity = max(8 * padded, min(blocks * 8, 15 * local_k), min(blocks, 15 * local_b), 128)
    return padded, capacity, local_k, local_b


def _validate_pages(inputs, split, combined, blocks):
    names = ("split_k", "split_s") if combined is None else ("split_k", "split_s", "combined_k")
    if "index_cache" in inputs:
        cache = inputs["index_cache"]
        shapes = {name: tuple(cache[name]["shape"]) for name in names}
    else:
        cache = inputs["read_only_cache"]
        shapes = {name: np.asarray(cache[name]).shape for name in names}
        if any(np.asarray(cache[name]).dtype != np.uint8 for name in shapes):
            raise ValueError("index cache requires byte records")
    if len(shapes["split_k"]) != 2 or shapes["split_k"][1] != 64 or shapes["split_s"] != (shapes["split_k"][0], 4):
        raise ValueError("invalid split cache shape")
    tables = [(split, shapes["split_k"][0] // 8)]
    if combined is not None:
        if len(shapes["combined_k"]) != 2 or shapes["combined_k"][1] != 544:
            raise ValueError("invalid combined cache shape")
        tables.append((combined, shapes["combined_k"][0]))
    for values, rows in tables:
        table = np.asarray(values)
        if (
            table.ndim != 1
            or table.dtype.kind not in "ui"
            or len(table) * 16 < blocks
            or np.any(table < 0)
            or np.any(table >= len(table))
        ):
            raise ValueError("invalid or short scan page table")
        block = np.arange(blocks)
        if np.any(16 * table[block // 16].astype("i8") + block % 16 >= rows):
            raise ValueError("scan page table exceeds cache capacity")


def _resident_pool_end(worker, main, pages, memories, device_ids, mode):
    pool = main["pool"]
    placement = pages["split_k"]["owner_placement"]
    if (
        set(placement) != set(range(8))
        or len(set(placement.values())) != 8
        or any(
            pages[name]["owner_placement"] != placement
            for name in ("split_s", "combined_k", "split_pages", "combined_pages")
        )
    ):
        raise ValueError("index cache fields must share eight owner placements")
    if mode is RetrievalMode.C1 and main["pages"]["owner_placement"] != placement:
        raise ValueError("main and index cache must share the ordered eight-owner prefix")
    start = pool["global_offset"]
    shape = tuple(pool["shape"])
    if (
        pool["worker"] is not worker
        or tuple(pool["device_ids"]) != device_ids
        or pool["memory"] != "global"
        or type(start) is not int
        or start < 0
        or len(shape) != 2
        or shape[1] != 320
        or shape[0] <= 0
        or pool["nbytes"] != 320 * shape[0]
    ):
        raise ValueError("invalid main pool binding")
    end = start + pool["nbytes"]
    for memory, tensor in zip(memories, pool["home_tensors"], strict=True):
        window = memory.get_base_addr(memory="global")
        if end > window.nbytes or tensor != (window + start).tensor(shapes=shape, dtype=DataType.UINT8):
            raise ValueError("main pool must bind the same home GM range on every child")
    return end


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


@dataclass
class ScanPlan:
    inputs: dict
    mode: RetrievalMode
    device_ids: tuple
    memories: tuple
    workspace_offset: int
    live: list
    writes: list
    arenas: dict
    selection_fa: dict
    split_table: np.ndarray
    sources: dict
    headers: dict
    context: dict | None
    padded: int
    capacity: int
    local_k: int
    local_b: int


def _plan_cache(inputs, memories, device_ids, physical, workspace_offset, history_blocks):
    """Use full history bounds for addressing even when only candidate blocks are scored."""
    rescan = inputs.get("cand_pool") is not None
    live, cache_writes = [], []
    sources = {"split_k": {}, "split_s": {}}
    if "index_cache" in inputs:
        pages = inputs["index_cache"]
        sp = pages["split_table"]
        cp = None if rescan else pages["combined_table"]
        for name in ("split_k", "split_s", "combined_k", "split_pages", "combined_pages"):
            if name in pages:
                live.extend(
                    (f"index_cache.{name}[{owner}]", endpoint) for owner, endpoint in pages[name]["endpoints"].items()
                )
        if not rescan:
            main = inputs["main_cache"]
            live.extend((f"main_pages[{owner}]", endpoint) for owner, endpoint in main["pages"]["endpoints"].items())
        for name in sources:
            sources[name] = pages[name]["endpoints"]
    else:
        sp = inputs["history"][0]
        cp = None if rescan else inputs["history"][1]
        data = inputs["read_only_cache"]
        fields = [
            ("split_k", 0x1000000, np.asarray(data["split_k"]).nbytes),
            ("split_s", 0x2000000, np.asarray(data["split_s"]).nbytes),
        ]
        if not rescan:
            fields += [
                ("combined_k", 0x2100000, np.asarray(data["combined_k"]).nbytes),
                ("main_pages", 0x3000000, np.asarray(inputs["table"]).size * 4),
                ("split_pages", 0x3001000, np.asarray(sp).size * 4),
                ("combined_pages", 0x3002000, np.asarray(cp).size * 4),
            ]
        for owner in range(8):
            child, core = divmod(physical[owner], CORES_PER_DEVICE)
            for name, offset, size in fields:
                endpoint = Endpoint(
                    memories[child].get_base_addr(coreid=core) + workspace_offset + offset,
                    size,
                    child,
                    core,
                    device_ids[child],
                )
                if name in sources:
                    sources[name][owner] = endpoint
                cache_writes.append((f"initialize_{name}[{owner}]", endpoint))
    _validate_pages(inputs, sp, cp, history_blocks)
    return np.asarray(sp, "<u4"), sources, live, cache_writes


def _candidate_headers(cand_pool, start, ratio):
    if cand_pool is None:
        return {}
    if isinstance(cand_pool, dict):
        if set(cand_pool) != set(range(CORES)):
            raise ValueError("cand_pool requires a local header on each scan Core")
        return {}
    headers = bind_id_rows("cand_pool", CAND_POOL, cand_pool, 3)
    for token, group in enumerate(LI_GROUPS):
        row = headers[group[0]][0]
        if np.any(row[1 : 1 + row[0]] >= ((start + token + 1) // ratio + 7) // 8):
            raise ValueError("candidate block exceeds visible history")
    return headers


def plan_scan(worker, inputs, *, mode: RetrievalMode, device_ids=DEVICE_IDS, workspace_offset=0):
    """Plan Scan and its FA outputs before either Scan or Fetch writes to SRAM."""
    if not isinstance(mode, RetrievalMode):
        raise ValueError("retrieval requires an explicit C1 or C2 mode")
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    physical = scope_placement(inputs.get("scope_owners"))
    placement = _scan_placement(inputs, physical)
    ratio, start = inputs["ratio"], inputs["start"]
    history_blocks = _scan_blocks(start, ratio)
    cand_pool = inputs.get("cand_pool")
    rescan = cand_pool is not None
    if rescan and mode is not RetrievalMode.C1:
        raise ValueError("only C1 supports candidate rescoring")
    headers = _candidate_headers(cand_pool, start, ratio)
    padded, capacity, local_k, local_b = _geometry(history_blocks, ratio, rescan=rescan)
    sp, sources, live, cache_writes = _plan_cache(
        inputs, memories, device_ids, physical, workspace_offset, history_blocks
    )
    scan_writes = []
    arenas, selection_fa = {}, {}
    linked = "scan_q" in inputs
    rows = inputs.get("query_rows", 1)
    fields = [] if linked else [("query", 2176), ("weight", 64)]
    fields.append(("split_pages", sp.nbytes))
    if headers:
        fields.append(("cand_pool", CAND_POOL * 4))
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            child, core = placement[token, stripe]
            base = memories[child].get_base_addr(coreid=core) + workspace_offset
            extent = received_offset if stripe else workspace_bytes
            size = extent(padded, capacity, local_k, local_b)
            publish_fa = mode is RetrievalMode.C1 and stripe < 10
            if publish_fa:
                size += align(SELECTION * 4)
            arena = Endpoint(base, size, child, core, device_ids[child])
            arenas[token, stripe] = arena
            if publish_fa:
                selection_fa[token, stripe // 5, stripe % 5] = arena.slice(size - align(SELECTION * 4), SELECTION * 4)
            if isinstance(cand_pool, dict):
                source = cand_pool[owner]
                if (
                    not isinstance(source, Endpoint)
                    or source.nbytes != CAND_POOL * 4
                    or (source.child, source.core) != (child, core)
                ):
                    raise ValueError("each scan requires a complete cand_pool header on its own Core")
                live.append((f"cand_pool[{owner}]", source))
            scan_writes.append((f"scan_workspace[{token},{stripe}]", arena))
            cursor = arena.nbytes
            if linked:
                for name, minimum in (("scan_q", rows * 2176), ("scan_weights", 64)):
                    source = inputs[name][token, stripe]
                    if (
                        not isinstance(source, Endpoint)
                        or (source.child, source.core, source.device_id) != (child, core, device_ids[child])
                        or source.nbytes < minimum
                    ):
                        raise ValueError("scan query/weight differs from complete actual source-owned Core SRAM")
                    if name == "scan_q":
                        bind_scan_query(source, rows)
                    live.append((f"{name}[{token},{stripe}]", source))
            for name, extent in fields:
                scan_writes.append(
                    (
                        f"{name}[{token},{stripe}]",
                        Endpoint(base + cursor, extent, child, core, device_ids[child]),
                    )
                )
                cursor = align(cursor + extent)
    host_binding.validate(memories, device_ids, live=live, writes=cache_writes + scan_writes)
    host_binding.validate(memories, device_ids, live=cache_writes, writes=scan_writes)
    return ScanPlan(
        inputs=inputs,
        mode=mode,
        device_ids=device_ids,
        memories=memories,
        workspace_offset=workspace_offset,
        live=live,
        writes=cache_writes + scan_writes,
        arenas=arenas,
        selection_fa=selection_fa,
        split_table=sp,
        sources=sources,
        headers=headers,
        context=None if linked else scan_context(inputs),
        padded=padded,
        capacity=capacity,
        local_k=local_k,
        local_b=local_b,
    )


def _bind_full_cache(worker, scan, global_offset):
    inputs, device_ids = scan.inputs, scan.device_ids
    memories, workspace_offset = scan.memories, scan.workspace_offset
    source_owners = tuple(range(8))
    if "index_cache" in inputs:
        main, pages = inputs["main_cache"], inputs["index_cache"]
        pool_end = _resident_pool_end(worker, main, pages, memories, device_ids, scan.mode)
        global_offset = max(global_offset, (pool_end + 63) // 64 * 64)
    else:
        source_placement = {rank: (e.child, e.core) for rank, e in scan.sources["split_k"].items()}
        data = inputs["read_only_cache"]
        pool_offset = inputs.get("pool_offset", global_offset)
        main = bind_main_cache(
            worker,
            data["pool"],
            inputs["table"],
            owners=source_owners,
            offset=pool_offset,
            page_offset=workspace_offset + 0x3000000,
            device_ids=device_ids,
            owner_placement=source_placement,
        )
        pages = bind_index_cache(
            worker,
            *inputs["history"][:2],
            owners=source_owners,
            offsets=dict(
                split_k=workspace_offset + 0x1000000,
                split_s=workspace_offset + 0x2000000,
                combined_k=workspace_offset + 0x2100000,
                split_pages=workspace_offset + 0x3001000,
                combined_pages=workspace_offset + 0x3002000,
            ),
            initial=data,
            device_ids=device_ids,
            owner_placement=source_placement,
        )
        global_offset = max(global_offset, (pool_offset + main["pool"]["nbytes"] + 63) // 64 * 64)
    outputs = cache_outputs(main, pages, page_tables=inputs.get("publish_pages", "cache_bindings" in inputs))
    for name in ("split_k", "split_s", "combined_k"):
        binding = pages[name]
        if tuple(binding["owners"]) != source_owners:
            raise ValueError("read-only index cache must retain ordered logical source owners0..7")
        for logical in source_owners:
            e = binding["endpoints"][logical]
            if e.nbytes != int(np.prod(binding["shape"])) or binding["nbytes"] != e.nbytes:
                raise ValueError("cache endpoint must retain the original full replica extent")
            child, core = binding["owner_placement"][logical]
            if (e.child, e.core, e.device_id) != (child, core, device_ids[child]):
                raise ValueError("read-only index cache differs from its declared producer Endpoint")
    return outputs, pages, global_offset


def bind_scan(worker, scan, *, global_offset=0):  # noqa: PLR0912,PLR0915
    """Bind the preflighted scan. A supplied cand_pool only produces position IDs."""
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("scan GM offset must be a nonnegative aligned byte offset")
    inputs, device_ids, memories = scan.inputs, scan.device_ids, scan.memories
    ratio, start = inputs["ratio"], inputs["start"]
    cand_pool = inputs.get("cand_pool")
    context, arenas, sp = scan.context, scan.arenas, scan.split_table
    padded, capacity, local_k, local_b = scan.padded, scan.capacity, scan.local_k, scan.local_b
    words = 2 + 2 * (local_k + local_b)
    if cand_pool is None:
        outputs, pages, global_offset = _bind_full_cache(worker, scan, global_offset)
        sources_by_name = {name: pages[name]["endpoints"] for name in ("split_k", "split_s")}
    else:
        outputs = {}
        sources_by_name = scan.sources
        if "index_cache" not in inputs:
            for name, replicas in sources_by_name.items():
                payload = np.ascontiguousarray(inputs["read_only_cache"][name]).tobytes()
                for endpoint in replicas.values():
                    upload(worker, endpoint.address, payload)
    if scan.selection_fa:
        outputs["selection_fa"] = scan.selection_fa
    peer_bindings = []
    publications = []
    for replicas in sources_by_name.values():
        sources = tuple(replicas[rank] for rank in range(8))
        peers, plan = exchange.prepare_publication(
            worker,
            sources,
            memories,
            consumer_devices=device_ids,
            global_offset=global_offset,
            device_ids=device_ids,
            source_indices=tuple(
                token for token, source in enumerate(sources) if source.device_id != arenas[token, 0].device_id
            ),
        )
        peer_bindings.append(peers)
        publications.append(plan)
        global_offset = plan.next_global_offset
    task_args = []
    core_rows = []
    addresses = {
        name: {}
        for name in (
            "selected_positions",
            "candidate_blocks",
            "scan_weights",
            "scan_scores",
        )
    }
    for child in range(4):
        task = TaskArgs()
        cores = []
        for token in range(8):
            if arenas[token, 0].child != child:
                continue
            for stripe in range(15):
                arena = arenas[token, stripe]
                cores.append(arena.core)
                owner = LI_GROUPS[token][stripe]
                cursor = arena.nbytes

                def alloc(data, dtype, shape=None):
                    nonlocal cursor
                    payload = data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes()
                    address = arena.address + cursor
                    cursor = align(cursor + len(payload))
                    upload(worker, address, payload)
                    shape = (len(payload),) if shape is None else shape
                    return address.tensor(shapes=shape, dtype=dtype), Endpoint(
                        address, len(payload), child, arena.core, device_ids[child]
                    )

                query_stride = 0
                if context is None:
                    query_source = inputs["scan_q"][token, stripe]
                    weight_source = inputs["scan_weights"][token, stripe]
                    rows = inputs.get("query_rows", 1)
                    query_stride = bind_scan_query(query_source, rows)
                    query = query_source.address.tensor(shapes=(rows, 2176), dtype=DataType.UINT8)
                    weight = weight_source.address.tensor(shapes=(1, 32), dtype=DataType.BFLOAT16)
                else:
                    query, _ = alloc(context["query"][token], DataType.UINT8, (1, 2176))
                    weight, weight_endpoint = alloc(
                        encode_bf16(context["weight"][token]),
                        DataType.BFLOAT16,
                        (1, 32),
                    )
                    addresses["scan_weights"][owner] = weight_endpoint
                if cand_pool is None:
                    # The kernel indexes by absolute page ID. Populate only this stripe's interval.
                    page_range = scan_page_slice(start, ratio, token, stripe)
                    table = arena.address + cursor
                    if page_range.start < page_range.stop:
                        upload(worker, table + 4 * page_range.start, sp[page_range])
                    split_pages = table.tensor(shapes=(len(sp),), dtype=DataType.UINT32)
                else:
                    # Noncontiguous candidate blocks can address any visible page.
                    split_pages, _ = alloc(sp, DataType.UINT32, sp.shape)
                # The full scan never reads the candidate slot. Reuse a local input view.
                candidates = split_pages
                if scan.headers:
                    candidates, _ = alloc(scan.headers[owner], DataType.INT32, (1, CAND_POOL))
                elif cand_pool is not None:
                    candidates = cand_pool[owner].tensor(shapes=(1, CAND_POOL), dtype=DataType.INT32)
                metadata = np.zeros(64, "<u8")
                metadata[:13] = (
                    start,
                    ratio,
                    len(sp),
                    padded,
                    local_k,
                    local_b,
                    token,
                    stripe,
                    query_stride,
                    capacity,
                    device_ids[child],
                    scan.mode is RetrievalMode.C1,
                    cand_pool is not None,
                )
                metadata[16:31] = [arenas[token, s].address.base + summary_offset(padded, capacity) for s in range(15)]
                upload(worker, arena.address, metadata)
                upload(
                    worker,
                    arena.address + PREFIX,
                    np.arange(16, dtype="<u4") * words * 4,
                )
                task.add_tensor(arena.tensor(), TensorArgType.INOUT)
                for value in (query, weight, split_pages, candidates):
                    task.add_tensor(value, TensorArgType.INPUT)
                addresses["scan_scores"][owner] = arena.slice(SCORES, max(16, padded) * 8 * 2)
                if stripe == 0:
                    addresses["selected_positions"][owner] = arena.slice(
                        selected_offset(padded, capacity, local_k, local_b), SELECTION * 4
                    )
                    if local_b:
                        addresses["candidate_blocks"][owner] = arena.slice(
                            block_output_offset(padded, capacity, local_k, local_b),
                            CAND_POOL * 4,
                        )
        for value in (
            peer_bindings[0].endpoints[child],
            peer_bindings[1].endpoints[child],
            peer_bindings[0].transport[child],
            peer_bindings[1].transport[child],
        ):
            task.add_tensor(value, TensorArgType.INPUT)
        for word in host_binding.pack_cores(cores):
            task.add_scalar(word)
        core_rows.append(tuple(cores))
        task_args.append(task)
    for name, binding in addresses.items():
        if binding and (name != "scan_scores" or inputs.get("observe_scores")):
            shape = (1, SELECTION * 4) if name == "selected_positions" and cand_pool is not None else None
            outputs[name] = {owner: e.tensor(shapes=shape) for owner, e in binding.items()}
    traffic_ranges = {}
    if cand_pool is None:
        traffic_ranges = track_transfers(
            **{name: tuple(pages[name]["endpoints"].values()) for name in ("split_k", "split_s", "combined_k")},
            local_candidates=tuple(arena.slice(LOCAL_CANDIDATES, 4) for arena in arenas.values()),
            scan_summary=tuple(arena.slice(summary_offset(padded, capacity), 4 * words) for arena in arenas.values()),
            selected_positions=tuple(
                arenas[t, 0].slice(selected_offset(padded, capacity, local_k, local_b), 1025 * 4) for t in range(8)
            ),
        )
    return Deployment(
        tuple(task_args),
        tuple(core_rows),
        tuple(publications),
        tuple(peer_bindings),
        outputs,
        addresses,
        traffic_ranges,
        device_ids,
        global_offset,
    )


def deploy(worker, inputs, *, mode: RetrievalMode, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):
    plan = plan_scan(worker, inputs, mode=mode, device_ids=device_ids, workspace_offset=workspace_offset)
    return bind_scan(worker, plan, global_offset=global_offset)


prepare_standalone = deploy
bind_resident = deploy
