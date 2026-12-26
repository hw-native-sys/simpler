# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-history Retrieval on one L2, ordered by token and then by logical stripe."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.c1_cache import bind_index_cache, bind_main_cache, cache_outputs
from .....common.host_binding import encode_bf16, physical_core_words
from .....common.index_scan_inputs import CAND_POOL, SELECTION, scan_context, scan_page_slice
from .....common.tensor_transfer import Endpoint
from .....common.topology import CORES, LI_GROUPS, physical_core_id, placement_override
from .cache import plan_cache
from .deploy import RetrievalMode, _scan_blocks, check_scan_groups
from .device_layout import (
    PREFIX,
    SCORES,
    align,
    block_output_offset,
    received_offset,
    selected_offset,
    summary_offset,
    workspace_bytes,
)


@dataclass
class DeviceScan:
    args: TaskArgs
    output_addresses: dict
    selection_fa: dict
    outputs: dict


def _root_arguments(frames, split_cache, order):
    args = TaskArgs()
    for frame in frames:
        args.add_tensor(frame, TensorArgType.INOUT)
    for tensor in split_cache:
        args.add_tensor(tensor, TensorArgType.INPUT)
    for word in physical_core_words(order):
        args.add_scalar(word)
    host_binding.validate_root_budget(args, physical_windows=order, check_direction_order=True)
    return args


def deploy_device(worker, inputs, *, mode, device_id, core_ids=None, workspace_offset=0, global_offset=0):
    """Bind eight independent tokens. core_ids indexes physical Cores by logical owner."""
    if not isinstance(mode, RetrievalMode) or worker.level != 2:
        raise ValueError("single-Device Retrieval requires L2 and an explicit C1 or C2 mode")
    if any(name in inputs for name in ("scan_q", "index_cache", "cand_pool", "scope_owners")):
        raise ValueError("standalone Retrieval expects Host inputs, a full history and placement via core_ids")
    if any(type(offset) is not int or offset < 0 or offset % 64 for offset in (workspace_offset, global_offset)):
        raise ValueError("Retrieval offsets must be nonnegative and 64-byte aligned")
    core_ids = placement_override(core_ids)
    cores = tuple(physical_core_id(owner, core_ids) for owner in range(CORES))
    owners = tuple((0, core) for core in cores)
    check_scan_groups(tuple(tuple(owners[owner] for owner in group) for group in LI_GROUPS), lanes=4)
    memory = worker.device_memory()
    # Validate every selected window before initializing any cache, query or workspace.
    for core in cores:
        memory.get_base_addr(coreid=core, deviceid=device_id)
    placement = {(t, s): owners[owner] for t, group in enumerate(LI_GROUPS) for s, owner in enumerate(group)}
    scan = _plan_scan(worker, inputs, mode, (device_id,), (memory,), workspace_offset, owners, placement)
    outputs, pages = _bind_full_cache(worker, scan, global_offset)
    frames = []
    order = []
    for (token, stripe), arena in scan.arenas.items():
        order.append(arena.core)
        local = scan.local_inputs[token, stripe]
        table = local["split_pages"]
        # Expose the whole preflighted region, including the inputs appended to the workspace.
        size = table.address.base + table.nbytes - arena.address.base
        metadata = scan.metadata(token, stripe)
        metadata[13:16] = [local[name].address.base - arena.address.base for name in ("query", "weight", "split_pages")]
        worker.copy_to(arena.address, metadata)
        worker.copy_to(local["query"].address, scan.context["query"][token].copy())
        worker.copy_to(local["weight"].address, bytearray(encode_bf16(scan.context["weight"][token])))
        visible = scan_page_slice(inputs["start"], inputs["ratio"], token, stripe)
        if visible.start < visible.stop:
            worker.copy_to(table.address + 4 * visible.start, scan.split_table[visible])
        frames.append(arena.address.tensor(shapes=(size,), dtype=DataType.UINT8))

    # Keep the actual cache reads visible to the scheduler. All stripes of a token share these two views.
    split_cache = (
        pages[field]["endpoints"][token].tensor() for token in range(len(LI_GROUPS)) for field in ("split_k", "split_s")
    )
    args = _root_arguments(frames, split_cache, order)
    return DeviceScan(args, scan.output_views(), scan.selection_fa, outputs)


@dataclass
class ScanPlan:
    inputs: dict
    mode: RetrievalMode
    device_ids: tuple
    workspace_offset: int
    arenas: dict
    local_inputs: dict
    selection_fa: dict
    split_table: np.ndarray
    sources: dict
    context: dict
    padded: int
    capacity: int
    local_k: int
    local_b: int

    def metadata(self, token, stripe):
        """Keep the scan header and the summary order identical for both placements."""
        arena = self.arenas[token, stripe]
        data = np.zeros(64, "<u8")
        data[:13] = (
            self.inputs["start"],
            self.inputs["ratio"],
            len(self.split_table),
            self.padded,
            self.local_k,
            self.local_b,
            token,
            stripe,
            0,
            self.capacity,
            arena.device_id,
            self.mode is RetrievalMode.C1,
            0,
        )
        offset = summary_offset(self.padded, self.capacity)
        data[16:31] = [self.arenas[token, s].address.base + offset for s in range(15)]
        words = 2 + 2 * (self.local_k + self.local_b)
        data.view("<u4")[PREFIX // 4 : PREFIX // 4 + 16] = np.arange(16, dtype="<u4") * words * 4
        return data

    def output_views(self):
        views = {name: {} for name in ("selected_positions", "candidate_blocks", "scan_weights", "scan_scores")}
        geometry = self.padded, self.capacity, self.local_k, self.local_b
        for (token, stripe), arena in self.arenas.items():
            owner = LI_GROUPS[token][stripe]
            views["scan_weights"][owner] = self.local_inputs[token, stripe]["weight"]
            views["scan_scores"][owner] = arena.slice(SCORES, max(16, self.padded) * 8 * 2)
            if stripe == 0:
                views["selected_positions"][owner] = arena.slice(selected_offset(*geometry), SELECTION * 4)
                if self.local_b:
                    views["candidate_blocks"][owner] = arena.slice(block_output_offset(*geometry), CAND_POOL * 4)
        return views


def _plan_scan(worker, inputs, mode, device_ids, memories, workspace_offset, owners, placement):
    ratio, start = inputs["ratio"], inputs["start"]
    blocks = _scan_blocks(start, ratio)
    padded = 1 << (max(1, (blocks + 14) // 15) - 1).bit_length()
    local_k = min(SELECTION - 1, padded * 8)
    local_b = min(CAND_POOL - 1, padded) if ratio == 1 else 0
    capacity = max(8 * padded, min(blocks * 8, 15 * local_k), min(blocks, 15 * local_b), 128)
    sp, sources, live, cache_writes = plan_cache(
        worker, inputs, memories, device_ids, owners[:8], workspace_offset, blocks
    )
    scan_writes = []
    arenas, local_inputs, selection_fa = {}, {}, {}
    fields = [("query", 2176), ("weight", 64), ("split_pages", sp.nbytes)]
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
            scan_writes.append((f"scan_workspace[{token},{stripe}]", arena))
            cursor = arena.nbytes
            local_inputs[token, stripe] = {}
            for name, extent in fields:
                endpoint = Endpoint(base + cursor, extent, child, core, device_ids[child])
                local_inputs[token, stripe][name] = endpoint
                scan_writes.append((f"{name}[{token},{stripe}]", endpoint))
                cursor = align(cursor + extent)
    host_binding.validate(memories, device_ids, live=live, writes=cache_writes + scan_writes)
    host_binding.validate(memories, device_ids, live=cache_writes, writes=scan_writes)
    return ScanPlan(
        inputs=inputs,
        mode=mode,
        device_ids=device_ids,
        workspace_offset=workspace_offset,
        arenas=arenas,
        local_inputs=local_inputs,
        selection_fa=selection_fa,
        split_table=sp,
        sources=sources,
        context=scan_context(inputs),
        padded=padded,
        capacity=capacity,
        local_k=local_k,
        local_b=local_b,
    )


def _bind_full_cache(worker, scan, global_offset):
    inputs, device_ids = scan.inputs, scan.device_ids
    workspace_offset = scan.workspace_offset
    source_owners = tuple(range(8))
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
    return outputs, pages
