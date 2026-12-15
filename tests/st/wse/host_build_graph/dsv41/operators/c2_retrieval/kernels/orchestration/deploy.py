# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original first-eight cache owners and 15-Core/token native scan deployment."""

import struct
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.c1_cache import bind_index_cache, bind_main_cache, cache_outputs
from .....common.deployment import LI_GROUPS, require_die
from .....common.exchange import native as exchange
from .....common.host_binding import encode_bf16
from .....common.index_scan_inputs import bind_scan_query, scan_context
from .....common.tensor_transfer import Endpoint
from .layout import (
    block_output_offset,
    prefix_offset,
    received_offset,
    scores_offset,
    selected_offset,
    summary_offset,
    workspace_bytes,
)

DEVICE_IDS = (0, 1, 2, 3)


def upload(worker, address, data):
    payload = data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes()
    host = worker.create_buffer(len(payload))
    try:
        host.shm.buf[:] = payload
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


@dataclass
class Deployment:
    task_args: tuple
    scan_cores: tuple
    publications: tuple
    peer_bindings: tuple
    observations: tuple
    outputs: dict
    output_addresses: dict
    ledger: tuple
    device_ids: tuple
    next_global_offset: int

    @property
    def counts(self):
        return set().union(*(plan.counts for plan in self.publications))

    def launch(self, orch, handles, config, *, dependencies=()):
        ready = tuple(
            item
            for plan in self.publications
            for item in plan.launch(orch, handles["exchange"], config, dependencies=dependencies)
        )
        tasks = []
        for blueprint, cores in zip(self.task_args, self.scan_cores, strict=True):
            task = TaskArgs()
            for i in range(blueprint.tensor_count()):
                task.add_tensor(blueprint.tensor(i), blueprint.tag(i))
            for start in range(0, len(cores), 12):
                task.add_scalar(sum(core << (5 * column) for column, core in enumerate(cores[start : start + 12])))
            if dependencies or ready:
                task.add_dep(*dependencies, *ready)
            tasks.append(task)
        return orch.submit_next_level_group(handles["scan"], tasks, config, workers=list(range(4)))

    def verify(self, worker):
        checked = {
            "local_key": 0,
            "foreign_key": 0,
            "local_scale": 0,
            "foreign_scale": 0,
        }
        for kind, endpoint, token, table, pitch in self.observations:
            host = worker.create_buffer(endpoint.nbytes)
            try:
                worker.copy_from(host, endpoint.address)
                data = bytes(host.shm.buf)
            finally:
                worker.release_buffer(host)
            source_sram, published, extent, device, core = struct.unpack_from("<QQQII", table, 32 * token)
            for pe in range(4):
                values = struct.unpack_from("<5Q4I", data, (8 * pe + token) * 56)
                if not any(values):
                    continue
                (
                    sram,
                    size,
                    relative,
                    address,
                    count,
                    source_device,
                    source_core,
                    consumer_device,
                    foreign,
                ) = values
                remote = int(device != endpoint.device_id)
                if (
                    (sram, size, source_device, source_core, consumer_device, foreign)
                    != (source_sram, extent, device, core, endpoint.device_id, remote)
                    or count != pitch
                    or relative % pitch
                    or relative + count > extent
                    or address != (published if remote else source_sram) + relative
                ):
                    raise AssertionError("scan read differs from its actual original cache-owner endpoint")
                checked[("foreign_" if remote else "local_") + kind] += 1
        if not any(checked.values()):
            raise AssertionError("scan did not execute source cache reads")
        for item in self.ledger:
            for logical, child, core, device, address, size in item["owners"]:
                placement = item["owner_placement"][logical]
                if (child, core, device) != (*placement, self.device_ids[placement[0]]):
                    raise AssertionError("read-only cache differs from its declared producer placement")
                memory = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
                if address < memory.base or size > memory.nbytes - (address - memory.base):
                    raise AssertionError("cache replica exceeds its actual original SRAM owner extent")
        return dict(
            routes=checked,
            cache_ledger=self.ledger,
            active_scan_cores_per_device=[30] * 4,
        )


def scan_geometry(start, ratio):
    blocks = ((start + 8) // ratio + 7) // 8
    padded = 1 << (max(1, (blocks + 14) // 15) - 1).bit_length()
    local_k = min(512, padded * 8)
    local_b = min(2048, padded) if ratio == 1 else 0
    capacity = max(8 * padded, min(blocks * 8, 15 * local_k), min(blocks, 15 * local_b), 128)
    return padded, capacity, local_k, local_b


def _scan_placement(inputs):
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
                placement[token, stripe] = divmod(owner, 30)
        if len({placement[token, stripe][0] for stripe in range(15)}) != 1:
            raise ValueError("the fifteen stripes of each scan token must share one Device")
    if set(placement.values()) != {(child, core) for child in range(4) for core in range(30)}:
        raise ValueError("projected Q must cover all 120 scan Cores exactly once")
    return placement


def _preflight_retrieval(inputs, memories, device_ids, workspace_offset, placement):
    """Enumerate source scan/cache bindings and private scan allocations."""
    ratio, start = inputs["ratio"], inputs["start"]
    padded, capacity, local_k, local_b = scan_geometry(start, ratio)
    live, cache_writes, internal_cache, scan_writes = [], [], [], []
    if "index_cache" in inputs:
        pages = inputs["index_cache"]
        sp, cp = pages["split_table"], pages["combined_table"]
        for name in (
            "split_k",
            "split_s",
            "combined_k",
            "split_pages",
            "combined_pages",
        ):
            if name in pages:
                live.extend(
                    (f"index_cache.{name}[{owner}]", endpoint) for owner, endpoint in pages[name]["endpoints"].items()
                )
        main = inputs["main_cache"]
        live.extend((f"main_pages[{owner}]", endpoint) for owner, endpoint in main["pages"]["endpoints"].items())
    else:
        sp, cp = inputs["history"][:2]
        data = inputs["read_only_cache"]
        fields = (
            ("split_k", 0x1000000, np.asarray(data["split_k"]).nbytes),
            ("split_s", 0x2000000, np.asarray(data["split_s"]).nbytes),
            ("combined_k", 0x2100000, np.asarray(data["combined_k"]).nbytes),
            ("main_pages", 0x3000000, np.asarray(inputs["table"]).size * 4),
            ("split_pages", 0x3001000, np.asarray(sp).size * 4),
            ("combined_pages", 0x3002000, np.asarray(cp).size * 4),
        )
        for owner in range(8):
            for name, offset, size in fields:
                endpoint = Endpoint(
                    memories[0].get_base_addr(coreid=owner) + workspace_offset + offset,
                    size,
                    0,
                    owner,
                    device_ids[0],
                )
                cache_writes.append((f"initialize_{name}[{owner}]", endpoint))
                internal_cache.append((f"readonly_{name}[{owner}]", endpoint))
    linked = "scan_q" in inputs
    rows = inputs.get("query_rows", 1)
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            child, core = placement[token, stripe]
            base = memories[child].get_base_addr(coreid=core) + workspace_offset
            size = (
                workspace_bytes(padded, capacity, local_k, local_b)
                if stripe == 0
                else received_offset(padded, capacity, local_k, local_b)
            )
            scan_writes.append(
                (
                    f"scan_workspace[{token},{stripe}]",
                    Endpoint(base, size, child, core, device_ids[child]),
                )
            )
            cursor = size
            if linked:
                bind_scan_query(inputs["scan_q"][token, stripe], rows)
                for name, minimum in (("scan_q", rows * 2176), ("scan_weights", 64)):
                    source = inputs[name][token, stripe]
                    if (
                        not isinstance(source, Endpoint)
                        or (source.child, source.core, source.device_id) != (child, core, device_ids[child])
                        or source.nbytes < minimum
                    ):
                        raise ValueError("scan query/weight differs from complete actual source-owned Core SRAM")
                    live.append((f"{name}[{token},{stripe}]", source))
            else:
                for name, extent in (("query", 2176), ("weight", 64)):
                    scan_writes.append(
                        (
                            f"{name}[{token},{stripe}]",
                            Endpoint(base + cursor, extent, child, core, device_ids[child]),
                        )
                    )
                    cursor = (cursor + extent + 511) // 512 * 512
            for name, extent in (
                ("split_pages", np.asarray(sp).size * 4),
                ("combined_pages", np.asarray(cp).size * 4),
            ):
                scan_writes.append(
                    (
                        f"{name}[{token},{stripe}]",
                        Endpoint(base + cursor, extent, child, core, device_ids[child]),
                    )
                )
                cursor = (cursor + extent + 511) // 512 * 512
    host_binding.validate(memories, device_ids, live=live, writes=cache_writes + scan_writes)
    host_binding.validate(memories, device_ids, live=internal_cache, writes=scan_writes)


def deploy(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):  # noqa: PLR0912,PLR0915
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    ratio, start = inputs["ratio"], inputs["start"]
    if ratio not in (1, 2) or type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("LI expects a valid eight-token decode batch in the 128K context")
    placement = _scan_placement(inputs)
    _preflight_retrieval(inputs, memories, device_ids, workspace_offset, placement)
    source_owners = tuple(range(8))
    source_placement = {rank: (0, rank) for rank in source_owners}
    if "index_cache" in inputs:
        main, pages = inputs["main_cache"], inputs["index_cache"]
    else:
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
    padded, capacity, local_k, local_b = scan_geometry(start, ratio)
    words = 2 + 2 * (local_k + local_b)
    sp, cp = pages["split_table"], pages["combined_table"]
    linked = "scan_q" in inputs
    context = None if linked else scan_context(inputs)
    arenas = {}
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            child, core = placement[token, stripe]
            size = (
                workspace_bytes(padded, capacity, local_k, local_b)
                if stripe == 0
                else received_offset(padded, capacity, local_k, local_b)
            )
            arenas[token, stripe] = Endpoint(
                memories[child].get_base_addr(coreid=core) + workspace_offset,
                size,
                child,
                core,
                device_ids[child],
            )
    ledger = []
    for name in ("split_k", "split_s", "combined_k"):
        binding = pages[name]
        if tuple(binding["owners"]) != source_owners:
            raise ValueError("read-only index cache must retain ordered logical source owners0..7")
        entries = []
        for logical in source_owners:
            e = binding["endpoints"][logical]
            if e.nbytes != int(np.prod(binding["shape"])) or binding["nbytes"] != e.nbytes:
                raise ValueError("cache endpoint must retain the original full replica extent")
            child, core = binding["owner_placement"][logical]
            if (e.child, e.core, e.device_id) != (child, core, device_ids[child]):
                raise ValueError("read-only index cache differs from its declared producer Endpoint")
            entries.append((logical, e.child, e.core, e.device_id, e.address.base, e.nbytes))
        ledger.append(
            dict(
                field=name,
                shape=list(binding["shape"]),
                owners=tuple(entries),
                owner_placement=dict(binding["owner_placement"]),
            )
        )
    peer_bindings = []
    publications = []
    for name in ("split_k", "split_s"):
        sources = tuple(pages[name]["endpoints"][rank] for rank in source_owners)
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
    observations = []
    task_args = []
    scan_cores = []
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
                cursor = arena.nbytes

                def alloc(data, dtype, shape=None):
                    nonlocal cursor
                    payload = data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes()
                    address = arena.address + cursor
                    cursor = (cursor + len(payload) + 511) // 512 * 512
                    upload(worker, address, payload)
                    shape = (len(payload),) if shape is None else shape
                    return address.tensor(shapes=shape, dtype=dtype), Endpoint(
                        address, len(payload), child, arena.core, device_ids[child]
                    )

                query_stride = 0
                if linked:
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
                    addresses["scan_weights"][LI_GROUPS[token][stripe]] = weight_endpoint
                split_pages, _ = alloc(np.asarray(sp, "<u4"), DataType.UINT32, (len(sp),))
                combined_pages, _ = alloc(np.asarray(cp, "<u4"), DataType.UINT32, (len(cp),))
                metadata = np.zeros(64, "<u8")
                metadata[:11] = (
                    start,
                    ratio,
                    len(cp),
                    padded,
                    local_k,
                    local_b,
                    token,
                    stripe,
                    query_stride,
                    capacity,
                    device_ids[child],
                )
                metadata[16:31] = [arenas[token, s].address.base + summary_offset(padded, capacity) for s in range(15)]
                upload(worker, arena.address, metadata)
                upload(
                    worker,
                    arena.address + prefix_offset(padded, capacity, local_k, local_b),
                    np.arange(16, dtype="<u4") * words * 4,
                )
                observed = []
                for kind, peers, pitch in zip(("key", "scale"), peer_bindings, (512, 32), strict=True):
                    address = memories[child].get_base_addr(memory="global") + global_offset
                    global_offset += 8 * 4 * 56
                    upload(worker, address, bytes(8 * 4 * 56))
                    endpoint = Endpoint(address, 8 * 4 * 56, child, arena.core, device_ids[child])
                    observations.append((kind, endpoint, token, peers.payloads[child], pitch))
                    observed.append(endpoint.tensor())
                values = (
                    arena.tensor(),
                    query,
                    weight,
                    split_pages,
                    combined_pages,
                    *observed,
                )
                for i, value in enumerate(values):
                    task.add_tensor(
                        value,
                        TensorArgType.INOUT if i in (0, 5, 6) else TensorArgType.INPUT,
                    )
                owner = LI_GROUPS[token][stripe]
                addresses["scan_scores"][owner] = arena.slice(scores_offset(padded), max(16, padded) * 8 * 2)
                if stripe == 0:
                    addresses["selected_positions"][owner] = arena.slice(
                        selected_offset(padded, capacity, local_k, local_b), 513 * 4
                    )
                    if local_b:
                        addresses["candidate_blocks"][owner] = arena.slice(
                            block_output_offset(padded, capacity, local_k, local_b),
                            2049 * 4,
                        )
        for value in (
            peer_bindings[0].endpoints[child],
            peer_bindings[1].endpoints[child],
            peer_bindings[0].transport[child],
            peer_bindings[1].transport[child],
        ):
            task.add_tensor(value, TensorArgType.INPUT)
        task_args.append(task)
        scan_cores.append(tuple(cores))
    for name, binding in addresses.items():
        if binding and (name != "scan_scores" or inputs.get("observe_scores")):
            outputs[name] = {owner: e.tensor() for owner, e in binding.items()}
    return Deployment(
        tuple(task_args),
        tuple(scan_cores),
        tuple(publications),
        tuple(peer_bindings),
        tuple(observations),
        outputs,
        addresses,
        tuple(ledger),
        device_ids,
        global_offset,
    )


prepare_standalone = deploy
bind_resident = deploy
