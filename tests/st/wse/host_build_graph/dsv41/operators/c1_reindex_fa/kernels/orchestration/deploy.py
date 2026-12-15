# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source fetch scopes and native public sparse-attention composition."""

import struct
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.deployment import LI_GROUPS, coordinate, require_die
from .....common.exchange import native as exchange
from .....common.index_scan_inputs import CAND_POOL, SELECTION, bind_id_rows, bind_scan_query
from .....common.sparse_attn.fetch import Deployment, fetch_attention
from .....common.tensor_transfer import Endpoint
from ....sparse_attn.kernels.orchestration.deploy import upload
from .layout import (
    align,
    prefix_offset,
    received_offset,
    scores_offset,
    selected_offset,
    summary_offset,
    workspace_bytes,
)

DEVICE_IDS = (0, 1, 2, 3)


@dataclass
class ReindexDeployment:
    scan_args: tuple
    cand_pool: dict
    cache_publication: object
    cache_peers: object
    observations: tuple
    selected: dict
    scan_scores: dict
    fetch: Deployment
    device_ids: tuple
    selection_fa: dict
    next_global_offset: int

    @property
    def outputs(self):
        return dict(
            selected_positions={owner: e.tensor() for owner, e in self.selected.items()},
            attention=self.fetch.outputs,
            selection_fa=self.selection_fa,
        )

    @property
    def output_addresses(self):
        return self.fetch.output_addresses

    @property
    def counts(self):
        return self.cache_publication.counts

    def launch(self, orch, handles, config, *, dependencies=()):
        published = self.cache_publication.launch(orch, handles["exchange"], config, dependencies=dependencies)
        tasks = []
        for blueprint in self.scan_args:
            task = TaskArgs()
            for i in range(blueprint.tensor_count()):
                task.add_tensor(blueprint.tensor(i), blueprint.tag(i))
            if published or dependencies:
                task.add_dep(*dependencies, *published)
            tasks.append(task)
        selected = orch.submit_next_level_group(handles["scan"], tasks, config, workers=list(range(4)))
        return self.fetch.launch(orch, handles, config, dependencies=(selected,))

    def verify(self, worker):
        checked = []
        for endpoint, token, table in self.observations:
            host = worker.create_buffer(endpoint.nbytes)
            try:
                worker.copy_from(host, endpoint.address)
                data = bytes(host.shm.buf)
            finally:
                worker.release_buffer(host)
            source_sram, published, extent, device, core = struct.unpack_from("<QQQII", table, 32 * token)
            for pe in range(4):
                observed = struct.unpack_from("<5Q4I", data, (8 * pe + token) * 56)
                if not any(observed):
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
                ) = observed
                remote = int(device != endpoint.device_id)
                if (
                    (sram, size, source_device, source_core, consumer_device, foreign)
                    != (source_sram, extent, device, core, endpoint.device_id, remote)
                    or count != 544
                    or relative % 544
                    or relative + count > extent
                    or address != (published if remote else source_sram) + relative
                ):
                    raise AssertionError("indexed history read did not use its actual bounded source endpoint")
                checked.append(remote)
        for token, group in enumerate(LI_GROUPS):
            child = token // 2
            for stripe, owner in enumerate(group):
                bound = self.scan_args[child].tensor(8 * (15 * (token % 2) + stripe) + 4)
                if bound != self.cand_pool[owner].tensor(shapes=(1, CAND_POOL), dtype=DataType.INT32):
                    raise AssertionError("Scan must consume its own complete candidate header")
        if not checked:
            raise AssertionError("no dynamic indexed history routes executed")
        return dict(
            candidates=len(self.cand_pool),
            fetch=self.fetch.verify(worker),
            indexed_local=sum(not v for v in checked),
            indexed_foreign=sum(checked),
            active_scan_cores_per_device=[30] * 4,
        )


def _scan_sources(inputs, token, stripe, arena):
    for name in ("scan_q", "scan_weights"):
        source = inputs[name][token, stripe]
        if not isinstance(source, Endpoint) or (source.child, source.core, source.device_id) != (
            arena.child,
            arena.core,
            arena.device_id,
        ):
            raise ValueError("scan must consume each Q and weight on its own Core")
        if name == "scan_q":
            bind_scan_query(source, inputs.get("query_rows", 1))
        elif source.nbytes != 64:
            raise ValueError("scan weights require one BF16 [1,32] row")
        yield f"{name}[{token},{stripe}]", source


def _preflight_reindex(inputs, memories, device_ids, workspace_offset, arenas):  # noqa: PLR0912
    """Describe Scan reads and writes for the joint Scan and Fetch preflight."""
    live, source_writes, internal, scan_writes = [], [], [], []
    combined = inputs.get("combined_sources")
    if combined is not None and (
        len(combined) != 8
        or any(not isinstance(source, Endpoint) for source in combined)
        or len({source.nbytes for source in combined}) != 1
        or any((source.child, source.core) != (0, rank) for rank, source in enumerate(combined))
    ):
        raise ValueError("combined history requires eight equally sized actual SRAM Endpoints")
    if combined is None and isinstance(inputs["combined"], list) and len(inputs["combined"]) != 8:
        raise ValueError("expected eight pinned K cache owners")
    for token in range(8):
        if combined is not None:
            live.append((f"combined_source[{token}]", combined[token]))
        else:
            values = inputs["combined"]
            payload = np.asarray(values[token] if isinstance(values, list) else values)
            if payload.dtype != np.uint8 or payload.size % 544:
                raise ValueError("combined K must contain complete byte records")
            size = payload.nbytes
            address = memories[0].get_base_addr(coreid=token) + workspace_offset + 0x1000000
            endpoint = Endpoint(address, size, 0, token, device_ids[0])
            source_writes.append((f"initialize_combined[{token}]", endpoint))
            internal.append((f"combined[{token}]", endpoint))
    candidates = inputs.get("cand_pool")
    if candidates is not None and set(candidates) != set(range(120)):
        raise ValueError("cand_pool requires all 120 original local SRAM headers")
    linked = "scan_q" in inputs
    if not linked:
        query, weight = np.asarray(inputs["query"]), np.asarray(inputs["weight"])
        if query.size != 8 * 2176 or query.dtype != np.uint8:
            raise ValueError("Reindex requires eight 2176-byte scan queries")
        if weight.size != 8 * 32 or weight.dtype.kind != "f":
            raise ValueError("Reindex requires 32 floating weights per query")
    table = np.asarray(inputs["combined_pages"])
    sizes = {endpoint.nbytes for endpoint in combined} if combined is not None else {e.nbytes for _, e in internal}
    if (
        len(sizes) != 1
        or table.ndim != 1
        or not table.size
        or table.dtype.kind not in "ui"
        or np.any(table < 0)
        or np.any(table >= table.size)
        or next(iter(sizes)) < (int(table.max()) + 1) * 16 * 544
    ):
        raise ValueError("combined page table must address complete pages on every history owner")
    table_bytes = table.size * 4
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            arena = arenas[token, stripe]
            if candidates is not None:
                endpoint = candidates[owner]
                if (
                    not isinstance(endpoint, Endpoint)
                    or endpoint.nbytes != CAND_POOL * 4
                    or (endpoint.child, endpoint.core) != (arena.child, arena.core)
                ):
                    raise ValueError("each Scan must consume a complete cand_pool header on its own Core")
                live.append((f"cand_pool[{owner}]", endpoint))
            scan_writes.append((f"scan_workspace[{token},{stripe}]", arena))
            cursor = arena.nbytes
            if not linked:
                for name, extent in (("query", 2176), ("weight", 64)):
                    scan_writes.append(
                        (
                            f"{name}[{token},{stripe}]",
                            Endpoint(
                                arena.address + cursor,
                                extent,
                                arena.child,
                                arena.core,
                                arena.device_id,
                            ),
                        )
                    )
                    cursor += (extent + 63) // 64 * 64
            else:
                live.extend(_scan_sources(inputs, token, stripe, arena))
            fields = [("combined_pages", table_bytes)]
            if candidates is None:
                fields.append(("cand_pool", CAND_POOL * 4))
            for name, extent in fields:
                scan_writes.append(
                    (
                        f"{name}[{token},{stripe}]",
                        Endpoint(
                            arena.address + cursor,
                            extent,
                            arena.child,
                            arena.core,
                            arena.device_id,
                        ),
                    )
                )
                cursor += (extent + 63) // 64 * 64
    host_binding.validate(memories, device_ids, live=live, writes=source_writes + scan_writes)
    host_binding.validate(memories, device_ids, live=internal, writes=scan_writes)
    return live + internal, scan_writes + source_writes


def deploy(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):  # noqa: PLR0912, PLR0915
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    ratio, start = inputs["ratio"], inputs["start"]
    if ratio not in (1, 2) or not 0 <= start <= 131072 - 8:
        raise ValueError("LI expects a valid eight-token decode batch in the 128K context")
    blocks = min(((start + 8) // ratio + 7) // 8, 2048)
    padded = 1 << (max(1, (blocks + 14) // 15) - 1).bit_length()
    local_k = min(512, padded * 8)
    words = 1 + 2 * local_k
    size = workspace_bytes(padded, local_k)
    arenas, selection = {}, {}
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            child, row, col = coordinate(owner)
            core = 6 * row + col
            length = size if stripe == 0 else received_offset(padded, local_k)
            arenas[token, stripe] = Endpoint(
                memories[child].get_base_addr(coreid=core) + workspace_offset + 0x400000,
                length + (align(SELECTION * 4) if stripe < 10 else 0),
                child,
                core,
                device_ids[child],
            )
            if stripe < 10:
                selection[token, stripe // 5, stripe % 5] = arenas[token, stripe].slice(length, SELECTION * 4)
    live, writes = _preflight_reindex(inputs, memories, device_ids, workspace_offset, arenas)
    source = inputs.get("cand_pool")
    if source is None:
        headers = bind_id_rows("cand_pool", CAND_POOL, inputs["blocks"], 3)
        for token, group in enumerate(LI_GROUPS):
            row = headers[group[0]][0]
            ids = row[1 : 1 + int(row[0])]
            if np.any(ids // 16 >= len(inputs["combined_pages"])):
                raise ValueError("candidate block exceeds combined page table")
            if np.any(ids >= ((start + token + 1) // ratio + 7) // 8):
                raise ValueError("candidate block exceeds visible history")
    fetch = fetch_attention(
        worker,
        inputs,
        selection,
        device_ids=device_ids,
        workspace_offset=workspace_offset,
        global_offset=global_offset,
        extra_live=live,
        extra_writes=writes,
    )
    global_offset = fetch.next_global_offset
    combined = inputs.get("combined_sources")
    if combined is None:
        values = inputs["combined"]
        combined = []
        for token in range(8):
            data = np.asarray(values[token] if isinstance(values, list) else values, "u1").reshape(-1, 544)
            address = memories[0].get_base_addr(coreid=token) + workspace_offset + 0x1000000
            upload(worker, address, data)
            combined.append(Endpoint(address, data.nbytes, 0, token, device_ids[0]))
    combined = tuple(combined)
    selected_indices = [token for token, e in enumerate(combined) if e.device_id != device_ids[token // 2]]
    # The source combined-owner address view has no cross-Device synchronization.
    peers, publication = exchange.prepare_publication(
        worker,
        combined,
        memories,
        consumer_devices=device_ids,
        global_offset=global_offset,
        device_ids=device_ids,
        source_indices=selected_indices or None,
    )
    global_offset = publication.next_global_offset
    table = np.asarray(inputs["combined_pages"], "<u4").ravel()
    linked = "scan_q" in inputs
    rows = inputs.get("query_rows", 1)
    tasks = []
    cand_pool = {}
    observations = []
    selected = {}
    scan_scores = {}
    for child in range(4):
        task = TaskArgs()
        for token in range(2 * child, 2 * child + 2):
            for stripe in range(15):
                arena = arenas[token, stripe]
                cursor = arena.nbytes

                def alloc(data, dtype):
                    nonlocal cursor
                    data = np.ascontiguousarray(data)
                    address = arena.address + cursor
                    cursor += (data.nbytes + 63) // 64 * 64
                    upload(worker, address, data)
                    return address.tensor(shapes=data.shape, dtype=dtype), Endpoint(
                        address, data.nbytes, child, arena.core, device_ids[child]
                    )

                metadata = np.zeros(32, "<u8")
                metadata[:8] = (
                    start,
                    ratio,
                    padded,
                    local_k,
                    len(table),
                    token,
                    stripe,
                    device_ids[child],
                )
                metadata[8:23] = [arenas[token, s].address.base + summary_offset(padded) for s in range(15)]
                if linked:
                    metadata[23] = bind_scan_query(inputs["scan_q"][token, stripe], rows)
                upload(worker, arena.address, metadata)
                prefix = np.arange(16, dtype="<u4") * words * 4
                upload(worker, arena.address + prefix_offset(padded, local_k), prefix)
                if not linked:
                    query, _ = alloc(
                        np.asarray(inputs["query"], "u1").reshape(8, 2176)[token],
                        DataType.UINT8,
                    )
                    weight, _ = alloc(
                        np.frombuffer(
                            host_binding.encode_bf16(np.asarray(inputs["weight"], "<f4").reshape(8, 32)[token]), "<u2"
                        ),
                        DataType.BFLOAT16,
                    )
                else:
                    query = inputs["scan_q"][token, stripe].tensor(shapes=(rows, 2176), dtype=DataType.UINT8)
                    weight = inputs["scan_weights"][token, stripe].tensor(shapes=(1, 32), dtype=DataType.BFLOAT16)
                pages, _ = alloc(table, DataType.UINT32)
                owner = LI_GROUPS[token][stripe]
                if source is None:
                    candidates, cand_pool[owner] = alloc(headers[owner], DataType.INT32)
                else:
                    cand_pool[owner] = source[owner]
                    candidates = source[owner].tensor(shapes=(1, CAND_POOL), dtype=DataType.INT32)
                obsaddress = memories[child].get_base_addr(memory="global") + global_offset
                global_offset += 8 * 4 * 56
                upload(worker, obsaddress, np.zeros(8 * 4 * 56, "u1"))
                observation = Endpoint(obsaddress, 8 * 4 * 56, child, arena.core, device_ids[child])
                observations.append((observation, token, peers.payloads[child]))
                transport = peers.transport[child] if peers.transport[child] is not None else peers.endpoints[child]
                values = (
                    arena.tensor(),
                    query,
                    weight,
                    pages,
                    candidates,
                    peers.endpoints[child],
                    transport,
                    observation.tensor(),
                )
                for i, value in enumerate(values):
                    task.add_tensor(
                        value,
                        TensorArgType.INOUT if i in (0, 7) else TensorArgType.INPUT,
                    )
                scan_scores[owner] = arena.slice(scores_offset(padded), padded * 8 * 4)
                if stripe == 0:
                    selected[owner] = arena.slice(selected_offset(padded, local_k), 513 * 4)
        tasks.append(task)
    return ReindexDeployment(
        tuple(tasks),
        cand_pool,
        publication,
        peers,
        tuple(observations),
        selected,
        scan_scores,
        fetch,
        device_ids,
        selection,
        global_offset,
    )


bind_resident = deploy
