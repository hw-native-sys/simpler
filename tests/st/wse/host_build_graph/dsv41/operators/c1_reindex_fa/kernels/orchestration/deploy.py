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
from .....common.tensor_transfer import Endpoint
from ....sparse_attn.kernels.orchestration.deploy import bind_chained, placement, upload
from ....sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES
from .layout import (
    prefix_offset,
    received_offset,
    scores_offset,
    selected_offset,
    summary_offset,
    workspace_bytes,
)

DEVICE_IDS = (0, 1, 2, 3)
FIELDS = (
    "role",
    "selection",
    "visible",
    "slots",
    "records",
    "lengths",
    "pages",
    "pool",
)


@dataclass
class Deployment:
    fetch_args: tuple
    attention: object
    selection: object
    device_ids: tuple
    endpoints: dict
    next_global_offset: int

    @property
    def outputs(self):
        return self.attention.outputs

    @property
    def output_addresses(self):
        return self.attention.output_addresses

    def launch(self, orch, handles, config, *, dependencies=()):
        ready = (
            self.selection.launch(orch, handles["exchange"], config, dependencies=dependencies)
            if self.selection
            else dependencies
        )
        tasks = []
        for blueprint in self.fetch_args:
            task = TaskArgs()
            for i in range(blueprint.tensor_count()):
                task.add_tensor(blueprint.tensor(i), blueprint.tag(i))
            for i in range(blueprint.scalar_count()):
                task.add_scalar(blueprint.scalar(i))
            if ready:
                task.add_dep(*ready)
            tasks.append(task)
        fetched = orch.submit_next_level_group(handles["fetch"], tasks, config, workers=list(range(4)))
        return self.attention.launch(orch, handles["attention"], config, dependencies=(fetched,))

    def verify(self, worker):
        routes = self.selection.verify(worker) if self.selection else None
        per_device = [0] * 4
        for key, fields in self.endpoints.items():
            token, half, lane = key
            child = self.device_ids.index(placement(*key, self.device_ids)[0])
            core = placement(*key, self.device_ids)[1]
            window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            for name, endpoint in fields.items():
                if name == "pool":
                    continue
                if not isinstance(endpoint, Endpoint):
                    continue
                if (
                    endpoint.child != child
                    or endpoint.core != core
                    or endpoint.address.base < window.base
                    or endpoint.address.base + endpoint.nbytes > window.base + window.nbytes
                ):
                    raise AssertionError(f"{key} {name} is not on its declared Core")
            per_device[child] += 1
        if per_device != [20] * 4:
            raise AssertionError("source fetch/FA pool does not cover all four Devices")
        return dict(active_cores_per_device=per_device, selection_routes=routes)


def _preflight_fetch(  # noqa: PLR0912
    inputs,
    memories,
    device_ids,
    workspace_offset,
    *,
    extra_live=(),
    extra_writes=(),
    selection_is_internal=False,
):  # noqa: PLR0912
    """Declare source fetch inputs and private fields for the whole FA pool."""
    live, writes = list(extra_live), list(extra_writes)
    linked = inputs.get("cache_bindings")
    selection_sources = inputs.get("selection_sources")
    selection_fa = inputs.get("selection_fa")
    if selection_sources is not None and not selection_is_internal:
        if len(selection_sources) != 8 or any(
            not isinstance(endpoint, Endpoint) or endpoint.nbytes < 513 * 4 for endpoint in selection_sources
        ):
            raise ValueError("selection requires eight complete original token-root Endpoints")
        live.extend((f"selection_source[{rank}]", endpoint) for rank, endpoint in enumerate(selection_sources))
    table = np.asarray(inputs["table"], "<u4").ravel() if "page_bindings" not in inputs else None
    for token in range(8):
        child = token // 2
        for half in range(2):
            for lane in range(5):
                key = token, half, lane
                _, core = placement(*key, device_ids)
                base = memories[child].get_base_addr(coreid=core) + workspace_offset
                writes.append(
                    (
                        f"attention_workspace{key}",
                        Endpoint(base, WORKSPACE_BYTES, child, core, device_ids[child]),
                    )
                )
                if linked is not None:
                    for name, size in (
                        (
                            "query",
                            (32 if linked[key].get("query_compact", True) else 128) * 512 * 2,
                        ),
                        ("window", 256 * 544),
                    ):
                        source = linked[key][name]
                        if (
                            not isinstance(source, Endpoint)
                            or (source.child, source.core, source.device_id) != (child, core, device_ids[child])
                            or source.nbytes < size
                        ):
                            raise ValueError(
                                "resident query/window must retain their original complete per-Core inputs"
                            )
                        live.append((f"{name}{key}", source))
                cursor = WORKSPACE_BYTES
                fields = []
                if linked is None:
                    fields.extend(
                        (
                            ("query", 32 * 512 * 2),
                            ("window", np.asarray(inputs["window"], "u1").nbytes),
                        )
                    )
                fields.extend(
                    (
                        ("sink", 128),
                        ("role", 8),
                        ("selection", 513 * 4),
                        ("visible", np.asarray(inputs["visible"], "<i4")[token].nbytes),
                        ("slots", 128 * 4),
                        ("records", 128 * 320),
                        ("lengths", 8),
                    )
                )
                if table is not None:
                    fields.append(("pages", table.nbytes))
                else:
                    source = inputs["page_bindings"][key]
                    if not isinstance(source, Endpoint) or source.nbytes < inputs["page_count"] * 4:
                        raise ValueError("resident page table does not cover its declared page count")
                    live.append((f"pages{key}", source))
                for name, size in fields:
                    destination = Endpoint(base + cursor, size, child, core, device_ids[child])
                    cursor += (size + 63) // 64 * 64
                    if name == "selection":
                        if selection_fa is not None:
                            source = selection_fa[key]
                            if not isinstance(source, Endpoint) or source.nbytes < 513 * 4:
                                raise ValueError("resident FA selection requires a complete original header")
                            live.append((f"selection_fa{key}", source))
                            continue
                        if selection_sources is not None and host_binding.same_span(
                            selection_sources[token], destination
                        ):
                            continue
                    writes.append((f"fetch_{name}{key}", destination))
        if selection_sources is None and selection_fa is None and not selection_is_internal:
            _, core = placement(token, 0, 0, device_ids)
            address = memories[child].get_base_addr(coreid=core) + workspace_offset + WORKSPACE_BYTES + 0x80000
            writes.append(
                (
                    f"selection_header[{token}]",
                    Endpoint(address, 513 * 4, child, core, device_ids[child]),
                )
            )
    host_binding.validate(memories, device_ids, live=live, writes=writes)


def fetch_selected(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):  # noqa: PLR0912, PLR0915
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    _preflight_fetch(inputs, memories, device_ids, workspace_offset)
    linked = inputs.get("cache_bindings")
    table = np.asarray(inputs["table"], "<u4").ravel() if "page_bindings" not in inputs else None
    pool = inputs.get("pool_binding")
    if pool is None:
        raw_pool = np.asarray(inputs["pool"], "u1")
        address = memories[0].get_base_addr(memory="global") + global_offset
        upload(worker, address, raw_pool)
        pool_slots = len(raw_pool)
        pool_offset = global_offset
        global_offset += (raw_pool.nbytes + 63) // 64 * 64
    else:
        pool_slots = inputs["pool_slots"]
        pool_offset = None
    source = inputs.get("selection_sources")
    selection_fa = inputs.get("selection_fa")
    if source is None and selection_fa is None:
        if "roots" in inputs or "selection_offset" in inputs:
            raise ValueError("resident selection requires eight actual selection_sources Endpoints")
        headers = np.full((8, 513), -1, "<i4")
        for row, ids in zip(headers, inputs["ids"], strict=True):
            ids = np.asarray(ids, "<i4")
            if len(ids) > 512 or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
                raise ValueError("invalid selected compressed positions")
            row[0] = len(ids)
            row[1 : 1 + len(ids)] = ids
        source = []
        for token, row in enumerate(headers):
            child = token // 2
            _, core = placement(token, 0, 0, device_ids)
            address = memories[child].get_base_addr(coreid=core) + workspace_offset + WORKSPACE_BYTES + 0x80000
            upload(worker, address, row)
            source.append(Endpoint(address, row.nbytes, child, core, device_ids[child]))
    if source is not None:
        source = tuple(source)
        if len(source) != 8 or any(e.nbytes < 513 * 4 for e in source):
            raise ValueError("selection requires eight complete source headers")
        source = tuple(e.slice(0, 513 * 4) for e in source)
    receivers = []
    bindings, workspaces, endpoints = {}, {}, {}
    fetch_args = []
    for child in range(4):
        task = TaskArgs()
        for token in range(2 * child, 2 * child + 2):
            for half in range(2):
                for lane in range(5):
                    key = token, half, lane
                    _, core = placement(*key, device_ids)
                    base = memories[child].get_base_addr(coreid=core) + workspace_offset
                    workspaces[key] = base
                    cursor = WORKSPACE_BYTES
                    fields = {}

                    def alloc(name, data, dtype, shape=None):
                        nonlocal cursor
                        data = np.ascontiguousarray(data)
                        address = base + cursor
                        cursor += (data.nbytes + 63) // 64 * 64
                        destination = Endpoint(address, data.nbytes, child, core, device_ids[child])
                        preserve_selection = name == "selection" and (
                            selection_fa is not None
                            or (source is not None and host_binding.same_span(source[token], destination))
                        )
                        if not preserve_selection:
                            upload(worker, address, data)
                        fields[name] = destination
                        return address.tensor(shapes=data.shape if shape is None else shape, dtype=dtype)

                    if linked is None:
                        query = alloc(
                            "query",
                            np.asarray(inputs["q"], "<u2")[token, 32 * half : 32 * (half + 1)],
                            DataType.BFLOAT16,
                        )
                        window = alloc("window", np.asarray(inputs["window"], "u1"), DataType.UINT8)
                        compact = True
                    else:
                        native = linked[key]
                        query = native["query"]
                        window = native["window"]
                        for endpoint in (query, window):
                            if not isinstance(endpoint, Endpoint):
                                raise ValueError("resident query/window require actual producer Endpoints")
                            if (endpoint.child, endpoint.core, endpoint.device_id) != (
                                child,
                                core,
                                device_ids[child],
                            ):
                                raise ValueError("resident source must follow the original per-Core FA input placement")
                        if isinstance(query, Endpoint):
                            fields["query"] = query
                            query = query.tensor(
                                shapes=(32, 512) if native.get("query_compact", True) else (128, 512),
                                dtype=DataType.BFLOAT16,
                            )
                        if isinstance(window, Endpoint):
                            fields["window"] = window
                            window = window.tensor(shapes=(256, 544), dtype=DataType.UINT8)
                        compact = native.get("query_compact", True)
                    sink = alloc(
                        "sink",
                        np.asarray(inputs["sink"], "<f4")[32 * half : 32 * (half + 1)],
                        DataType.FLOAT32,
                    )
                    role = alloc("role", np.array([token, lane], "<u4"), DataType.UINT32)
                    selection = alloc("selection", np.zeros(513, "<i4"), DataType.INT32)
                    if selection_fa is not None:
                        endpoint = selection_fa[key]
                        fields["selection"] = endpoint
                        selection = endpoint.tensor(shapes=(513,), dtype=DataType.INT32)
                    else:
                        destination = fields["selection"]
                        receivers.append((token, destination, destination, ((token, 0, 0, 513 * 4),)))
                    visible = alloc(
                        "visible",
                        np.asarray(inputs["visible"], "<i4")[token],
                        DataType.INT32,
                    )
                    slots = alloc("slots", np.zeros(128, "<i4"), DataType.INT32)
                    records = alloc("records", np.zeros((128, 320), "u1"), DataType.UINT8)
                    lengths = alloc("lengths", np.zeros(2, "<u4"), DataType.UINT32)
                    if table is None:
                        endpoint = inputs["page_bindings"][key]
                        fields["pages"] = endpoint
                        pages = endpoint.tensor(shapes=(inputs["page_count"],), dtype=DataType.UINT32)
                    else:
                        pages = alloc("pages", table, DataType.UINT32)
                    pool_tensor = (
                        (memories[child].get_base_addr(memory="global") + pool_offset).tensor(
                            shapes=(pool_slots, 320), dtype=DataType.UINT8
                        )
                        if pool_offset is not None
                        else pool[child]
                    )
                    native_fields = dict(
                        zip(
                            FIELDS,
                            (
                                role,
                                selection,
                                visible,
                                slots,
                                records,
                                lengths,
                                pages,
                                pool_tensor,
                            ),
                            strict=True,
                        )
                    )
                    for name in FIELDS:
                        task.add_tensor(
                            native_fields[name],
                            TensorArgType.INOUT if name in ("slots", "records", "lengths") else TensorArgType.INPUT,
                        )
                    bindings[key] = dict(
                        query=query,
                        query_compact=compact,
                        chained=True,
                        window=window,
                        sink=sink,
                        visible=visible,
                        records=records,
                        lengths=lengths,
                    )
                    endpoints[key] = fields
        task.add_scalar(len(table) if table is not None else inputs["page_count"])
        task.add_scalar(pool_slots)
        fetch_args.append(task)
    plan = None
    if selection_fa is None:
        plan = exchange.prepare(
            worker,
            [dict(kind="segments", sources=source, receivers=receivers)],
            memories,
            device_ids=device_ids,
            global_offset=global_offset,
            local_barriers=True,
        )
        global_offset = plan.next_global_offset
    attention = bind_chained(worker, bindings, workspaces=workspaces, device_ids=device_ids, online=False)
    return Deployment(tuple(fetch_args), attention, plan, device_ids, endpoints, global_offset)


@dataclass
class ReindexDeployment:
    scan_args: tuple
    candidate_exchange: object
    cache_publication: object
    cache_peers: object
    observations: tuple
    selected: dict
    scan_scores: dict
    fetch: Deployment
    device_ids: tuple
    publish_selection_fa: bool = False

    @property
    def next_global_offset(self):
        return self.fetch.next_global_offset

    @property
    def outputs(self):
        outputs = dict(
            selected_positions={owner: e.tensor() for owner, e in self.selected.items()},
            attention=self.fetch.outputs,
        )
        if self.publish_selection_fa:
            outputs["selection_fa"] = {key: fields["selection"] for key, fields in self.fetch.endpoints.items()}
        return outputs

    @property
    def output_addresses(self):
        return self.fetch.output_addresses

    @property
    def counts(self):
        return self.candidate_exchange.counts | self.cache_publication.counts | self.fetch.selection.counts

    def launch(self, orch, handles, config, *, dependencies=()):
        candidates = self.candidate_exchange.launch(orch, handles["exchange"], config, dependencies=dependencies)
        published = self.cache_publication.launch(orch, handles["exchange"], config, dependencies=dependencies)
        tasks = []
        for blueprint in self.scan_args:
            task = TaskArgs()
            for i in range(blueprint.tensor_count()):
                task.add_tensor(blueprint.tensor(i), blueprint.tag(i))
            if candidates or published or dependencies:
                task.add_dep(*dependencies, *candidates, *published)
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
        if not checked:
            raise AssertionError("no dynamic indexed history routes executed")
        return dict(
            candidates=self.candidate_exchange.verify(worker),
            fetch=self.fetch.verify(worker),
            indexed_local=sum(not v for v in checked),
            indexed_foreign=sum(checked),
            active_scan_cores_per_device=[30] * 4,
        )


def _preflight_reindex(inputs, memories, device_ids, workspace_offset, arenas):
    """Check both source scan and fetch stages before either uploads metadata."""
    live, source_writes, internal, scan_writes = [], [], [], []
    combined = inputs.get("combined_sources")
    if combined is not None and (
        len(combined) != 8
        or any(not isinstance(source, Endpoint) for source in combined)
        or len({source.nbytes for source in combined}) != 1
    ):
        raise ValueError("combined history requires eight equally sized actual SRAM Endpoints")
    for token in range(8):
        if combined is not None:
            live.append((f"combined_source[{token}]", combined[token]))
        else:
            values = inputs["combined"]
            size = np.asarray(values[token] if isinstance(values, list) else values, "u1").nbytes
            address = memories[0].get_base_addr(coreid=token) + workspace_offset + 0x1000000
            endpoint = Endpoint(address, size, 0, token, device_ids[0])
            source_writes.append((f"initialize_combined[{token}]", endpoint))
            internal.append((f"combined[{token}]", endpoint))
    candidates = inputs.get("candidate_records")
    if candidates is not None and (
        len(candidates) != 8
        or any(not isinstance(source, Endpoint) or source.nbytes != 2049 * 4 for source in candidates)
    ):
        raise ValueError("candidate records require eight complete original SRAM headers")
    scan_bindings = inputs.get("scan_bindings")
    table_bytes = np.asarray(inputs["combined_pages"], "<u4").size * 4
    for token in range(8):
        root = arenas[token, 0]
        if candidates is not None:
            live.append((f"candidate_records[{token}]", candidates[token]))
        else:
            address = memories[root.child].get_base_addr(coreid=root.core) + workspace_offset + 0x800000
            endpoint = Endpoint(address, 2049 * 4, root.child, root.core, root.device_id)
            source_writes.append((f"initialize_candidates[{token}]", endpoint))
            internal.append((f"candidate_records[{token}]", endpoint))
        for stripe in range(15):
            arena = arenas[token, stripe]
            scan_writes.append((f"scan_workspace[{token},{stripe}]", arena))
            cursor = arena.nbytes
            if scan_bindings is None:
                for name, extent in (("query", 2176), ("weight", 128)):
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
                for name, tensor in zip(("query", "weight"), scan_bindings[token, stripe], strict=True):
                    source = host_binding.tensor_endpoint(
                        tensor,
                        memories[arena.child],
                        child=arena.child,
                        core=arena.core,
                        device_id=arena.device_id,
                    )
                    live.append((f"{name}[{token},{stripe}]", source))
            for name, extent in (
                ("combined_pages", table_bytes),
                ("candidate_inbox", 2049 * 4),
            ):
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
    # External scan inputs also survive Host initialization of all fetch fields.
    _preflight_fetch(
        inputs,
        memories,
        device_ids,
        workspace_offset,
        extra_live=live,
        extra_writes=source_writes + scan_writes,
        selection_is_internal=True,
    )
    _preflight_fetch(
        inputs,
        memories,
        device_ids,
        workspace_offset,
        extra_live=internal,
        extra_writes=scan_writes,
        selection_is_internal=True,
    )


def deploy(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):  # noqa: PLR0912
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
    arenas = {}
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            child, row, col = coordinate(owner)
            core = 6 * row + col
            arenas[token, stripe] = Endpoint(
                memories[child].get_base_addr(coreid=core) + workspace_offset + 0x400000,
                size if stripe == 0 else received_offset(padded, local_k),
                child,
                core,
                device_ids[child],
            )
    _preflight_reindex(inputs, memories, device_ids, workspace_offset, arenas)
    combined = inputs.get("combined_sources")
    if combined is None:
        values = inputs["combined"]
        if isinstance(values, list) and len(values) != 8:
            raise ValueError("expected eight pinned K cache owners")
        combined = []
        for token in range(8):
            data = np.asarray(values[token] if isinstance(values, list) else values, "u1").reshape(-1, 544)
            address = memories[0].get_base_addr(coreid=token) + workspace_offset + 0x1000000
            upload(worker, address, data)
            combined.append(Endpoint(address, data.nbytes, 0, token, device_ids[0]))
    combined = tuple(combined)
    if len(combined) != 8 or len({e.nbytes for e in combined}) != 1:
        raise ValueError("combined history requires eight equally sized actual SRAM endpoints")
    source = inputs.get("candidate_records")
    if source is None:
        source = []
        headers = np.full((8, 2049), -1, "<i4")
        for row, ids in zip(headers, inputs["blocks"], strict=True):
            ids = np.asarray(ids, "<i4")
            if len(ids) > 2048 or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
                raise ValueError("invalid candidate block table")
            row[0], row[1 : 1 + len(ids)] = len(ids), ids
        for token, row in enumerate(headers):
            arena = arenas[token, 0]
            address = memories[arena.child].get_base_addr(coreid=arena.core) + workspace_offset + 0x800000
            upload(worker, address, row)
            source.append(Endpoint(address, row.nbytes, arena.child, arena.core, arena.device_id))
    source = tuple(source)
    if len(source) != 8 or any(e.nbytes != 2049 * 4 for e in source):
        raise ValueError("expected eight candidate records resident in the same plan")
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
    scan_bindings = inputs.get("scan_bindings")
    tasks = []
    receivers = []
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
                upload(worker, arena.address, metadata)
                prefix = np.arange(16, dtype="<u4") * words * 4
                upload(worker, arena.address + prefix_offset(padded, local_k), prefix)
                if scan_bindings is None:
                    query, _ = alloc(
                        np.asarray(inputs["query"], "u1").reshape(8, 2176)[token],
                        DataType.UINT8,
                    )
                    weight, _ = alloc(
                        np.asarray(inputs["weight"], "<f4").reshape(8, 32)[token],
                        DataType.FLOAT32,
                    )
                else:
                    query, weight = scan_bindings[token, stripe]
                pages, _ = alloc(table, DataType.UINT32)
                candidates, destination = alloc(np.zeros(2049, "<i4"), DataType.INT32)
                receivers.append((token, destination, destination, ((token, 0, 0, 2049 * 4),)))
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
                owner = LI_GROUPS[token][stripe]
                scan_scores[owner] = arena.slice(scores_offset(padded), padded * 8 * 4)
                if stripe == 0:
                    selected[owner] = arena.slice(selected_offset(padded, local_k), 513 * 4)
        tasks.append(task)
    candidate_exchange = exchange.prepare(
        worker,
        [dict(kind="segments", sources=source, receivers=receivers)],
        memories,
        device_ids=device_ids,
        global_offset=global_offset,
        local_barriers=True,
    )
    fetch = fetch_selected(
        worker,
        dict(inputs, selection_sources=tuple(selected[group[0]] for group in LI_GROUPS)),
        device_ids=device_ids,
        workspace_offset=workspace_offset,
        global_offset=candidate_exchange.next_global_offset,
    )
    return ReindexDeployment(
        tuple(tasks),
        candidate_exchange,
        publication,
        peers,
        tuple(observations),
        selected,
        scan_scores,
        fetch,
        device_ids,
        bool(inputs.get("publish_selection_fa", False)),
    )


prepare_standalone = deploy
bind_resident = deploy
