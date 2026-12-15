# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source fetch scopes and native public sparse-attention composition."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType

from .....common import host_binding
from .....common.deployment import require_die
from .....common.exchange import native as exchange
from .....common.peer_binding import Region
from .....common.tensor_transfer import Endpoint
from ....sparse_attn.kernels.orchestration.deploy import bind_chained, placement, upload, validate_fetch_inputs
from ....sparse_attn.kernels.orchestration.layout import FIELDS as FA_FIELDS
from ....sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES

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
        ready = self.selection.launch(orch, handles["exchange"], config, dependencies=dependencies)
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
        routes = self.selection.verify(worker)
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
            if lane:
                task = self.attention.task_args_by_device[child]
                index = 10 * (token % 2) + 5 * half + lane
                bound = task.tensor(len(FA_FIELDS) * index + FA_FIELDS.index("lengths"))
                expected = fields["lengths"].slice(4, 4).tensor(shapes=(1,), dtype=DataType.UINT32)
                if bound != expected:
                    raise AssertionError("C2 FA must bind the second local length as one u32")
            per_device[child] += 1
        if per_device != [20] * 4:
            raise AssertionError("source fetch/FA pool does not cover all four Devices")
        return dict(active_cores_per_device=per_device, selection_routes=routes)


def _preflight_fetch(inputs, memories, device_ids, workspace_offset, *, extra_live=(), extra_writes=()):  # noqa: PLR0912
    """Declare source fetch inputs and private fields for the whole FA pool."""
    live, writes = list(extra_live), list(extra_writes)
    linked = inputs.get("cache_bindings")
    selection_sources = inputs.get("selection_sources")
    if selection_sources is not None:
        if len(selection_sources) != 8 or any(
            not isinstance(endpoint, Endpoint) or endpoint.nbytes < 513 * 4 for endpoint in selection_sources
        ):
            raise ValueError("selection requires eight complete original token-root Endpoints")
        if len({(e.child, e.core) for e in selection_sources}) != 8:
            raise ValueError("selection sources must occupy eight distinct physical Cores")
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
                    if (
                        not isinstance(source, Endpoint)
                        or source.nbytes != inputs["page_count"] * 4
                        or (source.child, source.core) != (child, core)
                    ):
                        raise ValueError("resident page table does not cover its declared page count")
                    live.append((f"pages{key}", source))
                for name, size in fields:
                    destination = Endpoint(base + cursor, size, child, core, device_ids[child])
                    cursor += (size + 63) // 64 * 64
                    if name == "selection":
                        if selection_sources is not None and host_binding.same_span(
                            selection_sources[token], destination
                        ):
                            continue
                    writes.append((f"fetch_{name}{key}", destination))
        if selection_sources is None:
            _, core = placement(token, 0, 0, device_ids)
            address = memories[child].get_base_addr(coreid=core) + workspace_offset + WORKSPACE_BYTES + 0x80000
            writes.append(
                (
                    f"selection_header[{token}]",
                    Endpoint(address, 513 * 4, child, core, device_ids[child]),
                )
            )
    host_binding.validate(memories, device_ids, live=live, writes=writes)


def _cache_inputs(inputs, memories, global_offset):
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("C2 GM offset must be a nonnegative aligned byte offset")
    resident = inputs.get("pool_binding")
    if resident is None:
        payload = np.asarray(inputs["pool"])
        if payload.dtype != np.uint8 or payload.ndim != 2 or payload.shape[1] != 320:
            raise ValueError("C2 requires a pool of 320-byte records")
        start, slots = global_offset, len(payload)
    else:
        payload = None
        if len(resident) != len(memories) or any(not isinstance(value, Tensor) for value in resident):
            raise ValueError("C2 requires one pool view per child")
        start, slots = resident[0].byte_offset, inputs["pool_slots"]
    if type(slots) is not int or slots <= 0:
        raise ValueError("C2 requires a positive pool capacity")
    windows = [memory.get_base_addr(memory="global") for memory in memories]
    if any(start > window.nbytes or slots * 320 > window.nbytes - start for window in windows):
        raise ValueError("C2 pool exceeds the selected home GM")
    pool = tuple((window + start).tensor(shapes=(slots, 320), dtype=DataType.UINT8) for window in windows)
    end = start + slots * 320
    if resident is not None:
        if tuple(resident) != pool:
            raise ValueError("C2 must bind the same complete home GM payload on each child")
        if start <= global_offset < end:
            raise ValueError("C2 gather GM offset overlaps the live pool")
    if "page_bindings" in inputs:
        table = None
        if len(inputs["page_bindings"]) != 80 or type(inputs["page_count"]) is not int or inputs["page_count"] <= 0:
            raise ValueError("C2 requires 80 nonempty page tables")
    else:
        table = np.asarray(inputs["table"])
        if (
            table.ndim != 1
            or not table.size
            or table.dtype.kind not in "iu"
            or np.any(table < 0)
            or np.any(table >= (slots + 127) // 128)
        ):
            raise ValueError("invalid C2 page table for the selected pool")
        table = table.astype("<u4")
    return pool, payload, table, max(global_offset, (end + 63) // 64 * 64)


def _selection_headers(inputs, table, slots):
    if "roots" in inputs or "selection_offset" in inputs:
        raise ValueError("resident selection requires eight actual selection_sources Endpoints")
    headers = np.full((8, 513), -1, "<i4")
    page_count = len(table) if table is not None else inputs["page_count"]
    for row, ids in zip(headers, inputs["ids"], strict=True):
        ids = np.asarray(ids)
        if (
            ids.ndim != 1
            or len(ids) > 512
            or (ids.size and ids.dtype.kind not in "iu")
            or np.any(ids < 0)
            or np.any(ids > 0x7FFFFFFF)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("invalid selected compressed positions")
        ids = ids.astype("<i4")
        if np.any(ids // 128 >= page_count) or (
            table is not None and np.any(128 * table[ids // 128].astype("i8") + ids % 128 >= slots)
        ):
            raise ValueError("selected C2 ID exceeds the page table or pool capacity")
        row[0] = len(ids)
        row[1 : 1 + len(ids)] = ids
    return headers


def deploy(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):  # noqa: PLR0912, PLR0915
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    validate_fetch_inputs(inputs)
    pool, raw_pool, table, global_offset = _cache_inputs(inputs, memories, global_offset)
    pool_slots = pool[0].shapes[0]
    source = inputs.get("selection_sources")
    if source is None:
        headers = _selection_headers(inputs, table, pool_slots)
    _preflight_fetch(inputs, memories, device_ids, workspace_offset)
    linked = inputs.get("cache_bindings")
    if raw_pool is not None:
        upload(worker, memories[0].get_base_addr(memory="global") + pool[0].byte_offset, raw_pool)
    if source is None:
        source = []
        for token, row in enumerate(headers):
            child = token // 2
            _, core = placement(token, 0, 0, device_ids)
            address = memories[child].get_base_addr(coreid=core) + workspace_offset + WORKSPACE_BYTES + 0x80000
            upload(worker, address, row)
            source.append(Endpoint(address, row.nbytes, child, core, device_ids[child]))
    source = tuple(e.slice(0, 513 * 4) for e in source)
    regions = []
    for endpoint in source:
        window = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        member = 30 * endpoint.child + endpoint.core
        regions.append(Region(member, endpoint.address.base - window.base, endpoint))
    destinations = {}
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
                            host_binding.same_span(source[token], destination)
                        )
                        if not preserve_selection:
                            upload(worker, address, data)
                        fields[name] = destination
                        return address.tensor(shapes=data.shape if shape is None else shape, dtype=dtype)

                    if linked is None:
                        query = alloc(
                            "query",
                            np.asarray(inputs["q"], "<u2").reshape(8, 64, 512)[token, 32 * half : 32 * (half + 1)],
                            DataType.BFLOAT16,
                        )
                        window = alloc("window", np.asarray(inputs["window"], "u1").reshape(256, 544), DataType.UINT8)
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
                        np.asarray(inputs["sink"], "<f4").reshape(64)[32 * half : 32 * (half + 1)],
                        DataType.FLOAT32,
                    )
                    role = alloc("role", np.array([token, lane], "<u4"), DataType.UINT32)
                    selection = alloc("selection", np.zeros(513, "<i4"), DataType.INT32)
                    destination = fields["selection"]
                    region = regions[token]
                    destinations[30 * child + core] = destination, ((region.member, region.offset, 0, 513 * 4),)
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
                    pool_tensor = pool[child]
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
                        cache=pool_tensor,
                        selection=selection,
                        cache_rows=pool_slots,
                    )
                    if lane:
                        count = fields["lengths"].slice(4, 4)
                        bindings[key].update(records=records, lengths=count.tensor(shapes=(1,), dtype=DataType.UINT32))
                    else:
                        bindings[key]["unused"] = records, lengths
                    endpoints[key] = fields
        task.add_scalar(len(table) if table is not None else inputs["page_count"])
        task.add_scalar(pool_slots)
        fetch_args.append(task)
    # Every owner through the last source or destination joins both lane barriers.
    members = 1 + max(*destinations, *(region.member for region in regions))
    receivers = []
    for owner in range(members):
        if owner in destinations:
            destination, spans = destinations[owner]
        else:
            child, core = divmod(owner, 30)
            # The native ABI requires a view even when the segment table is empty.
            base = memories[child].get_base_addr(coreid=core) + workspace_offset
            destination = Endpoint(base, 1, child, core, device_ids[child])
            spans = ()
        receivers.append((owner, destination, destination, spans))
    plan = exchange.prepare_regions(
        worker,
        regions,
        receivers,
        memories,
        members=members,
        device_ids=device_ids,
        global_offset=global_offset,
        local_barriers=True,
    )
    global_offset = plan.next_global_offset
    attention = bind_chained(worker, bindings, workspaces=workspaces, device_ids=device_ids, online=False)
    return Deployment(tuple(fetch_args), attention, plan, device_ids, endpoints, global_offset)


prepare_standalone = deploy
bind_resident = deploy
