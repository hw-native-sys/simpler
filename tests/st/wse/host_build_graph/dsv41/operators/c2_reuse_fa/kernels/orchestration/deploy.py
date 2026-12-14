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
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.deployment import require_die
from .....common.exchange import native as exchange
from .....common.tensor_transfer import Endpoint
from ....sparse_attn.kernels.orchestration.deploy import bind_chained, placement, upload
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


def _preflight_fetch(inputs, memories, device_ids, workspace_offset, *, extra_live=(), extra_writes=()):  # noqa: PLR0912
    """Declare source fetch inputs and private fields for the whole FA pool."""
    live, writes = list(extra_live), list(extra_writes)
    linked = inputs.get("cache_bindings")
    selection_sources = inputs.get("selection_sources")
    selection_fa = inputs.get("selection_fa")
    if selection_sources is not None:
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
        if selection_sources is None and selection_fa is None:
            _, core = placement(token, 0, 0, device_ids)
            address = memories[child].get_base_addr(coreid=core) + workspace_offset + WORKSPACE_BYTES + 0x80000
            writes.append(
                (
                    f"selection_header[{token}]",
                    Endpoint(address, 513 * 4, child, core, device_ids[child]),
                )
            )
    host_binding.validate(memories, device_ids, live=live, writes=writes)


def deploy(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):  # noqa: PLR0912, PLR0915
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


prepare_standalone = deploy
bind_resident = deploy
