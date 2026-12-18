# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native deployment of the original token/head/lane sparse-attention scopes."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.common.deployment import pack_core_list, require_die
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES_PER_DEVICE, FA_GROUPS, scope_placement

from .layout import FIELDS, OUTPUT, WORKSPACE_BYTES

DEVICE_IDS = (0, 1, 2, 3)


def placement(token, half, lane, device_ids=DEVICE_IDS, scope_owners=None):
    if not (0 <= token < 8 and 0 <= half < 2 and 0 <= lane < 5):
        raise ValueError("invalid sparse attention owner")
    logical = FA_GROUPS[2 * token + half][lane]
    owner = logical if scope_owners is None else scope_owners[logical]
    child, core = divmod(owner, CORES_PER_DEVICE)
    return device_ids[child], core


def encode_query(values):
    """Encode logical Host Q once before slicing the two head groups."""
    query = np.asarray(values)
    is_bf16 = query.dtype.kind == "u" and query.itemsize == 2
    if query.size != 8 * 64 * 512 or (query.dtype.kind != "f" and not is_bf16):
        raise ValueError("expected floating-point Q or uint16 BF16 words for eight tokens and 64 heads")
    if is_bf16:
        words = np.ascontiguousarray(query, dtype="<u2")
    else:
        words = np.frombuffer(host_binding.encode_bf16(query), dtype="<u2")
    return words.reshape(8, 64, 512)


def validate_fetch_inputs(inputs):
    """Validate Fetch inputs and return encoded Host Q or None for resident bindings."""
    visible = np.asarray(inputs["visible"])
    if visible.shape != (8, 128) or visible.dtype.kind not in "iu" or np.any(visible < -1) or np.any(visible >= 256):
        raise ValueError("invalid visible positions for the 256-record window")
    sink = np.asarray(inputs["sink"])
    if sink.size != 64 or sink.dtype.kind != "f":
        raise ValueError("Fetch requires a sink value for each of 64 heads")
    if inputs.get("cache_bindings") is not None:
        return None
    window = np.asarray(inputs["window"])
    if window.dtype != np.uint8 or window.size != 256 * 544:
        raise ValueError("Fetch requires 256 window records of 544 bytes")
    return encode_query(inputs["q"])


def upload(worker, address, data):
    payload = memoryview(np.ascontiguousarray(data)).cast("B")
    staging = worker.create_buffer(len(payload))
    try:
        staging.shm.buf[: len(payload)] = payload
        worker.copy_to(address, staging)
    finally:
        worker.release_buffer(staging)


@dataclass
class Deployment:
    task_args_by_device: list
    outputs: dict
    output_endpoints: tuple
    workspaces: dict
    device_ids: tuple

    def launch(self, orchestration, handle, config, *, dependencies=()):
        arguments = [host_binding.invocation_args(task, dependencies) for task in self.task_args_by_device]
        return orchestration.submit_next_level_group(
            handle,
            arguments,
            config,
            workers=list(range(len(self.device_ids))),
        )


def bind_chained(  # noqa: PLR0912
    worker, bindings, *, workspaces, device_ids=DEVICE_IDS, scope_owners=None
):
    """Bind existing device views; retain workspace ownership through completion.

    Keys are (token, half, lane). Values are ordinary Tensor field bindings.
    Selected cache lanes consume one u32 count and up to 128 local 320-byte records.
    query_compact=True packs 32 real heads into the first 64 rows of reserved [128,512] Q storage.
    Each workspace is a DeviceAddress of at least WORKSPACE_BYTES on placement().
    """
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    live, writes = [], []
    physical = scope_placement(scope_owners)
    cores = [[] for _ in device_ids]
    # All eighty inputs remain live while every workspace is initialized.
    for token in range(8):
        child = token // 2
        for half in range(2):
            for lane in range(5):
                key = token, half, lane
                _, core = placement(*key, device_ids, physical)
                cores[child].append(core)
                fields = bindings[key]
                required = {"query", "sink", "window"}
                if fields.get("has_selection", 1):
                    required.add("visible")
                    required.update(("lengths",) if "records" in fields else ("selection", "cache"))
                else:
                    required.add("positions")
                if "unused" in fields and (lane != 0 or "records" in fields or "lengths" in fields):
                    raise ValueError("only the window lane accepts unused record slots")
                if "records" in fields:
                    if (
                        lane == 0
                        or fields["records"].dtype != DataType.UINT8.value
                        or tuple(fields["records"].shapes) != (128, 320)
                        or tuple(fields["records"].strides) != (320, 1)
                    ):
                        raise ValueError("cache records require a cache lane and a [128,320] byte Tensor")
                    lengths = fields.get("lengths")
                    if lengths is None or lengths.dtype != DataType.UINT32.value or tuple(lengths.shapes) != (1,):
                        raise ValueError("each selected cache lane requires one u32 count")
                if missing := required.difference(fields):
                    raise ValueError(f"sparse-attention binding {key} lacks {sorted(missing)}")
                if fields.get("query_compact", False) and not fields.get("chained", True):
                    raise ValueError("compact sparse-attention query requires chained packing")
                writes.append(
                    (
                        f"workspace{key}",
                        Endpoint(
                            workspaces[key],
                            WORKSPACE_BYTES,
                            child,
                            core,
                            device_ids[child],
                        ),
                    )
                )
                for name in FIELDS:
                    if name == "workspace" or name not in fields:
                        continue
                    source = host_binding.tensor_endpoint(
                        fields[name],
                        memories[child],
                        child=child,
                        core=core,
                        device_id=device_ids[child],
                        allow_global=name in ("window", "cache"),
                    )
                    if source is not None:
                        live.append((f"{name}{key}", source))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    tasks, outputs = [], {}
    endpoints = []
    for child in range(4):
        task = TaskArgs()
        for token in range(2 * child, 2 * child + 2):
            for half in range(2):
                for lane in range(5):
                    key = token, half, lane
                    fields = bindings[key]
                    workspace = workspaces[key]
                    meta = np.array(
                        [
                            int(fields.get("query_compact", False)),
                            int(fields.get("chained", True)),
                            fields.get("has_selection", 1),
                            fields.get("page_count", 0),
                            fields.get("cache_rows", 0),
                            fields.get("count", 0),
                            fields.get("mode", 0),
                            int("records" in fields),
                        ],
                        dtype="<u8",
                    )
                    if workspace.nbytes < WORKSPACE_BYTES:
                        raise ValueError("sparse-attention workspace exceeds its SRAM window")
                    upload(worker, workspace, meta)
                    dummy = fields["query"]
                    native = dict(fields)
                    # All Blocks in a WSE launch require the same dtype in every Tensor slot.
                    if "unused" in fields:
                        native["records"], native["lengths"] = fields["unused"]
                    native["workspace"] = workspace.tensor(shapes=(WORKSPACE_BYTES,), dtype=DataType.UINT8)
                    for name in FIELDS:
                        direction = TensorArgType.INOUT if name == "workspace" else TensorArgType.INPUT
                        task.add_tensor(native.get(name, dummy), direction)
                    if lane == 0:
                        address = workspace + OUTPUT
                        _, core = placement(token, half, lane, device_ids, physical)
                        endpoints.append(Endpoint(address, 32768, child, core, device_ids[child]))
                        outputs[token, half] = address.tensor(shapes=(32, 512), dtype=DataType.BFLOAT16)
        for word in pack_core_list(cores[child]):
            task.add_scalar(word)
        tasks.append(task)
    return Deployment(tasks, outputs, tuple(endpoints), dict(workspaces), device_ids)


def _cache_positions(cache, table, ids):
    if np.any(ids < 0) or np.any(ids // 128 >= len(table)):
        raise ValueError("selected logical cache position outside page table")
    slots = 128 * table[ids // 128].astype(np.int64) + ids % 128
    if np.any(slots < 0) or np.any(slots >= cache.shape[0]):
        raise ValueError("selected page maps outside cache pool")
    return slots


def _query_rows(query, token, heads, compact):
    rows = query[token, heads]
    if compact:
        return rows
    padded = np.zeros((128, 512), dtype="<u2")
    for pe in range(4):
        padded[16 * pe : 16 * pe + 8] = rows[8 * pe : 8 * pe + 8]
    return padded


def _resident_window(fields, key, child, core, live):
    for name in ("query", "window"):
        source = fields[name]
        if not isinstance(source, Endpoint) or (source.child, source.core) != (child, core):
            raise ValueError("resident query/window must follow the per-Core FA placement")
        live.append((f"{name}{key}", source))
    compact = fields.get("query_compact", True)
    query = fields["query"].tensor(shapes=(32 if compact else 128, 512), dtype=DataType.BFLOAT16)
    return query, fields["window"].tensor(shapes=(256, 544)), compact


def bind_window(worker, inputs, *, chained, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):
    """Bind SRAM windows for chained SWA or GM windows for standalone attention."""
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    owners = scope_placement(inputs.get("scope_owners"))
    linked = inputs.get("cache_bindings") if chained else None
    sinks = np.asarray(inputs["sink"], "<f4").reshape(64)
    visible = np.asarray(inputs["visible"], "<i4")
    uploads, live, writes = [], [], []
    cache_slots = None
    if chained:
        q = validate_fetch_inputs(inputs)
        if linked is None:
            window = np.asarray(inputs["window"]).reshape(256, 544)
    else:
        q = encode_query(inputs["q"])
        window, cache = inputs["window"], inputs["cache"]
        pool = memories[0].get_base_addr(memory="global") + global_offset
        uploads.append((pool, window))
        if cache.shape[0]:
            cache_slots = _cache_positions(cache, inputs["table"], inputs["cache_ids"])
            uploads.append((pool + window.nbytes, cache))

    bindings, workspaces = {}, {}
    for token in range(8):
        child = token // 2
        memory = memories[child]
        positions = (
            np.array_split(visible[token], 5)
            if cache_slots is None
            else [visible[token], *(cache_slots[token, i : i + 128] for i in range(0, 512, 128))]
        )
        if not chained:
            gm = memory.get_base_addr(memory="global") + global_offset
            window_view = gm.tensor(shapes=window.shape, dtype=DataType.UINT8)
        for half in range(2):
            heads = slice(32 * half, 32 * (half + 1))
            if linked is None:
                rows = _query_rows(q, token, heads, chained)
            for lane, selected in enumerate(positions):
                key = token, half, lane
                _, core = placement(*key, device_ids, owners)
                base = memory.get_base_addr(coreid=core) + workspace_offset
                workspaces[key] = base
                writes.append((f"workspace{key}", Endpoint(base, WORKSPACE_BYTES, child, core, device_ids[child])))
                cursor = WORKSPACE_BYTES

                def alloc(name, data, dtype):
                    nonlocal cursor
                    address = base + cursor
                    cursor += (data.nbytes + 63) // 64 * 64
                    writes.append((f"{name}{key}", Endpoint(address, data.nbytes, child, core, device_ids[child])))
                    uploads.append((address, data))
                    return address.tensor(shapes=data.shape, dtype=dtype)

                if linked is None:
                    compact = chained
                    query = alloc("query", rows, DataType.BFLOAT16)
                    if chained:
                        window_view = alloc("window", window, DataType.UINT8)
                else:
                    query, window_view, compact = _resident_window(linked[key], key, child, core, live)
                slots = np.full(128, -1, dtype="<i4")
                slots[: len(selected)] = selected
                bindings[key] = dict(
                    query=query,
                    query_compact=compact,
                    sink=alloc("sink", sinks[heads], DataType.FLOAT32),
                    positions=alloc("positions", slots, DataType.INT32),
                    window=window_view,
                    chained=chained,
                    has_selection=0,
                    count=len(selected),
                    mode=int(cache_slots is not None and lane != 0),
                )
                if cache_slots is not None:
                    bindings[key].update(
                        cache=(gm + window.nbytes).tensor(shapes=cache.shape, dtype=DataType.UINT8),
                        cache_rows=cache.shape[0],
                    )
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    for address, data in uploads:
        upload(worker, address, data)
    return bind_chained(worker, bindings, workspaces=workspaces, device_ids=device_ids, scope_owners=owners)


def prepare_standalone(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):
    """Slice the source standalone inputs along token/head/lane axes."""
    values = {name: value.data if hasattr(value, "axes") else value for name, value in inputs.items()}
    values["visible"] = values.pop("window_slots")
    return bind_window(
        worker,
        values,
        device_ids=device_ids,
        workspace_offset=workspace_offset,
        global_offset=global_offset,
        chained=False,
    )
