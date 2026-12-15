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
from tests.st.wse.host_build_graph.dsv41.common.deployment import require_die
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import (
    Endpoint,
)

from .layout import FIELDS, OUTPUT, WORKSPACE_BYTES

DEVICE_IDS = (0, 1, 2, 3)


def placement(token, half, lane, device_ids=DEVICE_IDS):
    if not (0 <= token < 8 and 0 <= half < 2 and 0 <= lane < 5):
        raise ValueError("invalid sparse attention owner")
    return device_ids[token // 2], 6 * lane + 3 * (token % 2) + half


def validate_fetch_inputs(inputs):
    """Validate the fixed window, visible positions and per-head bounds before SRAM initialization."""
    visible = np.asarray(inputs["visible"])
    if visible.shape != (8, 128) or visible.dtype.kind not in "iu" or np.any(visible < -1) or np.any(visible >= 256):
        raise ValueError("invalid visible positions for the 256-record window")
    sink = np.asarray(inputs["sink"])
    if sink.size != 64 or sink.dtype.kind != "f":
        raise ValueError("Fetch requires a sink value for each of 64 heads")
    if inputs.get("cache_bindings") is None:
        query, window = np.asarray(inputs["q"]), np.asarray(inputs["window"])
        if query.dtype != np.dtype("<u2") or query.size != 8 * 64 * 512:
            raise ValueError("Fetch requires BF16 query words for eight tokens and 64 heads")
        if window.dtype != np.uint8 or window.size != 256 * 544:
            raise ValueError("Fetch requires 256 window records of 544 bytes")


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
    output_addresses: dict
    workspaces: dict
    device_ids: tuple

    def launch(self, orchestration, handle, config, *, dependencies=()):
        arguments = []
        for blueprint in self.task_args_by_device:
            if blueprint.scalar_count():
                raise ValueError("sparse-attention bindings contain only Tensor arguments")
            task = TaskArgs()
            for index in range(blueprint.tensor_count()):
                task.add_tensor(
                    blueprint.tensor(index),
                    blueprint.tag(index),
                    transfer=blueprint.transfer(index),
                )
            if dependencies:
                task.add_dep(*dependencies)
            arguments.append(task)
        return orchestration.submit_next_level_group(
            handle,
            arguments,
            config,
            workers=list(range(len(self.device_ids))),
        )


def bind_chained(worker, bindings, *, workspaces, device_ids=DEVICE_IDS, online=True):  # noqa: PLR0912
    """Bind existing device views; retain workspace ownership through completion.

    Keys are (token, half, lane). Values are ordinary Tensor field bindings.
    Selected cache lanes consume one u32 count and up to 128 local 320-byte records.
    query_compact=True packs 32 real heads into the first 64 rows of reserved [128,512] Q storage.
    Each workspace is a DeviceAddress of at least WORKSPACE_BYTES on placement().
    The online choice selects the source softmax mode; it never rewrites input payloads.
    """
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    live, writes = [], []
    # All eighty inputs remain live while every workspace is initialized.
    for token in range(8):
        child = token // 2
        for half in range(2):
            for lane in range(5):
                key = token, half, lane
                _, core = placement(*key, device_ids)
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
    tasks, outputs, addresses = [], {}, {}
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
                            int(online),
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
                        addresses[token, half] = address
                        outputs[token, half] = address.tensor(shapes=(32, 512), dtype=DataType.BFLOAT16)
        tasks.append(task)
    return Deployment(tasks, outputs, addresses, dict(workspaces), device_ids)


def prepare_standalone(worker, inputs, *, device_ids=DEVICE_IDS, workspace_offset=0, global_offset=0):
    """Slice the source standalone inputs along token/head/lane axes."""
    device_ids = tuple(device_ids)
    q, window, cache = (inputs[name].data for name in ("q", "window", "cache"))
    table, ids = inputs["table"].data, inputs["cache_ids"].data
    has_cache = cache.shape[0] > 0
    if has_cache:
        if np.any(ids < 0) or np.any(ids // 128 >= len(table)):
            raise ValueError("selected logical cache position outside page table")
        cache_slots = 128 * table[ids // 128].astype(np.int64) + ids % 128
        if np.any(cache_slots < 0) or np.any(cache_slots >= cache.shape[0]):
            raise ValueError("selected page maps outside cache pool")
    memory = worker.device_memory(worker_id=0)
    pool = memory.get_base_addr(memory="global") + global_offset
    upload(worker, pool, window)
    if has_cache:
        upload(worker, pool + window.nbytes, cache)
    bindings, workspaces = {}, {}
    for token in range(8):
        child = token // 2
        memory = worker.device_memory(worker_id=child)
        gm = memory.get_base_addr(memory="global") + global_offset
        for half in range(2):
            padded = np.zeros((128, 512), dtype="<u2")
            real = (q[token, half * 32 : (half + 1) * 32].view("<u4") >> 16).astype("<u2")
            for pe in range(4):
                padded[16 * pe : 16 * pe + 8] = real[8 * pe : 8 * pe + 8]
            for lane in range(5):
                key = token, half, lane
                _, core = placement(*key, device_ids)
                workspace = memory.get_base_addr(coreid=core) + workspace_offset
                workspaces[key] = workspace
                query = workspace + WORKSPACE_BYTES
                sink = query + padded.nbytes
                positions_address = sink + 32 * 4
                visible = inputs["window_slots"].data[token]
                if has_cache:
                    positions = visible if lane == 0 else cache_slots[token, 128 * (lane - 1) : 128 * lane]
                    mode = int(lane != 0)
                else:
                    positions = np.array_split(visible, 5)[lane]
                    mode = 0
                padded_positions = np.full(128, -1, dtype="<i4")
                padded_positions[: len(positions)] = positions
                upload(worker, query, padded)
                upload(worker, sink, inputs["sink"].data[32 * half : 32 * (half + 1)])
                upload(worker, positions_address, padded_positions)
                bindings[key] = dict(
                    query=query.tensor(shapes=(128, 512), dtype=DataType.BFLOAT16),
                    sink=sink.tensor(shapes=(32,), dtype=DataType.FLOAT32),
                    positions=positions_address.tensor(shapes=(128,), dtype=DataType.INT32),
                    window=gm.tensor(shapes=window.shape, dtype=DataType.UINT8),
                    chained=False,
                    has_selection=0,
                    count=len(positions),
                    mode=mode,
                    cache_rows=cache.shape[0],
                )
                if has_cache:
                    bindings[key]["cache"] = (gm + window.nbytes).tensor(shapes=cache.shape, dtype=DataType.UINT8)
    return bind_chained(worker, bindings, workspaces=workspaces, device_ids=device_ids, online=True)
