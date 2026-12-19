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
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    allocate_frames,
    core_lists,
    pack_core_list,
    require_die,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES_PER_DEVICE, FA_GROUPS, scope_placement

from .layout import FIELDS, GATHERED_O, KV_BLOCK, LOCAL_STAT, OUTPUT, QUERY, WORKSPACE_BYTES

DEVICE_IDS = (0, 1, 2, 3)


def placement(token, half, lane, device_ids=DEVICE_IDS, scope_owners=None):
    if not (0 <= token < 8 and 0 <= half < 2 and 0 <= lane < 5):
        raise ValueError("invalid sparse attention owner")
    logical = FA_GROUPS[2 * token + half][lane]
    owner = logical if scope_owners is None else scope_owners[logical]
    child, core = divmod(owner, CORES_PER_DEVICE)
    return device_ids[child], core


@dataclass
class Deployment:
    task_args_by_device: list
    outputs: dict
    output_endpoints: tuple
    workspaces: dict
    device_ids: tuple


def prepare_bound(  # noqa: PLR0912
    worker, bindings, *, workspaces, device_ids=DEVICE_IDS, scope_owners=None
):
    """Bind existing device views; retain workspace ownership through completion.

    Keys are (token, half, lane). Values are ordinary Tensor field bindings.
    Selected cache lanes consume one u32 count and up to 128 local 320-byte records.
    query_compact=True packs 32 real heads into four groups of eight live and eight padded rows.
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
    return _package(bindings, workspaces, device_ids, cores, 2)


def _package(bindings, workspaces, device_ids, cores, group):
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
                    size = fields.get("size", WORKSPACE_BYTES)
                    if workspace.nbytes < size:
                        raise ValueError("sparse-attention workspace exceeds its SRAM window")
                    dummy = fields["query"]
                    native = dict(fields)
                    # All Blocks in a WSE launch require the same dtype in every Tensor slot.
                    if "unused" in fields:
                        native["records"], native["lengths"] = fields["unused"]
                    native["workspace"] = workspace.tensor(shapes=(size,), dtype=DataType.UINT8)
                    for name in FIELDS:
                        direction = TensorArgType.INOUT if name == "workspace" else TensorArgType.INPUT
                        task.add_tensor(native.get(name, dummy), direction)
                    if lane == 0:
                        address = workspace + OUTPUT
                        core = cores[child][(token % 2) * 10 + 5 * half]
                        endpoints.append(Endpoint(address, 32768, child, core, device_ids[child]))
                        outputs[token, half] = address.tensor(shapes=(32, 512), dtype=DataType.BFLOAT16)
        task.add_scalar(child)
        task.add_scalar(group)
        for device in device_ids:
            task.add_scalar(device)
        for row in cores:
            for word in pack_core_list(row):
                task.add_scalar(word)
        tasks.append(task)
    return Deployment(tasks, outputs, tuple(endpoints), dict(workspaces), device_ids)


def _validate_group(group_id):
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("attention Group ID must be in [0,8)")


def placement_rows(scope_owners=None, placement=None):
    if placement is not None:
        if scope_owners is not None:
            raise ValueError("sparse attention requires either placement or scope_owners")
        return core_lists(placement, 20)
    physical = scope_placement(scope_owners)
    return tuple(
        tuple(physical[owner] % CORES_PER_DEVICE for group in FA_GROUPS[4 * child : 4 * child + 4] for owner in group)
        for child in range(4)
    )


class Binding(dict):
    @property
    def output_endpoints(self):
        return self["outputs"]["attention"]


def _resident(batch, source, devices, child, owner, shape, dtype):
    if not isinstance(source, dict):
        return None
    if source["layout"] != "fa_source_owner_order" or tuple(source["device_ids"]) != devices:
        raise ValueError("attention requires actual FA producer owners")
    view = source["operands"][child][owner]
    if (
        (view.child, view.core) != (child, owner)
        or not view.contiguous
        or tuple(view.tensor.shapes) != shape
        or view.tensor.dtype != dtype.value
    ):
        raise ValueError("attention producer owner or shape differs from FA layout")
    batch.retain(view)
    return view


def _positions(inputs, visible, cache, token, lane):
    if not len(cache):
        return np.array_split(visible[token], 5)[lane]
    if not lane:
        return visible[token]
    ids = np.asarray(inputs["cache_ids"])[token, 128 * (lane - 1) : 128 * lane].astype("<i4")
    table = np.asarray(inputs["table"])
    valid = ids >= 0
    selected = ids[valid]
    if ids.size != 128 or np.any(selected // 128 >= len(table)):
        raise ValueError("cache selection exceeds page table")
    pages = table[selected // 128].astype("i8")
    rows = 128 * pages + selected % 128
    if np.any(rows < 0) or np.any(rows >= len(cache)):
        raise ValueError("cache selection exceeds pool")
    ids[valid] = rows
    return ids


def _plan(batch, inputs, device_ids, cores):
    query, window = inputs["query"], inputs["window"]
    if not isinstance(window, dict):
        window = np.asarray(window, dtype="u1")
        if window.shape not in ((128, 544), (256, 544)):
            raise ValueError("expected 128 or 256 window records")
    cache = np.asarray(inputs.get("cache", []), dtype="u1")
    if len(cache) and cache.shape[1:] != (320,):
        raise ValueError("invalid cache records")
    visible = np.asarray(inputs["visible"], dtype="<i4")
    sink = np.asarray(inputs["sink"], dtype="<f4")
    rows = 256 if isinstance(window, dict) else len(window)
    if visible.shape != (8, 128) or sink.shape != (64,) or np.any(visible < -1) or np.any(visible >= rows):
        raise ValueError("invalid attention visibility or sink")
    plans = {}
    sizes = [[] for _ in cores]
    for rank, group in enumerate(FA_GROUPS):
        token, half = divmod(rank, 2)
        for lane, owner in enumerate(group):
            child, source = divmod(owner, 30)
            core = cores[child][len(sizes[child])]
            q = _resident(batch, query, device_ids, child, source, (32, 512), DataType.BFLOAT16)
            cached = bool(len(cache) and lane)
            w = None if cached else _resident(batch, window, device_ids, child, source, (256, 544), DataType.UINT8)
            positions = _positions(inputs, visible, cache, token, lane)
            end = GATHERED_O if lane else WORKSPACE_BYTES
            pool = cache if cached else window
            pool_bytes = pool.nbytes if w is None else w.nbytes if w.core != core else 0
            pool_offset = end + 128 + ((positions.nbytes + 63) // 64) * 64
            sizes[child].append(pool_offset + pool_bytes if pool_bytes else end + 128 + positions.nbytes)
            plans[token, half, lane] = q, w, positions, end, pool, pool_offset, cached

    return plans, sizes, query, cache, sink


def prepare(batch, inputs, *, device_ids, group_id, placement):
    cores = placement_rows(inputs.get("scope_owners"), placement)
    memories = require_die(batch.worker, device_ids)
    _validate_group(group_id)
    for child, memory in enumerate(memories):
        if (
            memory.get_base_addr(coreid=0).identity
            != memory.get_base_addr(coreid=0, deviceid=device_ids[child]).identity
        ):
            raise ValueError("attention Device order differs from Worker")
    plans, sizes, query, cache, sink = _plan(batch, inputs, device_ids, cores)
    allocations, cleanup = allocate_frames(batch, memories, cores, sizes)
    fields, workspaces = {}, {}
    for (token, half, lane), (q, w, positions, end, pool, pool_offset, cached) in plans.items():
        child, local = token // 2, (token % 2) * 10 + half * 5 + lane
        core = cores[child][local]
        key = token, half, lane
        address = workspaces[key] = allocations[child][local]

        def field(offset, shape, dtype=DataType.UINT8):
            start = address + offset
            return batch.view(start.tensor(shape, dtype), address=start, child=child, core=core)

        def static(offset, data, dtype):
            view = field(offset, data.shape, dtype)
            batch.write(view, data.tobytes())
            return view.tensor

        remote = w is not None and w.core != core
        metadata = np.array(
            [
                int(q is not None),
                int(q is not None),
                0,
                pool_offset if remote else 0,
                len(cache),
                len(positions),
                int(cached),
                0,
            ],
            dtype="<u8",
        )
        static(0, metadata, DataType.UINT64)
        if q is None:
            padded = np.zeros((4, 16, 512), "<u2")
            padded[:, :8] = query[token, half * 32 : (half + 1) * 32].reshape(4, 8, 512)
            q_tensor = static(QUERY, padded.reshape(64, 512), DataType.BFLOAT16)
        else:
            q_tensor = q.tensor
            for pe in range(4):
                start = QUERY + pe * 16384
                batch.runtime_write(field(start, (8192,)))
                batch.zero(field(start + 8192, (8192,)))
        batch.runtime_write(field(LOCAL_STAT, (KV_BLOCK - LOCAL_STAT,)))
        # Only decoded rows are overwritten. Static holes stay zero across replays.
        valid = np.zeros(128, bool)
        valid[: len(positions)] = positions >= 0
        edges = [0, *(np.flatnonzero(valid[1:] != valid[:-1]) + 1).tolist(), 128]
        for first, last in zip(edges[:-1], edges[1:], strict=True):
            segment = field(KV_BLOCK + first * 1024, ((last - first) * 1024,))
            if valid[first]:
                batch.runtime_write(segment)
            else:
                batch.zero(segment)
        if not lane:
            batch.runtime_write(field(GATHERED_O, (end - GATHERED_O,)))
        if w is None:
            pool_tensor = static(pool_offset, pool, DataType.UINT8)
        else:
            pool_tensor = w.tensor
            if remote:
                batch.runtime_write(field(pool_offset, (w.nbytes,)))
        fields[key] = dict(
            size=sizes[child][local],
            query=q_tensor,
            sink=static(end, sink[32 * half : 32 * (half + 1)], DataType.FLOAT32),
            positions=static(end + 128, positions, DataType.INT32),
            window=pool_tensor,
            cache=pool_tensor,
        )
    prepared = _package(fields, workspaces, device_ids, cores, group_id)
    return Binding(
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        device_ids=device_ids,
        cores=cores,
        allocations=allocations,
        tasks=prepared.task_args_by_device,
        outputs={"attention": prepared.output_endpoints},
        plans=plans,
    )
