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

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    allocate_frames,
)
from tests.st.wse.host_build_graph.dsv41.common.host_binding import physical_core_words
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import (
    FA_GROUPS,
    physical_core_id,
)

from .layout import (
    ALL_STATS,
    FIELDS,
    GATHERED_O,
    MASK_BYTES,
    OUTPUT,
    PAGED_FIELDS,
    QUERY,
    SINK_BYTES,
    WORKSPACE_BYTES,
)

# K216 interleaves reticles within each head and lane. Attention visits lanes first.
_DEFAULT_QUERY_RANKS = [4 * (4 * lane + head) + shard for shard in range(4) for head in range(4) for lane in range(5)]


@dataclass
class Deployment:
    task_args_by_device: list
    outputs: dict
    output_endpoints: tuple
    workspaces: dict
    device_ids: tuple


def _package(bindings, workspaces, device_ids, cores, group, *, paged=None):
    slots = PAGED_FIELDS if paged is not None else FIELDS
    unused = {
        "positions": DataType.INT32,
        "selection": DataType.INT32,
        "visible": DataType.INT32,
        "records": DataType.UINT8,
        "lengths": DataType.UINT32,
        "pages": DataType.UINT32,
    }
    stage = TaskArgs()
    outputs = {}
    endpoints = []
    flat_cores = []
    query_ranks = []
    for shard in range(4):
        child = 0
        for token in range(2 * shard, 2 * shard + 2):
            for half in range(2):
                for lane in range(5):
                    key = token, half, lane
                    fields = bindings[key]
                    workspace = workspaces[key]
                    size = fields.get("size", WORKSPACE_BYTES)
                    if workspace.nbytes < size:
                        raise ValueError("sparse-attention workspace exceeds its SRAM window")
                    native = dict(fields)
                    native["workspace"] = workspace.tensor(shapes=(size,), dtype=DataType.UINT8)
                    for name in slots:
                        if name == "query" and isinstance(native[name], int):
                            query_ranks.append(native[name])
                            continue
                        direction = TensorArgType.INOUT if name == "workspace" else TensorArgType.INPUT
                        if name not in native:
                            native[name] = workspace.tensor((1,), unused[name])
                        stage.add_tensor(native[name], direction)
                    core = cores[shard][(token % 2) * 10 + 5 * half + lane]
                    flat_cores.append(core)
                    if lane == fields.get("root", 0):
                        address = workspace + OUTPUT
                        endpoints.append(Endpoint(address, 32768, child, core, device_ids[child]))
                        outputs[token, half] = address.tensor(shapes=(32, 512), dtype=DataType.BFLOAT16)
    if paged is not None:
        stage.add_tensor(paged.pool[0], TensorArgType.INPUT)
    baseline = tuple(physical_core_id(o) for owners in FA_GROUPS for o in owners)
    role_words = tuple(paged.roles) if paged is not None else ()
    if query_ranks and len(query_ranks) != len(flat_cores):
        raise ValueError("incomplete graph Query routing")
    # An explicit Query map always follows the Core map, even when only the source changed.
    routed = query_ranks and query_ranks != _DEFAULT_QUERY_RANKS
    words = physical_core_words(flat_cores) if routed or tuple(flat_cores) != baseline else ()
    if routed:
        words += physical_core_words(query_ranks, distinct=False)
    for value in (group, *role_words, *words):
        stage.add_scalar(value)
    return Deployment(stage, outputs, tuple(endpoints), dict(workspaces), device_ids)


def _validate_group(group_id):
    if type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("attention Group ID must be in [0,8)")


class Binding(dict):
    @property
    def task_args_by_device(self):
        return self["tasks"]

    @property
    def output_endpoints(self):
        return self["outputs"]["attention"]

    def validate(self):
        self["image"].require(self["worker"], 0)
        if "source" in self:
            self["source"].validate(self)


def _resident(batch, source, devices, owner, shape, dtype):
    if not isinstance(source, dict):
        return None
    shard = owner // 30
    core = physical_core_id(owner, source.get("physical_cores"))
    if source["layout"] != "fa_source_owner_order" or tuple(source["device_ids"]) != devices:
        raise ValueError("attention requires actual FA producer owners")
    if "ranks" in source:
        return source["ranks"][core]
    view = source["operands"][shard][core]
    child = 0
    if (
        (view.child, view.core) != (child, core)
        or not view.contiguous
        or tuple(view.tensor.shapes) != shape
        or view.tensor.dtype != dtype.value
    ):
        raise ValueError("attention producer owner or shape differs from FA layout")
    batch.indirect_input(view)
    return view


def _positions(inputs, visible, cache, token, lane):
    if not len(cache):
        return np.array_split(visible[token], 5)[lane]
    if not lane:
        return visible[token]
    ids = np.asarray(inputs["cache_ids"])[token, 128 * (lane - 1) : 128 * lane]
    table = np.asarray(inputs["table"])
    if ids.dtype.kind not in "iu" or np.any(ids < -1) or np.any(ids > 0x7FFFFFFF):
        raise ValueError("cache selection requires valid signed 32-bit positions")
    if table.ndim != 1 or table.dtype.kind not in "iu":
        raise ValueError("invalid sparse attention page table")
    ids = ids.astype("<i4")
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


def compact_rows(positions):
    """Preserve slot order and repeated row references when packing a subset of records."""
    mapping = dict.fromkeys(int(row) for row in positions if row >= 0)
    rows = np.asarray(list(mapping), "<i4")
    ranks = {row: rank for rank, row in enumerate(mapping)}
    return np.asarray([ranks.get(int(row), -1) for row in positions], "<i4"), rows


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
            shard = owner // 30
            core = cores[shard][len(sizes[shard])]
            q = _resident(batch, query, device_ids, owner, (32, 512), DataType.BFLOAT16)
            cached = bool(len(cache) and lane)
            w = None if cached else _resident(batch, window, device_ids, owner, (256, 544), DataType.UINT8)
            positions = _positions(inputs, visible, cache, token, lane)
            end = GATHERED_O if lane else WORKSPACE_BYTES
            pool = cache if cached else window
            if w is None:
                positions, rows_used = compact_rows(positions)
                pool = pool[rows_used]
            elif w.core != core:
                positions, pool = compact_rows(positions)
            else:
                pool = None
            pool_bytes = pool.nbytes if pool is not None else 0
            prefix = end + SINK_BYTES + MASK_BYTES
            pool_offset = prefix + ((positions.nbytes + 63) // 64) * 64
            sizes[shard].append(pool_offset + pool_bytes if pool_bytes else prefix + positions.nbytes)
            plans[token, half, lane] = q, w, positions, end, pool, pool_offset, cached

    return plans, sizes, query, cache, sink


def _workspace(batch, field, initialized, *, compact, root):
    if compact:
        for pe in range(4):
            start = QUERY + pe * 16384
            batch.workspace(field(start, (8192,)))
            padding = field(start + 8192, (8192,))
            batch.input(padding, data=0)
            initialized.append(padding)
    batch.workspace(field(ALL_STATS, (GATHERED_O - ALL_STATS,)))
    if root:
        batch.output(field(GATHERED_O, (WORKSPACE_BYTES - GATHERED_O,)))


def _prepare_paged(batch, inputs, device_ids, cores, memories, group_id, placement, initialized, *, publish=False):
    from . import paged, reuse  # noqa: PLC0415

    if group_id != 2:
        raise ValueError("paged attention requires base Group ID 2")
    inputs = dict(inputs, core_ids=placement)
    if "scan" in inputs:
        plan = paged.fields(batch, inputs, device_ids, cores, memories, _workspace, initialized, publish=publish)
    else:
        fixed = placement is not None or inputs.get("scope_owners") is not None
        plan = reuse.fields(
            batch, inputs, device_ids, cores, memories, _workspace, initialized, fixed=fixed, publish=publish
        )
    prepared = _package(plan.bindings, plan.workspaces, device_ids, plan.cores, group_id, paged=plan)
    binding = Binding(
        worker=batch.worker,
        batch=batch,
        cleanup=plan.cleanup,
        image=storage.hold_static(batch, "paged attention", initialized),
        device_ids=device_ids,
        cores=plan.cores,
        allocations=plan.allocations,
        tasks=prepared.task_args_by_device,
        outputs={"attention": prepared.output_endpoints},
        plans=plan,
        pool_tensors=plan.pool,
    )
    if "scan" not in inputs:
        plan.source.attach(binding)
    return binding


def prepare(batch, inputs, *, device_ids, group_id, placement, publish=False):
    _validate_group(group_id)
    initialized = []
    if inputs.get("scope_owners") is not None:
        raise ValueError("direct attention accepts a flat owner-to-Core placement")
    cores = tuple(
        tuple(physical_core_id(owner, placement) for group in FA_GROUPS[4 * shard : 4 * shard + 4] for owner in group)
        for shard in range(4)
    )
    memories = (batch.worker.device_memory(),)
    for child, memory in enumerate(memories):
        if (
            memory.get_base_addr(coreid=0).identity
            != memory.get_base_addr(coreid=0, deviceid=device_ids[child]).identity
        ):
            raise ValueError("attention Device differs from the Worker selection")
    if "scan" in inputs or any(k in inputs for k in ("selection_fa", "selection_sources", "ids")):
        return _prepare_paged(
            batch, inputs, device_ids, cores, memories, group_id, placement, initialized, publish=publish
        )
    from .paged import check_groups  # noqa: PLC0415

    check_groups(cores, (0,) * len(cores), publish=publish)
    plans, sizes, query, cache, sink = _plan(batch, inputs, device_ids, cores)
    flat, cleanup = allocate_frames(
        batch, tuple(core for row in cores for core in row), tuple(n for row in sizes for n in row)
    )
    allocations = tuple(flat[i : i + 20] for i in range(0, 80, 20))
    fields, workspaces = {}, {}
    for (token, half, lane), (q, w, positions, end, pool, pool_offset, cached) in plans.items():
        shard, local = token // 2, (token % 2) * 10 + half * 5 + lane
        child = 0
        core = cores[shard][local]
        key = token, half, lane
        address = workspaces[key] = allocations[shard][local]

        def field(offset, shape, dtype=DataType.UINT8):
            start = address + offset
            return batch.view(start.tensor(shape, dtype), address=start, child=child, core=core)

        def static(offset, data, dtype):
            view = field(offset, data.shape, dtype)
            batch.input(view, data=data.tobytes())
            initialized.append(view)
            return view.tensor

        remote = w is not None and w.core != core
        metadata = np.array(
            [
                int(q is not None),
                int(q is not None),
                0,
                len(pool) if remote else 0,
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
            q_tensor = q if isinstance(q, int) else q.tensor
        valid = np.zeros(128, bool)
        valid[: len(positions)] = positions >= 0
        _workspace(batch, field, initialized, compact=q is not None, root=not lane)
        static(end + SINK_BYTES, np.where(valid, 0.0, -np.inf).astype("<f4"), DataType.FLOAT32)
        if w is None:
            pool_tensor = (
                static(pool_offset, pool, DataType.UINT8) if len(pool) else address.tensor((1,), DataType.UINT8)
            )
        else:
            pool_tensor = w.tensor
        fields[key] = dict(
            size=sizes[shard][local],
            query=q_tensor,
            sink=static(end, sink[32 * half : 32 * (half + 1)], DataType.FLOAT32),
            positions=static(end + SINK_BYTES + MASK_BYTES, positions, DataType.INT32),
            window=pool_tensor,
            cache=pool_tensor,
        )
        if remote and len(pool):
            fields[key]["visible"] = static(pool_offset, pool, DataType.INT32)
    prepared = _package(fields, workspaces, device_ids, cores, group_id)
    return Binding(
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        image=storage.hold_static(batch, "attention", initialized),
        device_ids=device_ids,
        cores=cores,
        allocations=allocations,
        tasks=prepared.task_args_by_device,
        outputs={"attention": prepared.output_endpoints},
        plans=plans,
    )
