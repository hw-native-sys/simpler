# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native deployment of the original token/head/lane sparse-attention scopes."""

import struct
from collections import Counter
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    FrameInputs,
    allocate_frames,
    core_lists,
    pack_core_list,
    require_die,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES_PER_DEVICE, FA_GROUPS, scope_placement

from .layout import (
    ALL_STATS,
    COMM_NOTIFY,
    FIELDS,
    GATHERED_O,
    MASK_BYTES,
    MAX_NOTIFY,
    OUTPUT,
    PAGED_FIELDS,
    PARTIAL_O,
    QUERY,
    SINK_BYTES,
    STAT_SRC,
    STATS_TABLE,
    WORKSPACE_BYTES,
)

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
                    native = dict(fields)
                    native["workspace"] = workspace.tensor(shapes=(size,), dtype=DataType.UINT8)
                    for name in slots:
                        direction = TensorArgType.INOUT if name == "workspace" else TensorArgType.INPUT
                        if name not in native:
                            native[name] = workspace.tensor((1,), unused[name])
                        task.add_tensor(native[name], direction)
                    if lane == fields.get("root", 0):
                        address = workspace + OUTPUT
                        core = cores[child][(token % 2) * 10 + 5 * half + lane]
                        endpoints.append(Endpoint(address, 32768, child, core, device_ids[child]))
                        outputs[token, half] = address.tensor(shapes=(32, 512), dtype=DataType.BFLOAT16)
        if paged is not None:
            task.add_tensor(paged.pool[child], TensorArgType.INPUT)
        task.add_scalar(child)
        task.add_scalar(group)
        for device in device_ids:
            task.add_scalar(device)
        for row in cores:
            for word in pack_core_list(row):
                task.add_scalar(word)
        if paged is not None:
            task.add_scalar(paged.roles[child])
        tasks.append(task)
    return Deployment(tasks, outputs, tuple(endpoints), dict(workspaces), device_ids)


def _input_exchange(batch, memories, devices, cores, fields, workspaces, cleanup, *, paged):
    """Include original MLA senders when receivers move outside the producer cohort."""
    transfers = []
    remote = False
    for key, record in fields.items():
        token, half, lane = key
        child = token // 2
        core = cores[child][10 * (token % 2) + 5 * half + lane]
        address = workspaces[key]
        q = record["resident_query"]
        if q is not None:
            remote |= (q.child, q.core) != (child, core)
            for pe in range(4):
                transfers.append(
                    (q.child, q.core, q.window, q.offset + pe * 8192, child, core, address, QUERY + pe * 16384, 8192)
                )
        if record["remote_window"] is not None:
            remote = True
            source, positions = record["remote_window"]
            for row, index in enumerate(positions):
                transfers.append(
                    (
                        source.child,
                        source.core,
                        source.window,
                        source.offset + 544 * int(index),
                        child,
                        core,
                        address,
                        PARTIAL_O + row * 544,
                        544,
                    )
                )
        if record.get("remote_selection") is not None:
            remote = True
            sel_src, sel_off, sel_bytes, sel_dst = record["remote_selection"]
            transfers.append(
                (sel_src.child, sel_src.core, sel_src.address, sel_off, child, core, address, sel_dst, sel_bytes)
            )
    if not remote:
        return False
    slots = tuple((c, k) for c in range(4) for k in range(30))
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    ranks = {s: i for i, s in enumerate(ordered)}
    bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    outgoing = Counter((t[0], t[1]) for t in transfers if t[-1])
    lengths = {s: (12 + 20 * outgoing[s] + 63) & ~63 for s in slots}
    plan_rows = tuple(tuple(range(30)) for _ in range(4))
    plan_sizes = tuple(tuple(lengths[c, k] + 64 for k in range(30)) for c in range(4))
    plan_wins, release = allocate_frames(batch, memories, plan_rows, plan_sizes)
    addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}
    notify = {s: addrs[s] + lengths[s] for s in slots}
    sends = {s: [] for s in slots}
    incoming = dict.fromkeys(slots, 0)
    for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in transfers:
        if not sz:
            continue
        src, dst = (sc, sk), (dc, dk)
        cnt = notify[dst].base - bases[dst] if src != dst else 0
        if src != dst:
            incoming[dst] += sz
        sends[src].append((ranks[dst], src_a.base - bases[src] + delta, dst_a.base - bases[dst] + off, sz, cnt))
    plan_init = FrameInputs(batch)
    plans = []
    for c in range(4):
        plans.append([])
        for k in range(30):
            s = (c, k)
            n, a, cnt_a = lengths[s], addrs[s], notify[s]
            no = cnt_a.base - bases[s] if incoming[s] else 0
            payload = struct.pack("<III", len(sends[s]), no, incoming[s]) + b"".join(
                struct.pack("<5I", *x) for x in sends[s]
            )
            plan_init.write(
                batch.view(a.tensor((n,), DataType.UINT8), address=a, child=c, core=k), payload.ljust(n, b"\0")
            )
            batch.workspace(batch.view(cnt_a.tensor((64,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
            plans[c].append(a.tensor((n + 64,), DataType.UINT8))
    plan_init.retain(release)
    cleanup.callback(release.pop_all().close)
    # Keep the compact chip ABI. Exchange plans replace Q pointers for the 20 consumers.
    # The 10 sender-only cores use otherwise inactive fields on cache lanes.
    for child, row in enumerate(cores):
        helpers = iter(sorted(set(range(30)) - set(row)))
        for local, core in enumerate(row):
            key = 2 * child + local // 10, local // 5 % 2, local % 5
            record = fields[key]
            record["query"] = plans[child][core]
            if local % 5 and (helper := next(helpers, None)) is not None:
                # A dynamic secondary uses the window slot for its selection header.
                field = "pages" if not paged or record["window"].shapes[0] != 1 else "window"
                record[field] = plans[child][helper]
    return True


def _collective_tables(batch, memories, devices, cores, workspaces, initialized, exchange):
    """Place PE0 ranks, statistics buffers and the paired lane in each static frame tail."""
    members = sorted(
        ((child, core) for child, row in enumerate(cores) for core in (range(30) if exchange else row)),
        key=lambda slot: (devices[slot[0]], slot[1]),
    )
    for token in range(8):
        child = token // 2
        for half in range(2):
            first = (token % 2) * 10 + half * 5
            slots = [(child, core) for core in cores[child][first : first + 5]]
            addresses = [workspaces[token, half, i] for i in range(5)]
            member_idx = {slot: 4 * i for i, slot in enumerate(members)}
            ranks_bytes = struct.pack("<5I", *(member_idx[slot] for slot in slots))
            bufs = []
            for (c, k), addr in zip(slots, addresses, strict=True):
                off = addr.base - memories[c].get_base_addr(coreid=k).base
                bufs.append(struct.pack("<8I", off + STAT_SRC, 128, off + ALL_STATS, 640, 0, 0, off + MAX_NOTIFY, 3))
            table = ranks_bytes + b"".join(bufs)
            for lane, ((_, core), address) in enumerate(zip(slots, addresses, strict=True)):
                peer = cores[child][(token % 2) * 10 + 5 * (1 - half) + lane]
                offset = workspaces[token, 1 - half, lane].base - memories[child].get_base_addr(coreid=peer).base
                data = table + struct.pack("<3I", 4 * members.index((child, peer)), offset, 0)
                start = address + STATS_TABLE
                view = batch.view(
                    start.tensor((PARTIAL_O - STATS_TABLE,), DataType.UINT8), address=start, child=child, core=core
                )
                batch.input(view, data=data)
                initialized.append(view)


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
    def task_args_by_device(self):
        return self["tasks"]

    @property
    def output_endpoints(self):
        return self["outputs"]["attention"]

    def validate(self):
        self["image"].require(self["worker"], 0)
        if "source" in self:
            self["source"].validate(self)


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
            child, source = divmod(owner, 30)
            core = cores[child][len(sizes[child])]
            q = _resident(batch, query, device_ids, child, source, (32, 512), DataType.BFLOAT16)
            cached = bool(len(cache) and lane)
            w = None if cached else _resident(batch, window, device_ids, child, source, (256, 544), DataType.UINT8)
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
            sizes[child].append(pool_offset + pool_bytes if pool_bytes else prefix + positions.nbytes)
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
    batch.workspace(field(ALL_STATS, (COMM_NOTIFY - 64 - ALL_STATS,)))
    batch.workspace(field(COMM_NOTIFY - 64, (STATS_TABLE - (COMM_NOTIFY - 64),)), data=0)
    batch.workspace(field(PARTIAL_O, (GATHERED_O - PARTIAL_O,)))
    if root:
        batch.output(field(GATHERED_O, (WORKSPACE_BYTES - GATHERED_O,)))


def prepare(batch, inputs, *, device_ids, group_id, placement):
    _validate_group(group_id)
    initialized = []
    cores = placement_rows(inputs.get("scope_owners"), placement)
    memories = require_die(batch.worker, device_ids)
    for child, memory in enumerate(memories):
        if (
            memory.get_base_addr(coreid=0).identity
            != memory.get_base_addr(coreid=0, deviceid=device_ids[child]).identity
        ):
            raise ValueError("attention Device order differs from Worker")
    if "scan" in inputs or any(k in inputs for k in ("selection_fa", "selection_sources", "ids")):
        from . import paged, reuse  # noqa: PLC0415

        if group_id != 2:
            raise ValueError("paged attention requires base Group ID 2")
        if "scan" in inputs:
            plan = paged.fields(batch, inputs, device_ids, cores, memories, _workspace, initialized)
        else:
            fixed = placement is not None or inputs.get("scope_owners") is not None
            plan = reuse.fields(batch, inputs, device_ids, cores, memories, _workspace, initialized, fixed=fixed)
        exchange = _input_exchange(
            batch,
            memories,
            device_ids,
            plan.cores,
            plan.bindings,
            plan.workspaces,
            plan.cleanup,
            paged=True,
        )
        _collective_tables(batch, memories, device_ids, plan.cores, plan.workspaces, initialized, exchange)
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
            exchange=exchange,
        )
        if "scan" not in inputs:
            plan.source.attach(binding)
        return binding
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
            q_tensor = q.tensor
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
            size=sizes[child][local],
            query=q_tensor,
            resident_query=q,
            remote_window=(w, pool) if remote else None,
            sink=static(end, sink[32 * half : 32 * (half + 1)], DataType.FLOAT32),
            positions=static(end + SINK_BYTES + MASK_BYTES, positions, DataType.INT32),
            window=pool_tensor,
            cache=pool_tensor,
        )
        if remote and len(pool):
            fields[key]["visible"] = static(pool_offset, pool, DataType.INT32)
    exchange = _input_exchange(batch, memories, device_ids, cores, fields, workspaces, cleanup, paged=False)
    _collective_tables(batch, memories, device_ids, cores, workspaces, initialized, exchange)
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
        exchange=exchange,
    )
