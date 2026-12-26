# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind C1 K64 projections and the exact local destinations of their normalized rows."""

import struct
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import collective_reqs as reqs
from .....common import compressor_binding, host_binding
from .....common import fixed_global_regions as storage
from .....common.c1_cache import cache_slots, main_updates
from .....common.deployment import pack_core_list, require_die
from .....common.tensor_transfer import Endpoint
from . import layout as L

BLOCKS = 20
SCALARS = 23


def inputs_for_batches(inputs):
    if "following" in inputs:
        raise ValueError("use explicit C1 batches")
    if "batches" in inputs:
        sources = tuple(inputs["batches"])
        if len(sources) not in (1, 2) or "norm" in inputs or "x" in inputs:
            raise ValueError("expected one or two independent C1 batches")
        return L.CACHE if "main_cache" in inputs else L.NORMALIZE, sources
    source = inputs["norm"] if "norm" in inputs else inputs["x"]
    return L.CACHE if "main_cache" in inputs else L.PROJECT, (source,)


def _arguments(plan, operands, targets, group):
    rows = [pack_core_list(plan.placement[r][1] for r in row) for row in plan.ranks]
    result = []
    for child, ranks in enumerate(plan.ranks):
        task = TaskArgs()
        packed = [0, 0, 0]
        for i, rank in enumerate(ranks):
            packed[i // 9] |= rank << (7 * (i % 9))
            task.add_tensor(plan.frames[rank].slice(0, plan.layouts[rank].workspace).tensor(), TensorArgType.INOUT)
            task.add_tensor(operands[0, rank], TensorArgType.INPUT)
        if plan.batches == 2:
            for rank in ranks:
                task.add_tensor(operands[1, rank], TensorArgType.INPUT)
        if targets and child == 0:
            for i, rank in enumerate(ranks):
                row = plan.layouts[rank].row
                if row != L.MISSING:
                    packed[2] |= 1 << (16 + i)
                    task.add_tensor(targets[row].tensor, TensorArgType.INOUT)
            task.add_tensor(plan.cache["pool"]["home_tensors"][child], TensorArgType.INOUT)
        for value in (
            child,
            group,
            plan.mode,
            plan.batches,
            *plan.device_ids,
            *(v for row in rows for v in row),
            *packed,
        ):
            task.add_scalar(value)
        result.append(task)
    return tuple(result)


@dataclass
class Binding:
    batch: object
    device_ids: tuple
    placement: tuple
    ranks: tuple
    mode: int
    batches: int
    layouts: tuple
    frames: tuple
    roots: tuple
    source_bindings: tuple
    start: int
    cache: dict | None
    pool_updates: tuple
    publications: tuple
    fields: dict = field(default_factory=dict)
    arguments: tuple = ()
    writes: tuple = ()
    image: object = None
    metadata: dict = field(default_factory=dict)
    original: tuple = field(init=False, repr=False)

    @property
    def worker(self):
        return self.batch.worker

    def _signature(self):
        homes = () if self.cache is None else tuple(self.cache["pool"]["home_tensors"])
        return (
            self.batch,
            self.device_ids,
            self.placement,
            self.ranks,
            self.mode,
            self.batches,
            self.frames,
            self.roots,
            self.source_bindings,
            self.start,
            self.publications,
            id(self.cache),
            homes,
            self.pool_updates,
            tuple(self.fields.items()),
            tuple(storage.arguments(a) for a in self.arguments),
            self.writes,
            self.image,
        )

    def validate(self):
        if self._signature() != self.original:
            raise ValueError("C1 changed its prepared placement, inputs or outputs")
        self.image.require(self.worker, 0)
        for publication in self.publications:
            publication.require(self.worker)
            if not publication.completion.finalized:
                raise ValueError("C1 requires a completed HC norm producer")
        if self.cache is not None:
            updates = main_updates(
                self.worker, self.cache, self.device_ids, self.start, 8 * self.batches, batch=self.batch
            )
            if updates != self.pool_updates:
                raise ValueError("C1 main cache changed after preparation")


def _pack_phase(memories, devices, slots, transfers, notify_addrs):
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    ranks = {s: i for i, s in enumerate(ordered)}
    bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    sends = {s: [] for s in slots}
    incoming = dict.fromkeys(slots, 0)
    for sc, sk, src_a, delta, dc, dk, dst_a, off, sz in transfers:
        if not sz:
            continue
        src, dst = (sc, sk), (dc, dk)
        cnt = notify_addrs[dst].base - bases[dst] if src != dst else 0
        if src != dst:
            incoming[dst] += sz
        sends[src].append((ranks[dst], src_a.base - bases[src] + delta, dst_a.base - bases[dst] + off, sz, cnt))
    result = {}
    for s in slots:
        no = notify_addrs[s].base - bases[s] if incoming[s] else 0
        result[s] = struct.pack("<III", len(sends[s]), no, incoming[s]) + b"".join(
            struct.pack("<5I", *x) for x in sends[s]
        )
    return result


def _directories(plan, memories, targets, static):  # noqa: PLR0912
    fields = plan.fields
    ordered = sorted(plan.placement, key=lambda s: (plan.device_ids[s[0]], s[1]))
    pe0 = {s: 4 * i for i, s in enumerate(ordered)}
    win_bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in plan.placement}

    ar_indices = struct.pack("<80I", *(pe0[plan.placement[r]] for r in range(L.RANKS)))
    ar_bufs_by_batch = []
    for b in range(2):
        bufs = []
        for r in range(L.RANKS):
            if b < plan.batches:
                s = plan.placement[r]
                wb = win_bases[s]
                src_ep = fields[r, f"partial{b}"] if (r, f"partial{b}") in fields else fields[r, "partial0"]
                comm_off = fields[r, "comm"].address.base - wb
                notify_off = fields[r, "notify"].address.base - wb + b * 128
                ar_scratch, ar_cnt = reqs.allreduce_requirements(L.RANKS, r, 16384, 4)
                bufs.append(
                    reqs.pack_buffer(
                        src_ep.address.base - wb,
                        16384,
                        comm_off,
                        16384,
                        comm_off + 16384 if ar_scratch else 0,
                        ar_scratch,
                        notify_off if ar_cnt else 0,
                        ar_cnt,
                    )
                )
            else:
                bufs.append(bytes(32))
        ar_bufs_by_batch.append(b"".join(bufs))

    if plan.mode == L.CACHE:
        a2a_indices = struct.pack("<8I", *(pe0[plan.placement[r]] for r in plan.roots))
        a2a_bufs_by_batch = []
        for b in range(2):
            bufs = []
            for row, r in enumerate(plan.roots):
                if b < plan.batches:
                    s = plan.placement[r]
                    wb = win_bases[s]
                    src_off = fields[r, f"normalized{b}"].address.base - wb
                    dst_off = targets[8 * b + row].address.base - wb
                    notify_off = fields[r, "notify"].address.base - wb + 256 + b * 64
                    _, a2a_cnt = reqs.alltoall_requirements(L.ROWS, row, 128)
                    bufs.append(reqs.pack_buffer(src_off, 1024, dst_off, 1024, 0, 0, notify_off, a2a_cnt))
                else:
                    bufs.append(bytes(32))
            a2a_bufs_by_batch.append(b"".join(bufs))
    else:
        a2a_indices = bytes(32)
        a2a_bufs_by_batch = [bytes(256), bytes(256)]

    table_payload = (
        ar_indices
        + ar_bufs_by_batch[0]
        + ar_bufs_by_batch[1]
        + a2a_indices
        + a2a_bufs_by_batch[0]
        + a2a_bufs_by_batch[1]
    )
    for r in range(L.RANKS):
        table = fields[r, "lanes"]
        static(table, table_payload.ljust(table.nbytes, b"\x00"))

    for b in range(plan.batches):
        if (0, f"input_plan{b}") not in fields:
            continue
        transfers = []
        for r in range(80):
            if not (plan.layouts[r].gathers & (1 << b)):
                continue
            src_ep, _ = plan.source_bindings[b][r]
            dst_ep = fields[r, "scratch"]
            transfers.append(
                (
                    src_ep.child,
                    src_ep.core,
                    src_ep.address,
                    0,
                    dst_ep.child,
                    dst_ep.core,
                    dst_ep.address,
                    1024 * b,
                    1024,
                )
            )
        notify_addrs = {plan.placement[r]: fields[r, f"input_notify{b}"].address for r in range(80)}
        payload = _pack_phase(memories, plan.device_ids, plan.placement, transfers, notify_addrs)
        for r in range(80):
            target = fields[r, f"input_plan{b}"]
            static(target, payload[plan.placement[r]].ljust(target.nbytes, b"\x00"))


def _bind(plan, memories, sources, weight, gamma, rotation, slots, targets):
    fields, batch = plan.fields, plan.batch
    operands, writes, fixed = {}, [], []

    def view(e, *, activation=False):
        t = e.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16) if activation else e.tensor()
        return batch.view(t, child=e.child, core=e.core, address=e.address)

    def static(e, data):
        batch.input(view(e), data=data)
        fixed.append(storage.region("C1 static", e.address, e.nbytes))

    def runtime(e):
        batch.output(view(e))
        writes.append(storage.region("C1 workspace", e.address, e.nbytes))

    def zero_ws(e):
        batch.workspace(view(e), data=0)
        writes.append(storage.region("C1 notify", e.address, e.nbytes))

    for rank, (layout, frame) in enumerate(zip(plan.layouts, plan.frames, strict=True)):
        row = layout.row
        for name, (offset, size) in layout.fields.items():
            fields[rank, name] = frame.slice(offset, size)
        selected = [0, 0]
        if plan.mode == L.CACHE and row != L.MISSING:
            selected[: plan.batches] = map(int, slots[row::8])
            static(fields[rank, "rotation"], rotation[row::8].tobytes())
            runtime(fields[rank, "rotated"])
            for b in range(plan.batches):
                e = fields[rank, f"normalized{b}"]
                fields[row, f"row{b}"] = e
                runtime(e)
                target = targets[8 * b + row]
                prefix = Endpoint(target.address, 1024, target.child, target.core, target.device)
                fields[row, f"k_prefix{b}"] = prefix
            fields[row, "normalized"] = fields[row, "row0"]
        static(fields[rank, "header"], layout.header(selected))
        static(fields[rank, "wk"], host_binding.encode_bf16(weight[:, rank * 64 : (rank + 1) * 64].T))
        runtime(fields[rank, "comm"])
        zero_ws(fields[rank, "notify"])
        if "gamma" in layout.fields:
            static(fields[rank, "gamma"], gamma.tobytes())
        if layout.gathers:
            runtime(fields[rank, "scratch"])
        for b, source in enumerate(sources):
            if f"input_notify{b}" in layout.fields:
                zero_ws(fields[rank, f"input_notify{b}"])
            if f"partial{b}" in layout.fields:
                runtime(fields[rank, f"partial{b}"])
            if plan.mode == L.NORMALIZE and row != L.MISSING:
                runtime(fields[rank, f"normalized{b}"])
            if not plan.source_bindings[b]:
                local = fields[rank, f"x{b}"]
                static(local, host_binding.encode_bf16(np.asarray(source)[:, 64 * rank : 64 * (rank + 1)]))
                x = view(local, activation=True)
            else:
                ep, _ = plan.source_bindings[b][rank]
                if isinstance(source, dict):
                    x = view(ep, activation=True)
                    batch.input(x)
                else:
                    x = source[rank]
            operands[b, rank] = x.tensor

    _directories(plan, memories, targets, static)
    plan.writes = tuple(writes)
    return operands, fixed


def prepare(
    batch,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    placement=None,
    targets=(),
    group_id=3,
    arena_offset=None,
    binding_type=Binding,
):
    """Plan every operand in the caller's batch before its first upload."""
    worker, devices = batch.worker, tuple(device_ids)
    memories = require_die(worker, devices)
    mode, sources = inputs_for_batches(inputs)
    count = len(sources)
    if type(group_id) is not int or not 0 <= group_id < 8 or (mode == L.CACHE) != bool(targets):
        raise ValueError("C1 cache writes require the actual local K prefixes and a valid Group")
    members = tuple(inputs.get("members", range(80)))
    sites, ranks = compressor_binding.positions(members, placement)
    bindings = tuple(compressor_binding.activation(src, worker, batch) for src in sources)
    active = set(sites)
    if any((ep.child, ep.core) not in active for parts in bindings for ep, _ in (parts or ())):
        raise ValueError("C1 resident input sources must belong to the 80 active projection cores")
    publications = tuple(src["publication"] for src in sources if isinstance(src, dict))
    if publications:
        held = ExitStack()
        batch.callback(held.close)
        for pub in dict.fromkeys(publications):
            if not pub.completion.finalized:
                raise ValueError("C1 requires a completed HC norm producer")
            pub.generation.retain(worker, held)
    weight = np.asarray(inputs["wk"])
    gamma = np.asarray(inputs["gamma"], "<f4") if mode != L.PROJECT else None
    if weight.shape != (512, 5120) or (gamma is not None and gamma.shape != (512,)):
        raise ValueError("C1 requires WK[512,5120] and one scale per normalized channel")
    start, cache = inputs.get("start", 0), inputs.get("main_cache")
    updates, slots, rotation = (), (), None
    roots = tuple(range(8))
    if cache is not None:
        destinations = compressor_binding.prefixes(batch, targets, devices, 8, count)
        if not set(destinations) <= set(sites):
            raise ValueError("C1 K64 destinations must be active projection sites")
        roots = tuple(sites.index(x) for x in destinations)
        updates = main_updates(worker, cache, devices, start, 8 * count, batch=batch)
        slots = cache_slots(cache["table"], cache["pool"]["shape"][0], start, 8 * count)
        rotation = np.asarray(inputs["rotation"], "<f4").reshape(8 * count, 64)
    gathers_per_rank = [
        sum(1 << b for b, parts in enumerate(bindings) if parts and (parts[rank][0].child, parts[rank][0].core) != site)
        for rank, site in enumerate(sites)
    ]
    input_plan_sizes = []
    for b, parts in enumerate(bindings):
        outgoing = {}
        for rank, (source, _) in enumerate(parts or ()):
            if gathers_per_rank[rank] & (1 << b):
                site = source.child, source.core
                outgoing[site] = outgoing.get(site, 0) + 1
        input_plan_sizes.append(12 + 20 * max(outgoing.values()) if outgoing else 0)
    layouts = []
    for rank, site in enumerate(sites):
        row = roots.index(rank) if rank in roots else L.MISSING
        layouts.append(
            L.Frame(
                row, mode, count, gathers_per_rank[rank], [not part for part in bindings], input_plan_sizes, rank=rank
            )
        )
    frames = compressor_binding.frames(
        worker,
        memories,
        devices,
        sites,
        ranks,
        [f.size for f in layouts],
        batch if arena_offset is None else None,
        arena_offset,
        bindings,
    )
    result = binding_type(
        batch,
        devices,
        sites,
        ranks,
        mode,
        count,
        tuple(layouts),
        frames,
        roots,
        bindings,
        start,
        cache,
        updates,
        publications,
    )
    operands, static = _bind(result, memories, sources, weight, gamma, rotation, slots, targets)
    result.arguments = _arguments(result, operands, targets, group_id)
    result.image = storage.Image(worker, static, batch=batch)
    storage.activate_batch(batch, (result.image,))
    result.original = result._signature()
    result.validate()
    return result
