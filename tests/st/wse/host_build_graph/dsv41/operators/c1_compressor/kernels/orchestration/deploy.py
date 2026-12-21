# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind C1 K64 projections and the exact local destinations of their normalized rows."""

from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import compressor_binding, host_binding
from .....common import fixed_global_regions as storage
from .....common.c1_cache import cache_slots, main_updates
from .....common.deployment import pack_core_list, require_die
from .....common.peer_binding import prepare_sram_peers
from .....common.tensor_transfer import Endpoint
from . import layout as L

BLOCKS = 20
SCALARS = 23


def inputs_for_batches(inputs):
    if "batches" in inputs:
        if "main_cache" in inputs or "following" in inputs:
            raise ValueError("C1 collection requires independent activation and query pairs")
        pairs = tuple(inputs["batches"])
        if not pairs or len(pairs) > 2:
            raise ValueError("C1 collects one or two batches")
        sources, queries = zip(*pairs, strict=True)
        if any(np.asarray(q).shape != (8, 128, 17) or np.asarray(q).dtype != np.uint8 for q in queries):
            raise ValueError("expected ordered UINT8[8,128,17] queries")
        return L.COLLECT, sources, queries
    sources = [inputs["norm"] if "norm" in inputs else inputs["x"]]
    if "following" in inputs:
        sources.append(inputs["following"])
    return L.CACHE if "main_cache" in inputs else L.PROJECT, tuple(sources), ()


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


def _directories(plan, targets, view, table):
    fields = plan.fields
    for b in range(plan.batches):
        partials = [view(fields.get((r, f"partial{b}"), fields[r, "partial0"])) for r in range(80)]
        for r in plan.roots:
            if (r, f"table{b}") in fields:
                table("C1 partial", partials, fields[r, f"table{b}"])
        if plan.mode == L.COLLECT:
            for r in range(80):
                peers = [
                    view(fields[src, f"latent{b}"].slice(row * 1024, 1024))
                    for row, src in enumerate(plan.roots)
                    if src != r
                ]
                table("C1 latent", peers, fields[r, f"peers{b}"])
        if plan.mode == L.CACHE:
            rows = tuple(view(fields[r, f"row{b}"]) for r in range(8))
            for j, root in enumerate(plan.roots):
                peers = (*rows, targets[8 + j]) if b else rows
                table("C1 K64", peers, fields[root, f"peers{b}"])


def _bind(plan, sources, queries, weight, gamma, rotation, slots, targets):
    fields, batch = plan.fields, plan.batch
    operands, writes, fixed = {}, [], []

    def view(e, *, activation=False):
        t = e.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16) if activation else e.tensor()
        return batch.view(t, child=e.child, core=e.core, address=e.address)

    def static(e, data):
        batch.input(view(e), data=data)
        fixed.append(storage.region("C1 static", e.address, e.nbytes))

    def table(name, src, target):
        prepare_sram_peers(batch, name=name, sources=src, targets=(view(target),))
        fixed.append(storage.region(name, target.address, target.nbytes))

    def runtime(e):
        batch.output(view(e))
        writes.append(storage.region("C1 workspace", e.address, e.nbytes))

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
                fields[row, "latent" if b == 0 else "following"] = prefix
            fields[row, "normalized"] = fields[row, "row0"]
        static(fields[rank, "header"], layout.header(plan.mode, selected))
        static(fields[rank, "wk"], host_binding.encode_bf16(weight[:, rank * 64 : (rank + 1) * 64].T))
        if "gamma" in layout.fields:
            static(fields[rank, "gamma"], gamma.tobytes())
        if layout.gathers:
            runtime(fields[rank, "scratch"])
        for b, source in enumerate(sources):
            if f"partial{b}" in layout.fields:
                runtime(fields[rank, f"partial{b}"])
            if plan.mode == L.COLLECT:
                static(fields[rank, f"query{b}"], np.ascontiguousarray(queries[b]).tobytes())
                runtime(fields[rank, f"latent{b}"])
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
                if layout.gathers & (1 << b):
                    dst = fields[rank, f"source{b}"]
                    table("C1 hidden", (x,), dst)
                    x = view(dst)
            operands[b, rank] = x.tensor

    _directories(plan, targets, view, table)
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
    mode, sources, queries = inputs_for_batches(inputs)
    count = len(sources)
    if type(group_id) is not int or not 0 <= group_id < 8 or (mode == L.CACHE) != bool(targets):
        raise ValueError("C1 cache writes require the actual local K prefixes and a valid Group")
    members = tuple(inputs.get("members", range(80)))
    sites, ranks = compressor_binding.positions(members, placement)
    bindings = tuple(compressor_binding.activation(src, worker, batch) for src in sources)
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
    layouts = []
    for rank, site in enumerate(sites):
        row = roots.index(rank) if rank in roots else L.MISSING
        gathers = sum(
            1 << b for b, parts in enumerate(bindings) if parts and (parts[rank][0].child, parts[rank][0].core) != site
        )
        layouts.append(L.Frame(row, mode, count, gathers, [not part for part in bindings]))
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
    operands, static = _bind(result, sources, queries, weight, gamma, rotation, slots, targets)
    result.arguments = _arguments(result, operands, targets, group_id)
    result.image = storage.Image(worker, static, batch=batch)
    storage.activate_batch(batch, (result.image,))
    result.original = result._signature()
    result.validate()
    return result
