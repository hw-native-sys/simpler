# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare K64 operands, row owners and their physical SRAM tables."""

import struct
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import collective_reqs as reqs
from .....common import fixed_global_regions as storage
from .....common import host_binding, indexer_exchange, indexer_runtime
from .....common.deployment import allocate_frames, pack_core_list, place_blocks, require_die
from .....common.tensor_transfer import Endpoint
from . import layout as L

OWNER = 37


def mapping(config):
    members = tuple(config.get("weight_members", range(L.RANKS)))
    owner = config.get("weight_owner", OWNER)
    if (
        len(members) != L.RANKS
        or any(type(m) is not int or m < 0 for m in members)
        or len(set(members)) != L.RANKS
        or type(owner) is not int
        or owner not in members
    ):
        raise ValueError("invalid weights membership/owner")
    return members, owner


def _resident_slots(norm):
    """Reserve each available norm Core once, then fill the remaining K64 ranks."""
    chosen = [None] * L.RANKS
    used = [set() for _ in range(4)]
    for rank, ep in enumerate(norm):
        row = used[ep.child]
        if len(row) < L.BLOCKS and ep.core not in row:
            chosen[rank] = (ep.child, ep.core)
            row.add(ep.core)
    for rank, slot in enumerate(chosen):
        if slot is not None:
            continue
        child = min(
            (c for c, row in enumerate(used) if len(row) < L.BLOCKS),
            key=lambda c: (c != norm[rank].child, c != rank % 4, c),
        )
        core = next(k for k in range(30) if k not in used[child])
        chosen[rank] = (child, core)
        used[child].add(core)
    return tuple(chosen)


def _locations(inputs, placement, norm):
    members, owner = mapping(inputs)
    count = inputs.get("resident_cores", 120)
    if type(count) is not int or not 80 <= count <= 120 or max(members) >= count:
        raise ValueError("weights membership exceeds the resident scope")
    if norm is not None and placement is None and "weight_members" not in inputs:
        slots = _resident_slots(norm)
    else:
        slots = tuple(place_blocks(((m % 4, m // 4) for m in members), placement))
    ranks = tuple(tuple(r for r, (child, _) in enumerate(slots) if child == c) for c in range(4))
    if len(set(slots)) != L.RANKS or any(len(row) != L.BLOCKS for row in ranks):
        raise ValueError("source placement requires twenty participants per Device")
    return members, members.index(owner), slots, ranks


def _arguments(placement, ranks, arenas, operands, devices, kernel, group):
    scalars = [L.BLOCKS, 0, kernel, group, *devices]
    for row in ranks:
        scalars.extend(pack_core_list(placement[r][1] for r in row))
    result = []
    for row in ranks:
        a = TaskArgs()
        for rank in row:
            a.add_tensor(arenas[rank].tensor(), TensorArgType.INOUT)
            a.add_tensor(operands[rank], TensorArgType.INPUT)
        for value in scalars:
            a.add_scalar(value)
        result.append(a)
    return tuple(result)


@dataclass
class Prepared:
    worker: object
    device_ids: tuple
    placement: tuple
    ranks: tuple
    frames: tuple
    arenas: tuple
    allocations: tuple
    arguments: tuple
    inputs: tuple
    partials: tuple
    reduced: tuple
    weight: Endpoint
    tables: tuple
    owner: int
    writes: tuple
    cleanup: ExitStack
    batch: object
    image: storage.Image
    publication: object = None
    transfers: object = None
    input_dependencies: tuple = ()
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.worker,
            self.device_ids,
            self.placement,
            self.ranks,
            self.arenas,
            self.allocations,
            tuple(storage.arguments(a) for a in self.arguments),
            self.inputs,
            self.partials,
            self.reduced,
            self.weight,
            self.tables,
            self.owner,
            self.writes,
            self.batch,
            self.image,
            self.publication,
            self.transfers,
            self.input_dependencies,
            tuple((f.control(), tuple(f.offsets.items()), f.extent) for f in self.frames),
        )

    def __post_init__(self):
        self.original = self._signature()

    @property
    def addresses(self):
        return tuple(a.address for a in self.arenas)

    def validate(self, *, frame_owner=None):
        if self._signature() != self.original:
            raise ValueError("weights changed its prepared operands")
        self.image.require(self.worker, 0)
        if self.publication is not None:
            self.publication.require(self.worker)
        storage.check_frame_writes(self.worker, self.writes, frame_owner)
        if self.transfers is not None:
            storage.preflight(self.worker, self.transfers.targets)

    def output_bindings(self):
        return {"weights": [(self.weight.address, self.weight.nbytes)]}


def _live_rows(shard):
    stride = shard.get("row_stride_bytes", 128)
    endpoint = shard["endpoint"]
    if stride == 128:
        yield endpoint.slice(0, 1024)
    else:
        for row in range(8):
            yield endpoint.slice(row * stride, 128)


def _transport(batch, source, targets, devices, kernel):
    moves = []
    for target, shard in zip(targets, source["shards"], strict=True):
        for index, value in enumerate(_live_rows(shard)):
            row = target.slice(128 * index, value.nbytes)
            if not host_binding.same_span(row, value):
                moves.append((value, row))
    return indexer_exchange.prepare(batch, moves, device_ids=devices, kernel=kernel, group=4)


def _normalized(worker, batch, norm_operands, projection, source):
    norm = None
    if norm_operands is not None:
        if batch.worker is not worker or len(norm_operands) != 80 or source is not None:
            raise ValueError("weights needs one same-batch norm view per rank")
        for operand in norm_operands:
            if (
                not operand.contiguous
                or operand.address is None
                or tuple(operand.tensor.shapes) != (8, 64)
                or DataType(operand.tensor.dtype) != DataType.BFLOAT16
                or operand.nbytes != 1024
            ):
                raise ValueError("weights requires BF16[8,64] norm shards")
            batch.indirect_input(operand)
        norm = tuple(Endpoint(v.address, v.nbytes, v.child, v.core, v.device) for v in norm_operands)
    elif source is not None:
        norm = tuple(s["endpoint"] for s in source["shards"])
    if norm is not None and not projection:
        raise ValueError("bound X requires projection_pipeline")
    return norm


def _allocate(batch, memories, devices, plans, slots, ranks, arena_offset):
    cleanup = ExitStack()
    if arena_offset is not None:
        addresses = [memories[c].get_base_addr(coreid=k) + arena_offset for c, k in slots]
    else:
        alloc, cleanup = allocate_frames(
            batch,
            memories,
            [[slots[r][1] for r in row] for row in ranks],
            [[plans[r].extent for r in row] for row in ranks],
        )
        addresses = [None] * 80
        for row, allocated in zip(ranks, alloc, strict=True):
            for rank, address in zip(row, allocated, strict=True):
                addresses[rank] = address
    full = tuple(Endpoint(a, p.extent, c, k, devices[c]) for a, p, (c, k) in zip(addresses, plans, slots, strict=True))
    arenas = tuple(e.slice(0, p.size) for e, p in zip(full, plans, strict=True))
    return arenas, full, cleanup


def _writers(batch, writes, immutable):
    def write(ep, payload):
        if len(payload) != ep.nbytes:
            raise ValueError("weights physical span differs from encoded bytes")
        immutable.append(storage.region("W initial contents", ep.address, ep.nbytes))
        batch.input(indexer_exchange.operand(batch, ep), data=payload)

    def output(ep):
        writes.append(storage.region("weights output", ep.address, ep.nbytes))
        batch.output(indexer_exchange.operand(batch, ep))

    return write, output


def _validate_options(inputs, arena_offset, group_id):
    projection = inputs["mode"] == "projection_pipeline"
    if inputs["mode"] not in ("projection_pipeline", "sum_fixture"):
        raise ValueError("unknown weights mode")
    if arena_offset is not None and (type(arena_offset) is not int or arena_offset < 0 or arena_offset % 64):
        raise ValueError("weights requires an aligned nonnegative arena offset")
    kernel = inputs.get("kernel_id", 0)
    if type(kernel) is not int or not 0 <= kernel <= 0xFFFFFFFF or type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("invalid weights kernel or Group ID")
    return projection, kernel


def _projection_tables(arenas, plans, memories, devices, slots, partials, owner, write):
    def endpoint(rank, name, length):
        return arenas[rank].slice(plans[rank].offsets[name], length)

    order = [owner] + [r for r in range(L.RANKS) if r != owner]
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    pe0 = {s: 4 * i for i, s in enumerate(ordered)}
    bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    indices_bytes = struct.pack("<80I", *(pe0[slots[r]] for r in order))
    bufs = []
    for l_rank, r in enumerate(order):
        s = slots[r]
        wb = bases[s]
        src_off = partials[r].address.base - wb
        comm_off = endpoint(r, "comm", L.comm_bytes(r, owner)).address.base - wb
        notify_off = endpoint(r, "notify", 64).address.base - wb
        scratch, cnt = reqs.reduce_requirements(L.RANKS, l_rank, 1024, 4)
        dst_off = comm_off if l_rank == 0 else 0
        dst_bytes = 1024 if l_rank == 0 else 0
        scr_off = comm_off + (1024 if l_rank == 0 else 0)
        bufs.append(
            reqs.pack_buffer(
                src_off,
                1024,
                dst_off,
                dst_bytes,
                scr_off,
                scratch,
                notify_off if cnt else 0,
                cnt,
            )
        )
    table_payload = indices_bytes + b"".join(bufs)
    tables = [endpoint(r, "lanes", L.TABLE_BYTES) for r in range(L.RANKS)]
    for table in tables:
        write(table, table_payload)
    owner_reduced = endpoint(owner, "comm", 1024)
    reduced = [owner_reduced.slice(row * 128, 128) for row in range(8)]
    return tables, reduced


def prepare(
    worker,
    inputs,
    *,
    device_ids,
    placement=None,
    arena_offset=None,
    batch,
    source=None,
    norm_operands=None,
    group_id=3,
    binding_type=Prepared,
):
    devices = tuple(device_ids)
    projection, kernel = _validate_options(inputs, arena_offset, group_id)
    if batch.worker is not worker or ("input_source" in inputs and source is None):
        raise ValueError("weights requires validated inputs in this Worker batch")
    norm = _normalized(worker, batch, norm_operands, projection, source)
    memories = tuple(require_die(worker, devices))
    members, owner, slots, ranks = _locations(inputs, placement, norm)
    fixtures = inputs["fixtures"]
    if len(fixtures) != 80:
        raise ValueError("one logical input per member required")
    local = tuple(
        norm is not None
        and (norm[r].child, norm[r].core) == slots[r]
        and (source is None or source["shards"][r].get("row_stride_bytes", 128) == 128)
        for r in range(80)
    )
    if norm_operands is not None and not all(local):
        raise ValueError("weights requires local normalized-X for every projected rank")
    plans = tuple(
        L.frame(r, owner, devices[child], projection=projection, input_bytes=not local[r])
        for r, (child, _) in enumerate(slots)
    )
    arenas, full, cleanup = _allocate(batch, memories, devices, plans, slots, ranks, arena_offset)
    live = [(f"norm[{i}]", e) for i, e in enumerate(norm or ())]
    host_binding.validate(memories, devices, live=live, writes=[(f"weights[{i}]", e) for i, e in enumerate(full)])
    storage.preflight(worker, (storage.region("weights", e.address, e.nbytes) for e in full), disjoint=True)
    if arena_offset is not None:
        storage.begin_writes(worker, (storage.region("weights", e.address, e.nbytes) for e in full))
    writes = []

    immutable = []
    write, output = _writers(batch, writes, immutable)
    targets = []
    operands = []
    partials = []
    for r, (f, e, data) in enumerate(zip(plans, full, fixtures, strict=True)):
        write(e.slice(0, L.CONTROL.size), f.control())
        if projection:
            w = np.asarray(data["w"], dtype="<u2")
            if w.shape != (64, 32):
                raise ValueError("expected BF16 W[64,32]")
            write(e.slice(f.offsets["wt"], 4096), w.T.tobytes())
            target = norm[r].slice(0, 1024) if local[r] else e.slice(f.offsets["input"], 1024)
            if norm is None:
                x = np.asarray(data["x"], dtype="<u2")
                if x.shape != (8, 64):
                    raise ValueError("expected BF16 X[8,64]")
                write(target, x.tobytes())
            partial = e.slice(f.offsets["partial"], 1024)
            output(partial)
            operands.append(
                norm_operands[r].tensor
                if norm_operands is not None
                else target.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16)
            )
        else:
            target = e.slice(f.offsets["input"], 1024)
            write(target, np.ascontiguousarray(data, dtype="<f4").reshape(8, 32).tobytes())
            partial = target
            operands.append(target.tensor(shapes=(8, 32), dtype=DataType.FLOAT32))
        output(e.slice(f.offsets["comm"], L.comm_bytes(r, owner)))
        notify_ep = e.slice(f.offsets["notify"], 64)
        writes.append(storage.region("weights notify", notify_ep.address, notify_ep.nbytes))
        batch.workspace(indexer_exchange.operand(batch, notify_ep), data=0)
        targets.append(target)
        partials.append(partial)

    tables, reduced = _projection_tables(arenas, plans, memories, devices, slots, partials, owner, write)
    result = arenas[owner].slice(plans[owner].offsets["result"], 512)
    output(result)
    plan = None
    if source is not None:
        plan = _transport(batch, source, targets, devices, inputs.get("gather_kernel_id", 1))
    borrowed = ()
    if source is not None:
        borrowed = (row for shard in source["shards"] for row in _live_rows(shard))
    image = indexer_runtime.read_image(batch, immutable, exchanges=(plan,), borrowed=borrowed)
    return binding_type(
        worker,
        devices,
        slots,
        ranks,
        plans,
        arenas,
        full,
        _arguments(slots, ranks, arenas, operands, devices, kernel, group_id),
        tuple(targets),
        tuple(partials),
        tuple(reduced),
        result,
        tuple(tables),
        owner,
        tuple(writes),
        cleanup,
        batch=batch,
        image=image,
        publication=source["publication"] if source else None,
        transfers=plan,
        input_dependencies=source["dependencies"] if source else (),
    )
