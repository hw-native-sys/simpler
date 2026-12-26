# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source Q private wire packing and native deployment."""

import struct
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskHandle

from .....common import collective_reqs as reqs
from .....common import fixed_global_regions as storage
from .....common import indexer_exchange, indexer_runtime
from .....common.deployment import allocate_frames, core_lists, require_die
from .....common.frontend_plan import make_q_inputs as make_inputs
from .....common.frontend_plan import q_core_count as core_count
from .....common.frontend_plan import resident_roles
from .....common.tensor_transfer import Endpoint
from .....common.topology import COLUMNS, CORES, RETICLES, ROWS
from . import layout as L
from .qa_norm_input import validate_source, wait_for_source

__all__ = ["make_inputs", "core_count", "prepare", "GUARD", "NATIVE_FIELDS", "pack_initial_states"]


def placement_of(owner, cores):
    """Full die is device-major. Smaller scopes stay interleaved across four Devices."""
    if cores == CORES:
        return divmod(owner, ROWS * COLUMNS)
    return owner % RETICLES, owner // RETICLES


def owner_at(child, block, cores):
    if cores == CORES:
        return child * ROWS * COLUMNS + block
    return RETICLES * block + child


def validate_residents(cores, scope_owners, roles):
    if type(cores) is not int or cores < 1 or cores % RETICLES or cores > CORES:
        raise ValueError("Q resident owners must be a positive multiple of four, at most 120")
    owners = tuple(scope_owners)
    if len(owners) != cores or any(type(owner) is not int for owner in owners) or set(owners) != set(range(cores)):
        raise ValueError("Q scope requires a permutation of every resident owner")
    if any(type(role) is not int or not 0 <= role < cores for role in roles):
        raise ValueError("Q role falls outside the resident owner set")
    return owners


GUARD = 0xA5


def landing_spans(plan, phase, offset, count):
    """Yield logical offsets, padded destination offsets and contiguous lengths."""
    end = offset + count
    while offset < end:
        if phase == 0:
            boundary = plan.query_count * plan.qr_width
            physical = offset if offset < boundary else 64 * plan.qr_width + offset - boundary
            stop = min(end, boundary) if offset < boundary else end
        elif phase == 1:
            query_bytes = plan.q_width * 2
            query, within = divmod(offset, query_bytes)
            physical = query * 64 * 128 * 2 + within
            stop = min(end, (query + 1) * query_bytes)
        else:
            physical, stop = offset, end
        yield offset, physical, stop - offset
        offset = stop


def pack_initial_states(inputs, cores):
    """Pack logical arrays into the device ABI without computing expected outputs."""
    p = inputs["plan"]
    p.validate()
    q, k, _n = p.query_count, p.qr_width, p.q_width
    stride = inputs["phase_stride"]
    wp = inputs["weight_payload"]
    ws = inputs["weight_scales"]
    sine = inputs["sine"]
    cosine = inputs["cosine"]
    initial_sources = inputs["sources"]
    states = []
    for c in range(cores):
        qt = []  # QR shards are prequantized.
        bt = []
        for t in p.qb_tasks:
            if t.core == c:
                bt.extend((t.rows, (b, b + 64)) for b in range(t.channels[0], t.channels[1], 64))
        posts = [qi for qi, receivers in enumerate(p.li_receivers) if c in receivers]
        task_bytes = b"".join(struct.pack("<4I", *t.rows, *t.channels) for t in qt)
        task_bytes += b"".join(struct.pack("<4I", *rows, *channels) for rows, channels in bt)
        task_bytes += b"".join(struct.pack("<4I", qi, qi + 1, 0, p.heads) for qi in posts)
        header = struct.pack(
            "<10I",
            1,
            inputs["mode"],
            q,
            k,
            p.heads,
            inputs["quant_mode"],
            len(qt),
            len(bt),
            len(posts),
            stride,
        )
        wb = b"".join(wp[b:en].tobytes() for rows, (b, en) in bt)
        sb = b"".join(ws[b:en].tobytes() for rows, (b, en) in bt)
        destination = np.full(4 * stride, GUARD, np.uint8)
        destination[64 : 64 + 64 * k] = 0
        destination[64 + 64 * k : 64 + 64 * k + 64 * k // 32] = 127
        destination[stride + 64 : stride + 64 + q * 64 * 128 * 2] = 0
        record_bytes = np.full(128 + q * p.heads * 68, GUARD, np.uint8)
        rotates = inputs["mode"] and any(begin % 128 for _, (begin, _) in bt)
        transforms = inputs["mode"] and posts and inputs["quant_mode"] != 2
        initial = dict(
            header=header,
            tasks=task_bytes,
            source=initial_sources[c].tobytes(),
            destination=destination.tobytes(),
            qb_weights=wb,
            qb_scales=sb,
            sine=sine[:16].tobytes() if rotates or transforms else b"",
            cosine=cosine[:16].tobytes() if rotates else b"",
            hadamard=inputs["hadamard_transpose"].tobytes() if transforms else b"",
            records=record_bytes.tobytes(),
        )
        states.append(initial)
    return states


NATIVE_FIELDS = (
    "header",
    "tasks",
    "source",
    "destination",
    "qb_weights",
    "qb_scales",
    "sine",
    "cosine",
    "hadamard",
    "records",
)


@dataclass
class Binding:
    batch: object
    arguments: tuple
    fields: dict
    transfers: tuple
    placement: tuple
    inputs: dict
    qr_source: object
    input_dependencies: tuple
    allocations: tuple
    arenas: tuple
    writes: tuple
    image: storage.Image
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.batch,
            tuple(tuple(storage.arguments(args) for args in stage) for stage in self.arguments),
            tuple(self.fields.items()),
            self.transfers,
            self.arenas,
            tuple(tuple(row.items()) for row in self.allocations),
            self.writes,
            self.image,
            self.placement,
            self.input_dependencies,
        )

    def __post_init__(self):
        self.original = self._signature()

    def validate(self):
        if self._signature() != self.original:
            raise ValueError("Q changed its original physical arguments or gather order")
        self.image.require(self.batch.worker, 0)
        storage.preflight(self.batch.worker, self.writes)
        for delivery in self.transfers:
            if delivery is not None:
                storage.preflight(self.batch.worker, delivery.targets)

    def stages(self):
        qr, rope, latent, weight = self.transfers
        projection, post = self.arguments
        return dict(
            qr=indexer_runtime.arguments(qr),
            qb=projection,
            rope=indexer_runtime.arguments(rope),
            post=post,
            latent=indexer_runtime.arguments(latent),
            weight=indexer_runtime.arguments(weight),
        )


def _placement(inputs):
    cores = inputs.get("resident_cores", max(8, core_count(inputs)))
    owners = validate_residents(cores, inputs.get("scope_owners", range(cores)), resident_roles(inputs["plan"]))
    count = cores // 4
    logical_rank = {owner: rank for rank, owner in enumerate(owners)}
    return cores, count, owners, logical_rank


def _layout(initial, sizes, mode):
    projections, posts = struct.unpack_from("<2I", initial["header"], 28)
    fields = ("header", "tasks", "source", "qb_weights", "qb_scales", "sine", "cosine", "records", "destination")
    capacities = {
        "projection": projections * L.PROJECTION.size if mode else 0,
        **{k: sizes[k] for k in fields},
        "post": posts * L.POST.size if mode else 0,
        "hadamard": sizes["hadamard"],
    }
    offsets = {}
    extent = 0
    for name, size in capacities.items():
        offsets[name] = extent
        extent += (size + 63) // 64 * 64
    return offsets, extent


def _align_receivers(inputs, source, rows, owners):
    """Select the most QR-local sites without reassigning observed logical rows."""
    ids = {j.core for j in inputs["plan"].qb_tasks}
    sites = [placement_of(slot, len(owners)) for slot in owners]
    available = {}
    for shard in source["shards"]:
        e = shard["payload"]
        key = e.child, e.core
        available[key] = available.get(key, 0) + e.nbytes + shard["scale"].nbytes
    result = [list(row) for row in rows]
    for c, row in enumerate(rows):
        active = [b for i, (child, b) in enumerate(sites) if child == c and i in ids]
        ordered = sorted(range(len(row)), key=lambda b: (-available.get((c, row[b]), 0), b not in active, b))
        wanted = ordered[: len(active)]
        for left, right in zip(
            (b for b in active if b not in wanted), (b for b in wanted if b not in active), strict=True
        ):
            result[c][left], result[c][right] = row[right], row[left]
    return tuple(tuple(row) for row in result)


def _projected_offset(inputs, t, channel):
    return inputs["phase_stride"] + 64 + 2 * (t * inputs["plan"].q_width + channel)


def _controls(inputs, state, offsets):
    plan = inputs["plan"]
    projection_count, post_count = struct.unpack_from("<2I", state["header"], 28)
    if not inputs["mode"]:
        return b"", b""
    tasks = tuple(struct.iter_unpack("<4I", state["tasks"]))
    projected = []
    for j, (begin, end, channel, _) in enumerate(tasks[:projection_count]):
        rows = [
            offsets["source"] + _projected_offset(inputs, t, channel) if begin <= t < end else L.ABSENT
            for t in range(8)
        ]
        projected.append(
            L.projection(
                projection_count,
                plan.qr_width,
                channel,
                offsets["qb_weights"] + j * 64 * plan.qr_width,
                offsets["qb_scales"] + j * 64 * (plan.qr_width // 32),
                offsets["sine"],
                offsets["cosine"],
                rows,
            )
        )
    posts = [
        L.post(
            post_count,
            plan.heads,
            inputs["quant_mode"],
            t * 64 * 128 * 2,
            64 + t * plan.heads * 68,
            offsets["hadamard"] - offsets["post"],
            L.ABSENT,
            0,
            inputs["sine"][8, 0],
        )
        for t, _, _, _ in tasks[projection_count:]
    ]
    return b"".join(projected), b"".join(posts)


def _arguments(inputs, cores, rows, logical_rank, arenas, fields, offsets, kernel_id):
    p = inputs["plan"]
    projection = [[] for _ in range(4)]
    post = [[] for _ in range(4)]
    projectors = {t.core for t in p.qb_tasks if t.channels[1] > t.channels[0]}
    consumers = {r for group in p.li_receivers for r in group}
    for child in range(4):
        for block, core in enumerate(rows[child]):
            rank = logical_rank[owner_at(child, block, cores)]
            query = fields[rank, "destination"]
            if rank in projectors:
                codes = query.slice(64, 8 * p.qr_width)
                scales = query.slice(64 + 64 * p.qr_width, 8 * p.qr_width // 32)
                projection[child].append(
                    (
                        core,
                        arenas[rank].slice(0, offsets[rank]["records"]).tensor(),
                        codes.tensor(shapes=(8, p.qr_width)),
                        scales.tensor(shapes=(8, p.qr_width // 32)),
                    )
                )
            if rank in consumers:
                rope = query.slice(inputs["phase_stride"] + 64, p.query_count * 64 * 128 * 2)
                at = offsets[rank]["post"]
                config = arenas[rank].slice(at, arenas[rank].nbytes - at)
                post[child].append((core, fields[rank, "records"].tensor(), rope.tensor(), config.tensor()))
    return L.arguments((projection, post), kernel_id)


def _projection_writes(inputs, fields):
    if not inputs["mode"]:
        return
    plan = inputs["plan"]
    for task in plan.qb_tasks:
        begin, end = task.channels
        if end == begin:
            continue
        for row in range(*task.rows):
            offset = _projected_offset(inputs, row, begin)
            yield fields[task.core, "source"].slice(offset, 2 * (end - begin))
    size = plan.heads * 68
    for row, receivers in enumerate(plan.li_receivers):
        for rank in receivers:
            yield fields[rank, "records"].slice(64 + row * size, size)


def _routes(inputs, fields, phase, plan, qr):
    if phase == 0 and qr is not None:
        for rank in dict.fromkeys(t.core for t in inputs["plan"].qb_tasks):
            yield from _qr_moves(qr, fields[rank, "destination"], 64, 64 + 64 * 1280)
        return
    base = phase * inputs["phase_stride"] + 64
    for part in plan.segments:
        for logical, physical, length in landing_spans(inputs["plan"], phase, part.destination_offset, part.count):
            start = base + part.source_offset + logical - part.destination_offset
            source = fields[part.source, "source"].slice(start, length)
            target = fields[part.receiver, "destination"].slice(base + physical, length)
            yield source, target


def _qr_moves(qr, destination, code_offset, scale_offset):
    for shard in qr["shards"]:
        i = shard["row"] * 1280 + shard["column"]
        yield shard["payload"], destination.slice(code_offset + i, 128)
        yield shard["scale"], destination.slice(scale_offset + i // 32, 4)


def _host_panel(inputs):
    """Assemble the provided prequantized rows without regenerating any values."""
    p = inputs["plan"]
    codes = np.zeros((8, p.qr_width), "u1")
    scales = np.full((8, p.qr_width // 32), 127, "u1")
    for task in p.qr_tasks:
        b, e = task.channels
        raw = inputs["sources"][task.core]
        for r in range(*task.rows):
            a = 64 + r * p.qr_width + b
            codes[r, b:e] = raw[a : a + e - b]
            a = 64 + p.query_count * p.qr_width + (r * p.qr_width + b) // 32
            scales[r, b // 32 : e // 32] = raw[a : a + (e - b) // 32]
    return codes.tobytes(), scales.tobytes()


def _initialize(batch, arenas, payloads, outputs):
    """Keep the tested guard image intact outside exact runtime destinations."""
    immutable = []
    by_core = {}
    for ep in outputs:
        by_core.setdefault((ep.child, ep.core), []).append((ep.address.base, ep.address.base + ep.nbytes))
    for ep, raw in zip(arenas, payloads, strict=True):
        cursor = ep.address.base
        end = cursor + ep.nbytes
        bounds = sorted(by_core.get((ep.child, ep.core), ()))
        for left, right in (*bounds, (end, end)):
            if left < cursor or right > end:
                raise ValueError("overlapping or out-of-range Q runtime writes")
            if cursor < left:
                offset = cursor - ep.address.base
                field = ep.slice(offset, left - cursor)
                batch.input(indexer_exchange.operand(batch, field), data=bytes(raw[offset : offset + field.nbytes]))
                immutable.append(storage.region("Q immutable", field.address, field.nbytes))
            cursor = right
    return immutable


def _resident_source(inputs, memories, devices, cores, owners, rows, placement, pending, arena_offset):
    qr = None
    if "qr_source" in inputs:
        if inputs["plan"].qr_width != 1280 or inputs["mode"] != 1:
            raise ValueError("QR input requires arithmetic mode and width1280")
        qr = validate_source(
            memories, inputs["qr_source"], inputs["plan"].query_count, members=range(cores), device_ids=devices
        )
        if type(qr["ready_after_task"]) is int and not pending:
            raise ValueError("pending QR requires its actual native producer")
        if placement is None:
            rows = _align_receivers(inputs, qr, rows, owners)
    if type(arena_offset) is not int or arena_offset < 0 or arena_offset % 64:
        raise ValueError("Q private arena offset must be nonnegative and 64-byte aligned")
    occupied = {}
    for _, ep in () if qr is None else qr["allocations"]:
        root = memories[ep.child].get_base_addr(coreid=ep.core)
        at = ep.address.base - root.base
        occupied.setdefault((ep.child, ep.core), []).append((at, at + ep.nbytes))

    return qr, rows, occupied


def prepare(batch, inputs, *, device_ids, arena_offset=0x10000, placement=None, qa=None, producer=None):
    """Bind the standalone observable route images and any actual projection roles."""
    if inputs["quant_mode"] not in (0, 1, 2):
        raise ValueError("unknown Q quantization profile")
    devices = tuple(device_ids)
    memories = tuple(require_die(batch.worker, devices))
    cores, count, owners, logical_rank = _placement(inputs)
    rows = core_lists(placement, count)
    qr, rows, occupied = _resident_source(
        inputs, memories, devices, cores, owners, rows, placement, qa is not None or producer is not None, arena_offset
    )
    states = pack_initial_states(inputs, cores)
    sizes = {name: max(128, *(len(s[name]) for s in states)) for name in NATIVE_FIELDS}
    fields, offsets = {}, {}
    locations, arenas, allocations, payloads = [], [], [], []
    panel = _host_panel(inputs) if inputs["mode"] and qr is None else None
    receiving = {t.core for t in inputs["plan"].qb_tasks}
    for rank, initial in enumerate(states):
        child, block = placement_of(owners[rank], cores)
        core = rows[child][block]
        locations.append((child, core, devices[child]))
        off, extent = _layout(initial, sizes, inputs["mode"])
        offsets[rank] = off
        start = arena_offset
        for left, right in sorted(occupied.get((child, core), ())):
            if start + extent <= left:
                break
            if start < right and left < start + extent:
                start = (right + 63) // 64 * 64
        base = memories[child].get_base_addr(coreid=core) + start
        arenas.append(Endpoint(base, extent, child, core, devices[child]))
        allocations.append(
            dict(owner=rank, child=child, core=core, device=devices[child], address=base.base, bytes=extent)
        )
        payload = bytearray(extent)
        for name in NATIVE_FIELDS:
            data = initial[name]
            payload[off[name] : off[name] + len(data)] = data
            fields[rank, name] = arenas[-1].slice(off[name], sizes[name])
        projection, post = _controls(inputs, initial, off)
        payload[: len(projection)] = projection
        payload[off["post"] : off["post"] + len(post)] = post
        if panel is not None and rank in receiving:
            begin = off["destination"] + 64
            for at, data in zip((begin, begin + 64 * inputs["plan"].qr_width), panel, strict=True):
                payload[at : at + len(data)] = data
        payloads.append(payload)
    storage.begin_writes(batch.worker, (storage.region("Q arena", e.address, e.nbytes) for e in arenas))
    kernel = inputs.get("kernel_id", 0)
    gather = inputs.get("gather_kernel_id", 1)
    arguments = (
        _arguments(inputs, cores, rows, logical_rank, arenas, fields, offsets, kernel)
        if inputs["mode"]
        else (indexer_runtime.empty(), indexer_runtime.empty())
    )
    transfers = []
    outputs = list(_projection_writes(inputs, fields))
    for e in outputs:
        batch.output(indexer_exchange.operand(batch, e))
    members = tuple((c, k) for c, k, _ in locations)
    for phase, plan in enumerate(inputs["plan"].exchanges()):
        moves = () if phase == 0 and panel is not None else tuple(_routes(inputs, fields, phase, plan, qr))
        outputs.extend(target for _, target in moves)
        sites = set(members) | {(e.child, e.core) for pair in moves for e in pair}
        transfers.append(
            indexer_exchange.prepare(
                batch, moves, device_ids=devices, kernel=gather, group=4 + phase, members=tuple(sites)
            )
        )
    writes = tuple(storage.region("Q target", e.address, e.nbytes) for e in outputs)
    storage.preflight(batch.worker, writes, disjoint=True)
    immutable = _initialize(batch, arenas, payloads, outputs)
    borrowed = operands = ()
    if producer is not None:
        borrowed = (src for src, _ in producer.transfers)
    elif qa is not None:
        operands = (ep for group in qa.inputs.values() for ep in group.values())
    elif qr is not None:
        borrowed = (shard[name] for shard in qr["shards"] for name in ("payload", "scale"))
    image = indexer_runtime.read_image(
        batch, immutable, exchanges=(*transfers, producer), borrowed=borrowed, operands=operands
    )
    ready = qr["ready_after_task"] if qr is not None else None
    dependencies = (ready,) if isinstance(ready, TaskHandle) else ()
    return Binding(
        batch,
        arguments,
        fields,
        tuple(transfers),
        tuple(locations),
        inputs,
        qr,
        dependencies,
        tuple(allocations),
        tuple(arenas),
        writes,
        image,
    )


@dataclass
class Projection:
    arguments: tuple
    allocations: tuple
    frames: dict
    tables: dict
    inputs: tuple
    endpoints: dict
    operands: dict
    cleanup: object
    readonly: tuple
    send_plans: tuple


def _operand(batch, ep, *, shapes=None, dtype=DataType.UINT8):
    return batch.view(ep.tensor(shapes=shapes, dtype=dtype), child=ep.child, core=ep.core, address=ep.address)


def _post_group(arguments, post_group, post, devices, active):
    if type(post_group) is not int or not 0 <= post_group < 8 or any(len(row) != 30 for row in post):
        raise ValueError("Indexer Post requires all 120 Cores, including send-only participants")
    for child, args in enumerate(arguments[1]):
        receivers = sum(1 << k for c, k in active.values() if c == child)
        for value in (post_group, *devices, receivers):
            args.add_scalar(value)


def _bind_post_rows(batch, memories, devices, active, frames, halves, result, inputs, cleanup, fused_q):  # noqa: PLR0912, PLR0915
    mode = inputs["quant_mode"]
    transform = mode != 2
    home = (result.child, result.core)
    readonly = []

    def write(frame, name, payload):
        ep = frame.endpoint(name)
        readonly.append(ep)
        batch.input(_operand(batch, ep), data=payload)

    tables = {}
    endpoints = {"scan_q": {}, "scan_weights": {}}
    operands = {key: {} for key in endpoints}
    transfers = []
    post_meta = []
    for key, (c, k) in sorted(active.items()):
        t, _ = key
        f = frames[c, k]
        rope_ep = f.endpoint("rope")
        peers = []
        for idx, src in enumerate(halves):
            if src is f:
                continue
            src_ep = src.half(t)
            peers.append(src_ep)
            transfers.append(
                (src_ep.child, src_ep.core, src_ep.address, 0, c, k, rope_ep.address, f.half_bytes * idx, f.half_bytes)
            )
        w = result.slice(t * 64, 64)
        if (c, k) != home:
            peers.append(w)
            dst_w = f.endpoint("weight_row")
            transfers.append((w.child, w.core, w.address, 0, c, k, dst_w.address, 0, 64))
            w = dst_w
        record = f.endpoint("record")
        endpoints["scan_q"][key] = record
        endpoints["scan_weights"][key] = w
        operands["scan_q"][key] = _operand(batch, record, shapes=(1, 2176))
        operands["scan_weights"][key] = _operand(batch, w, shapes=(1, 32), dtype=DataType.BFLOAT16)
        for views in operands.values():
            batch.indirect_input(views[key])
        write(f, "post_ctl", f.post_control(L.FUSED_Q if fused_q else mode, inputs["sine"][8, 0]))
        if fused_q:
            write(f, "angles", inputs["sine"][t].tobytes() + inputs["cosine"][t].tobytes())
        if transform:
            readonly.append(f.endpoint("rope_tail"))
            batch.input(_operand(batch, f.endpoint("rope_tail")), data=0)
            write(f, "hadamard", inputs["hadamard_transpose"].tobytes())
        tables[key] = tuple(peers)
        ctl = f.arena.slice(f.offsets["post_ctl"], L.POST.size + f.sizes.get("hadamard", 0) + f.sizes.get("angles", 0))
        payload = f.arena.slice(f.payload_start, f.payload_size)
        post_meta.append((c, k, payload.tensor(), ctl.tensor()))
    metadata = []
    slots = tuple((c, k) for c in range(4) for k in range(30))
    ordered = sorted(slots, key=lambda s: (devices[s[0]], s[1]))
    ranks = {s: i for i, s in enumerate(ordered)}
    pe0 = {s: 4 * i for i, s in enumerate(ordered)}
    bases = {(c, k): memories[c].get_base_addr(coreid=k).base for c, k in slots}
    plan_rows = tuple(tuple(range(30)) for _ in range(4))

    qb_by_dev = [[] for _ in range(4)]
    for idx, src in enumerate(halves):
        qb_by_dev[src.arena.child].append((idx, src))
    active_by_tok = [[] for _ in range(8)]
    active_info = {}
    for (t, stripe), site in sorted(active.items()):
        active_by_tok[t].append(site)
        f = frames[site]
        active_info[site] = (
            t,
            f.endpoint("rope").address.base,
            0 if site == home else f.endpoint("weight_row").address.base,
            0 if site == home else 1,
        )

    use_hierarchical = (
        len(halves) == 64
        and all(len(row) == 16 for row in qb_by_dev)
        and bool(active)
        and all(len(row) <= 15 for row in active_by_tok)
    )

    if use_hierarchical:
        hb = halves[0].half_bytes
        block_bytes = 8 * hb
        packet_bytes = 64 * hb + 64
        gather_groups = {}
        gather_indices_logical = {}
        reps = {}
        for c in range(4):
            for g in range(2):
                tok = 2 * c + g
                chunk = qb_by_dev[c][8 * g : 8 * (g + 1)]
                act_set = set(active_by_tok[tok])
                rep_pos = next((i for i, (_, f) in enumerate(chunk) if (f.arena.child, f.arena.core) in act_set), 0)
                ordered_chunk = [chunk[rep_pos]] + [item for i, item in enumerate(chunk) if i != rep_pos]
                gather_groups[tok] = [(f.arena.child, f.arena.core) for _, f in ordered_chunk]
                gather_indices_logical[tok] = [idx for idx, _ in ordered_chunk]
                reps[tok] = gather_groups[tok][0]
        rep_list = [reps[t] for t in range(8)]
        half_map_bytes = bytes(idx for t in range(8) for idx in gather_indices_logical[t])
        if home in rep_list:
            home_tok = rep_list.index(home)
            scatter_order = [home] + [rep_list[t] for t in range(8) if t != home_tok]
            w_scatter_tok = bytes([home_tok] + [t for t in range(8) if t != home_tok] + [0xFF])
        else:
            scatter_order = [home, *rep_list]
            w_scatter_tok = bytes([0xFF, *range(8)])
        scatter_n = len(scatter_order)

        bcast_groups = {}
        for tok in range(8):
            if not active_by_tok[tok]:
                continue
            rep = reps[tok]
            if rep in active_by_tok[tok]:
                bcast_groups[tok] = ([rep] + [s for s in active_by_tok[tok] if s != rep], True)
            else:
                bcast_groups[tok] = ([rep, *active_by_tok[tok]], False)

        site_gather = {s: (tok, r_idx) for tok, ms in gather_groups.items() for r_idx, s in enumerate(ms)}
        site_rep = {rep: tok for tok, rep in reps.items()}
        site_scatter = {s: s_idx for s_idx, s in enumerate(scatter_order)}
        site_bcast = {s: [] for s in slots}
        for tok, (ms, rep_is_act) in sorted(bcast_groups.items()):
            for b_rank, s in enumerate(ms):
                site_bcast[s].append((tok, b_rank, len(ms), rep_is_act))
        assert all(len(v) <= 2 for v in site_bcast.values())

        hdr_len = reqs.align_up(2312, 64)
        ws_layout = {}
        n_layout = {}
        total_sizes = {}
        for s in slots:
            cursor = hdr_len
            pack_rel = gd_rel = as_rel = ad_rel = ps_rel = pd_rel = ws_rel = g_scr_rel = s_scr_rel = w_dummy_rel = 0
            g_scr = s_scr = g_cnt = a2a_cnt = s_cnt = 0
            if s in site_gather:
                _, g_rank = site_gather[s]
                pack_rel = cursor
                cursor = reqs.align_up(cursor + block_bytes, 64)
                g_scr, g_cnt = reqs.gather_requirements(8, g_rank, block_bytes)
                if g_scr:
                    g_scr_rel = cursor
                    cursor = reqs.align_up(cursor + g_scr, 64)
            if s in site_rep:
                gd_rel = cursor
                cursor = reqs.align_up(cursor + 8 * block_bytes, 64)
                as_rel = cursor
                cursor = reqs.align_up(cursor + packet_bytes, 64)
                ad_rel = cursor
                cursor = reqs.align_up(cursor + 8 * block_bytes, 64)
                ps_rel = cursor
                cursor = reqs.align_up(cursor + packet_bytes, 64)
                _, a2a_cnt = reqs.alltoall_requirements(8, site_rep[s], block_bytes)
            if s == home:
                ws_rel = cursor
                cursor = reqs.align_up(cursor + scatter_n * 64, 64)
                if home not in rep_list:
                    w_dummy_rel = cursor
                    cursor = reqs.align_up(cursor + 64, 64)
            if s in site_scatter:
                s_scr, s_cnt = reqs.scatter_requirements(scatter_n, site_scatter[s], 64)
                if s_scr:
                    s_scr_rel = cursor
                    cursor = reqs.align_up(cursor + s_scr, 64)
            if s in active_info:
                pd_rel = cursor
                cursor = reqs.align_up(cursor + packet_bytes, 64)
            ws_len = cursor - hdr_len
            n_cursor = cursor
            g_n_rel = a2a_n_rel = s_n_rel = 0
            if g_cnt:
                g_n_rel = n_cursor
                n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(g_cnt), 64)
            if a2a_cnt:
                a2a_n_rel = n_cursor
                n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(a2a_cnt), 64)
            if s_cnt:
                s_n_rel = n_cursor
                n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(s_cnt), 64)
            b_n_rels = {}
            for tok, b_rank, b_sz, _ in site_bcast[s]:
                _, b_cnt = reqs.broadcast_requirements(b_sz, b_rank, packet_bytes) if b_sz >= 2 else (0, 0)
                if b_cnt:
                    b_n_rels[tok] = (n_cursor, b_cnt)
                    n_cursor = reqs.align_up(n_cursor + reqs.counter_bytes(b_cnt), 64)
                else:
                    b_n_rels[tok] = (0, 0)
            n_len = max(64, n_cursor - cursor)
            ws_layout[s] = (
                pack_rel,
                gd_rel,
                as_rel,
                ad_rel,
                ps_rel,
                pd_rel,
                ws_rel,
                g_scr_rel,
                g_scr,
                s_scr_rel,
                s_scr,
                w_dummy_rel,
                ws_len,
            )
            n_layout[s] = (g_n_rel, g_cnt, a2a_n_rel, a2a_cnt, s_n_rel, s_cnt, b_n_rels, cursor, n_len)
            total_sizes[s] = cursor + n_len

        plan_sizes = tuple(tuple(total_sizes[c, k] for k in range(30)) for c in range(4))
        plan_wins, plan_cleanup = allocate_frames(batch, memories, plan_rows, plan_sizes)
        addrs = {(c, k): plan_wins[c][k] for c in range(4) for k in range(30)}

        gather_blobs = {}
        for tok, ms in gather_groups.items():
            idx_b = struct.pack("<8I", *(pe0[m] for m in ms))
            bufs_b = []
            for g_rank, m in enumerate(ms):
                wb = bases[m]
                pb = addrs[m].base - wb
                pack_rel, gd_rel, _, _, _, _, _, g_scr_rel, g_scr, _, _, _, _ = ws_layout[m]
                g_n_rel, g_cnt, *_ = n_layout[m]
                bufs_b.append(
                    reqs.pack_buffer(
                        pb + pack_rel,
                        block_bytes,
                        pb + gd_rel if g_rank == 0 else 0,
                        8 * block_bytes if g_rank == 0 else 0,
                        pb + g_scr_rel if g_scr else 0,
                        g_scr,
                        pb + g_n_rel if g_cnt else 0,
                        g_cnt,
                    )
                )
            gather_blobs[tok] = idx_b + b"".join(bufs_b)

        a2a_blob = struct.pack("<8I", *(pe0[m] for m in rep_list)) + b"".join(
            reqs.pack_buffer(
                addrs[m].base - bases[m] + ws_layout[m][2],
                8 * block_bytes,
                addrs[m].base - bases[m] + ws_layout[m][3],
                8 * block_bytes,
                0,
                0,
                addrs[m].base - bases[m] + n_layout[m][2],
                n_layout[m][3],
            )
            for m in rep_list
        )

        s_idx_b = struct.pack("<9I", *([pe0[m] for m in scatter_order] + [0] * (9 - scatter_n)))
        s_bufs_b = []
        for s_rank, m in enumerate(scatter_order):
            wb = bases[m]
            pb = addrs[m].base - wb
            _, _, _, _, ps_rel, _, ws_rel, _, _, s_scr_rel, s_scr, w_dummy_rel, _ = ws_layout[m]
            _, _, _, _, s_n_rel, s_cnt, *_ = n_layout[m]
            dst_off = pb + w_dummy_rel if (s_rank == 0 and home not in rep_list) else pb + ps_rel + 64 * hb
            s_bufs_b.append(
                reqs.pack_buffer(
                    pb + ws_rel if s_rank == 0 else 0,
                    scatter_n * 64 if s_rank == 0 else 0,
                    dst_off,
                    64,
                    pb + s_scr_rel if s_scr else 0,
                    s_scr,
                    pb + s_n_rel if s_cnt else 0,
                    s_cnt,
                )
            )
        while len(s_bufs_b) < 9:
            s_bufs_b.append(bytes(32))
        scatter_blob = s_idx_b + b"".join(s_bufs_b)

        bcast_blobs = {}
        for tok, (ms, rep_is_act) in bcast_groups.items():
            if len(ms) < 2:
                bcast_blobs[tok] = bytes(64 + 512)
                continue
            idx_b = struct.pack("<16I", *([pe0[m] for m in ms] + [0] * (16 - len(ms))))
            bufs_b = []
            for b_rank, m in enumerate(ms):
                wb = bases[m]
                pb = addrs[m].base - wb
                _, _, as_rel, _, ps_rel, pd_rel, *_ = ws_layout[m]
                b_n_rel, b_cnt = n_layout[m][6][tok]
                if b_rank == 0:
                    dst_off = pb + pd_rel if rep_is_act else pb + as_rel
                    bufs_b.append(reqs.pack_buffer(pb + ps_rel, packet_bytes, dst_off, packet_bytes, 0, 0, 0, 0))
                else:
                    bufs_b.append(reqs.pack_buffer(0, 0, pb + pd_rel, packet_bytes, 0, 0, pb + b_n_rel, b_cnt))
            while len(bufs_b) < 16:
                bufs_b.append(bytes(32))
            bcast_blobs[tok] = idx_b + b"".join(bufs_b)

        qb_frame_by_site = {(f.arena.child, f.arena.core): f for f in halves}
        plans = []
        for c in range(4):
            plans.append([])
            for k in range(30):
                s = (c, k)
                a = addrs[s]
                pack_rel, gd_rel, as_rel, ad_rel, ps_rel, pd_rel, ws_rel, _, _, _, _, _, ws_len = ws_layout[s]
                _, _, _, _, _, _, _, n_start, n_len = n_layout[s]
                in_g = 1 if s in site_gather else 0
                is_r = 1 if s in site_rep else 0
                in_s = 1 if s in site_scatter else 0
                is_wh = 1 if s == home else 0
                is_rec = 1 if s in active_info else 0
                _, dst_rope, dst_w, copy_w = active_info[s] if is_rec else (0, 0, 0, 0)
                bs = site_bcast[s]
                b_cnt_s = len(bs)
                b_toks = [bs[i][0] if i < b_cnt_s else 0 for i in range(2)]
                b_szs = [bs[i][2] if i < b_cnt_s else 0 for i in range(2)]
                b_loc = [1 if (i < b_cnt_s and bs[i][2] == 1) else 0 for i in range(2)]
                b_descs = [bcast_blobs[bs[i][0]] if i < b_cnt_s else bytes(576) for i in range(2)]
                if in_g:
                    qf = qb_frame_by_site[s]
                    src_addrs = [qf.half(t).address.base if t in qf.outputs else 0 for t in range(8)]
                else:
                    src_addrs = [0] * 8
                hdr = (
                    struct.pack(
                        "<24I11Q",
                        1,
                        hb,
                        in_g,
                        is_r,
                        in_s,
                        scatter_n if in_s else 0,
                        is_wh,
                        is_rec,
                        copy_w,
                        pack_rel,
                        gd_rel,
                        as_rel,
                        ad_rel,
                        ps_rel,
                        pd_rel,
                        ws_rel,
                        b_cnt_s,
                        *b_toks,
                        *b_szs,
                        *b_loc,
                        0,
                        *src_addrs,
                        result.address.base if is_wh else 0,
                        dst_rope,
                        dst_w,
                    )
                    + (half_map_bytes if is_r else bytes(64))
                    + (w_scatter_tok if is_wh else bytes(9))
                    + bytes(3)
                    + (gather_blobs[site_gather[s][0]] if in_g else bytes(288))
                    + (a2a_blob if is_r else bytes(288))
                    + (scatter_blob if in_s else bytes(324))
                    + b"".join(b_descs)
                )
                metadata.append(Endpoint(a, hdr_len, c, k, devices[c]))
                batch.input(
                    batch.view(a.tensor((hdr_len,), DataType.UINT8), address=a, child=c, core=k),
                    data=hdr.ljust(hdr_len, b"\0"),
                )
                if ws_len:
                    wa = a + hdr_len
                    batch.workspace(batch.view(wa.tensor((ws_len,), DataType.UINT8), address=wa, child=c, core=k))
                na = a + n_start
                batch.workspace(batch.view(na.tensor((n_len,), DataType.UINT8), address=na, child=c, core=k), data=0)
                plans[c].append(a.tensor((total_sizes[s],), DataType.UINT8))
    else:
        outgoing = Counter((t[0], t[1]) for t in transfers if t[-1])
        lengths = {s: (16 + 20 * outgoing[s] + 63) & ~63 for s in slots}
        plan_sizes = tuple(tuple(lengths[c, k] + 64 for k in range(30)) for c in range(4))
        plan_wins, plan_cleanup = allocate_frames(batch, memories, plan_rows, plan_sizes)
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
        plans = []
        for c in range(4):
            plans.append([])
            for k in range(30):
                s = (c, k)
                n, a, cnt_a = lengths[s], addrs[s], notify[s]
                no = cnt_a.base - bases[s] if incoming[s] else 0
                payload = struct.pack("<4I", 0, len(sends[s]), no, incoming[s]) + b"".join(
                    struct.pack("<5I", *x) for x in sends[s]
                )
                metadata.append(Endpoint(a, n, c, k, devices[c]))
                batch.input(
                    batch.view(a.tensor((n,), DataType.UINT8), address=a, child=c, core=k), data=payload.ljust(n, b"\0")
                )
                batch.workspace(batch.view(cnt_a.tensor((64,), DataType.UINT8), address=cnt_a, child=c, core=k), data=0)
                plans[c].append(a.tensor((n + 64,), DataType.UINT8))
    readonly.extend(metadata)
    by_site = {(ep.child, ep.core): ep for ep in metadata}
    tables = {key: (by_site[site], tables[key]) for key, site in active.items()}
    cleanup.callback(plan_cleanup.pop_all().close)
    post = [[] for _ in devices]
    for c, k, payload_t, ctl_t in post_meta:
        post[c].append((k, payload_t, plans[c][k], ctl_t))
    # Every sender must participate, even when its own Scan stripe has no live rows.
    receivers = set(active.values())
    for (c, k), ep in by_site.items():
        if (c, k) not in receivers:
            counter = (ep.address + ep.nbytes).tensor((64,), DataType.UINT8)
            post[c].append((k, counter, plans[c][k], ep.tensor()))
    return tables, endpoints, operands, post, readonly, tuple(metadata)


def prepare_rows(batch, inputs, *, device_ids, qr, active, weights, post_group, fused_q=False):
    """Reserve the shared producer/consumer fields selected by the real QR and Scan roles."""
    devices = tuple(device_ids)
    memories = require_die(batch.worker, devices)
    mode = inputs["quant_mode"]
    transform = mode != 2
    ranks = {(x.child, x.core): i for i, (x, _) in enumerate(qr)}
    if len(qr) != len(ranks) or len(qr) != 64:
        raise ValueError("Q requires exactly 64 physical QR receivers")
    sites = {site: key for key, site in active.items()}
    if len(sites) != len(active):
        raise ValueError("Q needs a different Core for each active Scan record")
    tokens = sorted({key[0] for key in active})
    result = weights.weight
    home = (result.child, result.core)
    frames = {
        p: L.Frame(ranks.get(p), sites.get(p), tokens, local_weight=p == home, transform=transform, fused_q=fused_q)
        for p in sorted(ranks.keys() | sites.keys())
    }
    rows = [[k for c, k in frames if c == child] for child in range(4)]
    sizes = [[frames[child, k].extent for k in row] for child, row in enumerate(rows)]
    allocations, cleanup = allocate_frames(batch, memories, rows, sizes)
    for c, row in enumerate(rows):
        for k, address in zip(row, allocations[c], strict=True):
            f = frames[c, k]
            f.arena = Endpoint(address, f.extent, c, k, devices[c])
            for name in ("other", "rope", "record", "weight_row"):
                if name in f.offsets:
                    batch.output(_operand(batch, f.endpoint(name)))

    readonly = []

    def write(frame, name, payload):
        ep = frame.endpoint(name)
        readonly.append(ep)
        batch.input(_operand(batch, ep), data=payload)

    projecting = [[] for _ in devices]
    halves = []
    for j, (x, sx) in enumerate(qr):
        f = frames[x.child, x.core]
        halves.append(f)
        write(f, "qb_ctl", f.projection_control())
        write(f, "weight", inputs["weight_payload"][64 * j : 64 * (j + 1)].tobytes())
        write(f, "scales", inputs["weight_scales"][64 * j : 64 * (j + 1)].tobytes())
        if j % 2 and not fused_q:
            for name in ("sine", "cosine"):
                write(f, name, inputs[name][:16].tobytes())
        projecting[x.child].append((x.core, f.arena.slice(0, f.qb_extent).tensor(), x.tensor, sx.tensor))

    tables, endpoints, operands, post, post_readonly, send_plans = _bind_post_rows(
        batch, memories, devices, active, frames, halves, result, inputs, cleanup, fused_q
    )
    readonly.extend(post_readonly)
    arguments = L.arguments((projecting, post), inputs["kernel_id"])
    _post_group(arguments, post_group, post, devices, active)
    return Projection(
        arguments,
        tuple(f.arena for f in frames.values()),
        frames,
        tables,
        tuple(qr),
        endpoints,
        operands,
        cleanup,
        tuple(readonly),
        send_plans,
    )


def _packet_jobs(inputs, memories, devices, placement):
    plan = inputs["plan"].validate()
    if (
        plan.query_count != 1
        or plan.qr_width != 1280
        or plan.heads != 32
        or len(plan.qb_tasks) != 32
        or {t.channels for t in plan.qb_tasks} != {(i, i + 128) for i in range(0, 4096, 128)}
        or any(t.rows != (0, 1) for t in plan.qb_tasks)
    ):
        raise ValueError("LI requires one token and thirty-two complete K1280 heads")
    count = len(inputs["sources"])
    validate_residents(count, range(count), resident_roles(plan))
    rows = core_lists(placement, count // 4)
    positions = []
    for owner in range(count):
        c, b = placement_of(owner, count)
        positions.append((c, rows[c][b]))
    receivers = plan.li_receivers[0]
    producer = inputs.get("qr_source")
    qr = None
    available = {}
    if producer is not None:
        wait_for_source(producer)
        qr = validate_source(memories, producer, 1, members=range(count), device_ids=devices)
        for shard in qr["shards"]:
            e = shard["payload"]
            site = e.child, e.core
            available[site] = available.get(site, 0) + e.nbytes + shard["scale"].nbytes
    requested = {t.core for t in plan.qb_tasks}

    def price(rank):
        saved = available.get(positions[rank], 0) + 256 * int(rank in receivers)
        return -saved, rank not in requested, rank

    selected = sorted(sorted(range(count), key=price)[: len(plan.qb_tasks)])
    jobs = dict(zip(selected, plan.qb_tasks, strict=True))
    return positions, receivers, jobs, qr


def _packet_fields(batch, memories, devices, positions, jobs, receivers, transform):
    layouts = {}
    for rank in sorted(jobs.keys() | set(receivers)):
        sizes = {}
        if rank in jobs:
            sizes.update(projection=128, weight=163840, scales=5120, sine=4096, cosine=4096)
            if rank not in receivers:
                sizes["out"] = 256
        if rank in receivers:
            sizes["rope"] = 16384 if transform else 8192
        if rank in jobs:
            sizes["qr"] = 10560
        if rank in receivers:
            sizes.update(post=64 + (32768 if transform else 0), records=2176)
        layouts[rank] = sizes
    ids = tuple(tuple(i for i in layouts if positions[i][0] == c) for c in range(4))
    sites = tuple(tuple(positions[i][1] for i in row) for row in ids)
    sizes = tuple(tuple(sum(layouts[i].values()) for i in row) for row in ids)
    allocated, _ = allocate_frames(batch, memories, sites, sizes)
    arenas, fields = {}, {}
    metadata = []
    for c, row in enumerate(ids):
        for i, base in zip(row, allocated[c], strict=True):
            k = positions[i][1]
            arena = Endpoint(base, sum(layouts[i].values()), c, k, devices[c])
            arenas[i] = arena
            metadata.append(dict(owner=i, child=c, core=k, device=devices[c], address=base.base, bytes=arena.nbytes))
            cursor = 0
            for name, n in layouts[i].items():
                fields[i, name] = arena.slice(cursor, n)
                cursor += n

    return arenas, fields, metadata


def prepare_packet(batch, inputs, *, device_ids, placement=None, kernel=0, gather=1):
    """Bind one LI token, retaining just the complete-head jobs and their three packet readers."""
    devices = tuple(device_ids)
    memories = require_die(batch.worker, devices)
    positions, receivers, jobs, qr = _packet_jobs(inputs, memories, devices, placement)
    arenas, fields, metadata = _packet_fields(
        batch, memories, devices, positions, jobs, receivers, inputs["quant_mode"] != 2
    )

    readonly = []

    def write(ep, raw):
        readonly.append(ep)
        batch.input(indexer_exchange.operand(batch, ep), data=raw)

    def zero(ep):
        readonly.append(ep)
        batch.input(indexer_exchange.operand(batch, ep), data=0)

    def relative(i, ep):
        return ep.address.base - arenas[i].address.base

    projection = [[] for _ in devices]
    post = [[] for _ in devices]
    inputs_to_deliver = []
    halves = []
    runtime = []
    host = _host_panel(inputs) if qr is None else None
    for rank, task in jobs.items():
        c, k = positions[rank]
        b, e = task.channels
        base = arenas[rank]
        destination = fields[rank, "rope"].slice(2 * b, 256) if rank in receivers else fields[rank, "out"]
        halves.append((b, destination))
        runtime.append(destination)
        write(fields[rank, "weight"], inputs["weight_payload"][b:e].tobytes())
        write(fields[rank, "scales"], inputs["weight_scales"][b:e].tobytes())
        for name in ("sine", "cosine"):
            write(fields[rank, name], inputs[name][:16].tobytes())
        controls = []
        for half in range(2):
            controls.append(
                L.projection(
                    2,
                    1280,
                    b + half * 64,
                    relative(rank, fields[rank, "weight"]) + half * 81920,
                    relative(rank, fields[rank, "scales"]) + half * 2560,
                    relative(rank, fields[rank, "sine"]),
                    relative(rank, fields[rank, "cosine"]),
                    [relative(rank, destination) + 128 * half, *([L.ABSENT] * 7)],
                )
            )
        write(fields[rank, "projection"], b"".join(controls))
        operand = fields[rank, "qr"]
        if qr is not None:
            inputs_to_deliver.extend(_qr_moves(qr, operand, 0, 10240))
            zero(operand.slice(1280, 7 * 1280))
            write(operand.slice(10240 + 40, 7 * 40), bytes([127]) * (7 * 40))
        else:
            write(operand, b"".join(host))
        projection[c].append(
            (
                k,
                base.slice(0, relative(rank, operand)).tensor(),
                operand.slice(0, 10240).tensor(shapes=(8, 1280)),
                operand.slice(10240, 320).tensor(shapes=(8, 40)),
            )
        )
    values = []
    for rank in receivers:
        c, k = positions[rank]
        rope = fields[rank, "rope"]
        for start, src in halves:
            target = rope.slice(2 * start, 256)
            if src != target:
                values.append((src, target))
        transform = b""
        if inputs["quant_mode"] != 2:
            zero(rope.slice(8192, 8192))
            transform = inputs["hadamard_transpose"].tobytes()
        record = fields[rank, "records"]
        runtime.append(record)
        ctl = L.post(1, 32, inputs["quant_mode"], 0, 0, L.POST.size, L.ABSENT, 0, inputs["sine"][8, 0])
        write(fields[rank, "post"], ctl + transform)
        post[c].append((k, record.tensor(), rope.tensor(), fields[rank, "post"].tensor()))
    for ep in runtime:
        batch.output(indexer_exchange.operand(batch, ep))
    args = L.arguments((projection, post), kernel)
    transfers = (
        indexer_exchange.prepare(
            batch, inputs_to_deliver, device_ids=devices, kernel=gather, group=4, members=positions
        ),
        indexer_exchange.prepare(batch, values, device_ids=devices, kernel=gather, group=5, members=positions),
        None,
        None,
    )
    writes = tuple(storage.region("LI projection", ep.address, ep.nbytes) for ep in runtime)
    return Binding(
        batch,
        args,
        fields,
        transfers,
        tuple((c, k, devices[c]) for c, k in positions),
        inputs,
        qr,
        (),
        tuple(metadata),
        tuple(arenas.values()),
        writes,
        indexer_runtime.read_image(batch, exchanges=transfers, operands=readonly),
    )
