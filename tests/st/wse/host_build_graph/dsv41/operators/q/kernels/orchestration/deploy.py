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
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskHandle

from .....common import fixed_global_regions as storage
from .....common import indexer_exchange, indexer_runtime
from .....common.deployment import allocate_frames, core_lists, require_die
from .....common.frontend_plan import make_q_inputs as make_inputs
from .....common.frontend_plan import q_core_count as core_count
from .....common.frontend_plan import resident_roles
from .....common.peer_binding import prepare_sram_peers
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


def _operand(batch, ep, *, shapes=None, dtype=DataType.UINT8):
    return batch.view(ep.tensor(shapes=shapes, dtype=dtype), child=ep.child, core=ep.core, address=ep.address)


def _post_group(arguments, post_group, post, devices):
    if post_group is not None:
        if type(post_group) is not int or not 0 <= post_group < 8 or any(len(row) != 30 for row in post):
            raise ValueError("Indexer Post synchronization requires a complete 120-Core receiver set")
        for args in arguments[1]:
            for value in (post_group, *devices):
                args.add_scalar(value)


def prepare_rows(batch, inputs, *, device_ids, qr, active, weights, post_group=None, fused_q=False):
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

    tables = {}
    endpoints = {"scan_q": {}, "scan_weights": {}}
    operands = {key: {} for key in endpoints}
    post = [[] for _ in devices]
    for key, (c, k) in sorted(active.items()):
        t, _ = key
        f = frames[c, k]
        peers = [src.half(t) for src in halves if src is not f]
        w = result.slice(t * 64, 64)
        if (c, k) != home:
            peers.append(w)
            w = f.endpoint("weight_row")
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
        target = f.endpoint("inputs")
        readonly.append(target)
        tables[key] = (target, tuple(peers))
        table = prepare_sram_peers(
            batch, name="Q post", sources=[_operand(batch, e) for e in peers], targets=[_operand(batch, target)]
        )
        ctl = f.arena.slice(f.offsets["post_ctl"], f.offsets["inputs"] - f.offsets["post_ctl"])
        payload = f.arena.slice(f.payload_start, f.payload_size)
        post[c].append((k, payload.tensor(), table.endpoints[0], ctl.tensor()))
    arguments = L.arguments((projecting, post), inputs["kernel_id"])
    _post_group(arguments, post_group, post, devices)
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
