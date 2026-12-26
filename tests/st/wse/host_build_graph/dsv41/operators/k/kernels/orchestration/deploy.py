# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original K slicing, ordered local SUM, resident input delivery and cache publication."""

import struct
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TaskHandle, TensorArgType

from .....common import collective_reqs as reqs
from .....common import fixed_global_regions as storage
from .....common import indexer_exchange, indexer_runtime
from .....common.c1_cache import index_generation
from .....common.deployment import allocate_frames, core_lists, pack_core_list, require_die
from .....common.host_binding import encode_bf16
from .....common.index_cache_binding import index_target_spans
from .....common.index_traffic import track_transfers
from .....common.tensor_transfer import Endpoint
from .latent_binding import validate_latent_k64, validate_latent_source

X_BYTES = 128 * 64 * 2

POST_NAMES = (
    "reduced",
    "gamma",
    "sine",
    "cosine",
    "ht",
    "rope",
    "output",
    "records",
    "payload",
    "scales",
)
FRAME_FIELDS = (
    "wk",
    "partial",
    "lanes",
    "comm",
    "notify",
    "gamma",
    "sine",
    "cosine",
    "ht",
    "rope",
    "output",
    "records",
)


@dataclass
class Binding:
    worker: object
    arguments: object
    fields: dict
    frames: tuple
    pipeline: bool
    members: tuple
    cores: tuple
    owner: int
    device_ids: tuple
    batch: object
    delivery: object
    writeback: object
    input_dependencies: tuple
    producer: object
    rows: int
    quant_mode: int
    observe_input: bool
    traffic: dict
    image: storage.Image | None
    generation: storage.Image | None
    writes: tuple
    cache: object
    start: int
    targets: tuple
    prefix: tuple
    latent_image: storage.Image | None
    revision: int = field(init=False)
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.worker,
            storage.arguments(self.arguments),
            tuple(self.fields.items()),
            self.frames,
            self.targets,
            id(self.cache),
            self.prefix,
            self.latent_image,
            id(self.delivery),
            id(self.writeback),
            self.image,
            self.generation,
            self.batch,
            self.writes,
            self.start,
            self.members,
            tuple(self.cores),
            self.owner,
            self.device_ids,
            self.pipeline,
            self.rows,
            self.quant_mode,
            self.observe_input,
            self.input_dependencies,
            self.producer,
        )

    def __post_init__(self):
        self.revision = self.generation.revision if self.generation is not None else 0
        self.original = self._signature()

    def validate(self, *, frame_owner=None):
        if self._signature() != self.original:
            raise ValueError("K changed its physical arguments or ordered transport")
        if self.targets and self.targets != index_target_spans(self.worker, self.cache, self.start, self.rows):
            raise ValueError("K writeback does not match the original ordered pages")
        if self.image is not None:
            self.image.require(self.worker, 0)
            storage.check_frame_writes(self.worker, self.writes, frame_owner)
        if self.latent_image is not None:
            self.latent_image.require(self.worker, 1)
        if self.generation is not None:
            if index_generation(self.worker, self.cache) is not self.generation:
                raise ValueError("K writeback lost its original cache")
            storage.preflight(self.worker, self.writeback.targets, update=(self.generation, self.revision))
        for plan in (self.producer, self.delivery):
            if plan is not None:
                storage.preflight(self.worker, plan.targets)

    @property
    def placement(self):
        return {member: (0, self.cores[rank], self.device_ids[0]) for rank, member in enumerate(self.members)}

    @property
    def outputs(self):
        rank = self.members.index(self.owner)
        if self.pipeline:
            outputs = {
                name: self.fields[rank, name].slice(
                    0, self.rows * (68 if name == "records" else 128 * (4 if name == "partial" else 2))
                )
                for name in ("partial", "rope", "records", *(("output",) if self.quant_mode != 2 else ()))
            }
            if self.quant_mode == 2:
                outputs["output"] = outputs["rope"]
            if self.observe_input:
                outputs["input_k64"] = tuple(self.fields[r, "x"] for r in range(8))
            return outputs
        return {name: self.fields[rank, name] for name in POST_NAMES}


def index_key_arguments(projection, ht, *, rows, quant_mode=2):
    """Bind WK, gamma and position-specific FP32 (cos, sin) pairs to the K producer."""
    weight, gamma, rotation = projection
    angles = np.asarray(rotation, "<f4").reshape(-1, 32, 2)[:rows]

    def bf16(values):
        return np.frombuffer(encode_bf16(values), "<u2").reshape(np.shape(values))

    return dict(
        wk=bf16(weight),
        gamma=bf16(gamma),
        ht=ht,
        quant_mode=quant_mode,
        sine=np.repeat(angles[:, :, 1], 2, axis=1),
        cosine=np.repeat(angles[:, :, 0], 2, axis=1),
    )


def placement_rows(inputs, *, placement=None):
    """Optimize the eight ordered K slices together with the result owner's destinations."""
    if placement is not None:
        return core_lists(placement, (8, 0, 0, 0))
    members = tuple(inputs.get("k_members", range(8)))
    owner = inputs.get("k_owner", members[0])
    sources = [[] for _ in members]
    shards = inputs.get("latent_k64")
    external = inputs.get("input_bindings")
    latent = inputs.get("latent_source")
    rows = shards["shape"][0] if shards is not None else len(inputs["x"])
    if external is not None or shards is not None:
        for i, member in enumerate(members):
            ep = external[member] if external is not None else shards["endpoints"][shards["owners"][i]]
            if not isinstance(ep, Endpoint):
                raise ValueError("K input requires a valid SRAM Endpoint")
            sources[i].append((ep, rows * 128))
    elif latent is not None:
        for rec in validate_latent_source(latent, rows):
            for group in sources:
                group.append((rec["endpoint"], 128))
    targets = (inputs.get("index_cache") or {}).get("split_k", {}).get("endpoints", {})
    if not targets and not any(sources):
        return core_lists(None, (8, 0, 0, 0))
    # Each mask covers one subset of assigned slices. A Core enters the sweep only once.
    costs = {0: (0, 0, 0, (30,) * 8)}
    for core in range(30):
        saved = []
        for rank, member in enumerate(members):
            total = sum(n for ep, n in sources[rank] if (ep.child, ep.core) == (0, core))
            if member == owner:
                total += 68 * rows * sum((ep.child, ep.core) == (0, core) for ep in targets.values())
            saved.append(total)
        for mask, (cost, moved, changed, positions) in tuple(costs.items()):
            for rank, value in enumerate(saved):
                bit = 1 << rank
                if mask & bit:
                    continue
                candidate = (
                    cost - value,
                    moved + (core != rank),
                    changed + (bit if core != rank else 0),
                    (*positions[:rank], core, *positions[rank + 1 :]),
                )
                if mask | bit not in costs or candidate < costs[mask | bit]:
                    costs[mask | bit] = candidate
    return (costs[255][3], (), (), ())


def pipeline_field_sizes(inputs, *, member, owner, rows):
    """A packed X tile followed by a bounded workspace for this particular projection role."""
    payload = rows * 512
    bcast_dst = reqs.align_up(rows * 68, 64)
    # Owner holds reduce dst (payload) + reduce scratch (4 * payload) + optional broadcast dst.
    # Non-owners hold at most 3 * payload reduce scratch.
    comm_data = 5 * payload + bcast_dst if member == owner else 3 * payload
    sizes = [
        ("x", X_BYTES),
        ("header", 68),
        ("wk", 16384),
        ("partial", 65536),
        ("lanes", 544),
        ("comm", comm_data),
        ("notify", 64),
    ]
    if member == owner:
        sizes.extend((("gamma", 256), ("sine", rows * 256), ("cosine", rows * 256)))
        if inputs.get("quant_mode") != 2:
            sizes.append(("ht", 32768))
        sizes.append(("rope", rows * 256))
        if inputs.get("quant_mode") != 2:
            sizes.append(("output", rows * 256))
        sizes.append(("records", rows * 68))
    elif (inputs.get("index_cache") or {}).get("split_k", {}).get("pending"):
        sizes.append(("records", rows * 68))
    return tuple(sizes)


def _header(fields, rank, pages, start, rows):
    base = fields[rank, "header"].address.base
    offsets = tuple(fields[rank, name].address.base - base if (rank, name) in fields else 0 for name in FRAME_FIELDS)
    words = []
    for name in ("split_table", "combined_table"):
        if pages is None:
            words.extend((0, 0))
        else:
            table = pages[name]
            words.extend((int(table[start // 128]), int(table[(start + rows - 1) // 128])))
    return struct.pack("<17I", *offsets, *words, start % 128)


def _arg_list(frames, fields, cores, members, owner, rows, mode, inputs, pages, start):
    args = TaskArgs()
    if not frames:
        for i, name in enumerate(POST_NAMES):
            args.add_tensor(fields[0, name].tensor(), TensorArgType.INPUT if i < 5 else TensorArgType.INOUT)
        scalars = (mode, *pack_core_list(cores))
    else:
        for r, frame in enumerate(frames):
            args.add_tensor(frame.tensor(), TensorArgType.INOUT)
            args.add_tensor(fields[r, "x"].tensor(shapes=(128, 64), dtype=DataType.BFLOAT16), TensorArgType.INPUT)
        if pages is not None:
            by_site = {site: replica for replica, site in pages["split_k"]["owner_placement"].items()}
            for core in cores:
                replica = by_site.get((0, core))
                for name in ("split_k", "split_s", "combined_k"):
                    value = pages[name]
                    view = value["pending"].get(replica)
                    if (
                        view is None
                        or value["owner_placement"][replica] != (0, core)
                        or (view.child, view.core) != (0, core)
                        or view.tensor != value["tensors"][replica]
                    ):
                        raise ValueError("K in-place replica must reside on its receiving Core")
                    args.add_tensor(view.tensor, TensorArgType.INOUT)
        delay = inputs.get("publish_delay_iters", 0)
        if type(delay) is not int or not 0 <= delay <= 16_777_216 or (delay and pages is None):
            raise ValueError("K publication delay requires in-place cache writes and 0 to 16777216 iterations")
        scalars = (
            8,
            rows,
            mode,
            members.index(owner),
            inputs.get("group_id", 0),
            inputs.get("kernel_id", 4),
            int(pages is not None),
            start,
            delay,
            *pack_core_list(cores),
        )
    for value in scalars:
        args.add_scalar(value)
    return args


def _validate_arrays(inputs, rows, pipeline, source_x):
    required = dict(gamma=((128,), "<u2"), sine=((rows, 64), "<f4"), cosine=((rows, 64), "<f4"), ht=((128, 128), "<u2"))
    if pipeline:
        required["wk"] = ((128, 512), "<u2")
        if source_x:
            required["x"] = ((rows, 512), "<u2")
    else:
        required["reduced"] = ((3, 128), "<f4")
    for name, (shape, dtype) in required.items():
        if name not in inputs:
            raise ValueError("missing required K input: " + name)
        value = np.asarray(inputs[name])
        if value.shape != shape or value.dtype != np.dtype(dtype):
            raise ValueError("invalid K input shape or dtype: " + name)
        finite = (value.astype(np.uint32) << 16).view(np.float32) if dtype == "<u2" else value
        if not np.isfinite(finite).all():
            raise ValueError("nonfinite K input: " + name)


def _protected(worker, memories, devices, live_endpoints, source_records, external, shards, cache):
    for child, (memory, device) in enumerate(zip(memories, devices, strict=True)):
        root = worker.device_memory(worker_id=child).get_base_addr(coreid=0)
        physical = memory.get_base_addr(deviceid=device, coreid=0)
        if (
            root.identity != physical.identity
            or root.base != physical.base
            or memory.get_base_addr(coreid=0).identity != root.identity
        ):
            raise ValueError(f"K child {child} does not own its declared physical Device")
    protected = [*live_endpoints, *(r["endpoint"] for r in source_records or ()), *(external or {}).values()]
    if shards is not None:
        protected.extend(shards["endpoints"].values())
    for value in (cache or {}).values():
        if isinstance(value, dict):
            protected.extend(value.get("endpoints", {}).values())
    for ep in protected:
        if not isinstance(ep, Endpoint) or ep.device_id != devices[ep.child]:
            raise ValueError("K endpoint physical Device differs from its child binding")
        w = memories[ep.child].get_base_addr(coreid=ep.core)
        relative = ep.address.base - w.base
        if (
            ep.address.identity.owner_instance_id != w.identity.owner_instance_id
            or relative < 0
            or relative + ep.nbytes > w.nbytes
        ):
            raise ValueError("K endpoint exceeds its actual Core application SRAM")
        if ep.address.identity != w.identity:
            memories[ep.child].bind_input(ep.tensor(), shape=(ep.nbytes,), dtype=DataType.UINT8)

    return protected


def _external_x(external, members, cores, rows):
    """A native M128 tile is required only at the actual WK instruction."""
    direct, sources = {}, []
    if external is not None:
        for rank, member in enumerate(members):
            ep = external[member]
            if not isinstance(ep, Endpoint) or ep.address.base % 2 or ep.nbytes < rows * 128:
                raise ValueError("K external X requires an aligned BF16 prefix for every live row")
            if (ep.child, ep.core) == (0, cores[rank]) and ep.nbytes >= X_BYTES:
                direct[rank] = ep if ep.nbytes == X_BYTES else ep.slice(0, X_BYTES)
                sources.append(direct[rank])
            else:
                sources.append(ep.slice(0, rows * 128))
    return direct, tuple(sources)


def _storage(inputs, memories, devices, members, owner, cores, rows, protected, batch, workspace_offset):
    direct, borrowed = _external_x(inputs.get("input_bindings"), members, cores, rows)
    pipeline = "wk" in inputs
    fields, frames = {}, []
    plans = []
    for rank, member in enumerate(members):
        if pipeline:
            sizes = pipeline_field_sizes(inputs, member=member, owner=owner, rows=rows)
            if rank in direct:
                sizes = sizes[1:]
        else:
            sizes = tuple((n, np.asarray(inputs[n]).nbytes) for n in POST_NAMES[:5]) + (
                ("rope", 768),
                ("output", 768),
                ("records", 204),
                ("payload", 192),
                ("scales", 12),
            )
        plan = {}
        end = 0
        for name, size in sizes:
            at = (end + 63) // 64 * 64
            plan[name] = (at, size)
            end = at + size
        plans.append((plan, end))

    if workspace_offset is None:
        sites = (cores, (), (), ())
        receiving = tuple(k for r, k in enumerate(cores) if pipeline and r not in direct)
        x_alloc, _ = allocate_frames(batch, memories, (receiving, (), (), ()), X_BYTES)
        local = dict(zip(receiving, x_alloc[0], strict=True))
        sizes = [length - plan.get("x", (0, 0))[1] for plan, length in plans]
        allocated, _ = allocate_frames(batch, memories, sites, (sizes, (), (), ()))
    for rank, (plan, end) in enumerate(plans):
        core = cores[rank]
        x_bytes = plan.get("x", (0, 0))[1]
        if workspace_offset is None:
            base = allocated[0][rank]
            x = local.get(core)
        else:
            x = memories[0].get_base_addr(coreid=core) + workspace_offset
            base = x + x_bytes
            if rank in direct and direct[rank].address.base == base.base:
                base = base + X_BYTES
        if rank in direct:
            fields[rank, "x"] = direct[rank]
        if pipeline:
            frames.append(Endpoint(base, end - x_bytes, 0, core, devices[0]))
        for name, (at, n) in plan.items():
            address = x if name == "x" else base + (at - x_bytes)
            ep = Endpoint(address, n, 0, core, devices[0])
            if any(
                (e.child, e.core) == (0, core)
                and max(e.address.base, address.base) < min(e.address.base + e.nbytes, address.base + n)
                for e in protected
            ):
                raise ValueError("K workspace overlaps a live resident Endpoint; choose a disjoint workspace_offset")
            fields[rank, name] = ep

    return fields, tuple(frames), direct, borrowed


def _initialize_fields(batch, memories, cores, inputs, fields, members, owner, rows, pages, direct):  # noqa: PLR0912
    writes, prefix, immutable = [], [], []
    pending = "prefix_rows" in inputs
    supplied = any(inputs.get(key) is not None for key in ("input_bindings", "latent_source", "latent_k64"))
    start = inputs.get("start", 0)

    def view(e):
        return indexer_exchange.operand(batch, e)

    def stable(ep):
        immutable.append(storage.region("K initial contents", ep.address, ep.nbytes))

    def static(ep, payload):
        if len(payload) != ep.nbytes:
            raise ValueError("K field preflight and binding sizes differ")
        stable(ep)
        batch.input(view(ep), data=payload)

    def bind_x(rank, e):
        if not supplied and not pending:
            cols = np.asarray(inputs["x"])[:, 64 * rank : 64 * (rank + 1)]
            static(e, np.pad(cols, ((0, 128 - rows), (0, 0))).tobytes())
            return
        if rank in direct:
            return
        if pending:
            part = batch.view(
                e.tensor(shapes=(rows, 64), dtype=DataType.BFLOAT16), child=0, core=e.core, address=e.address
            )
            prefix.append(part)
            batch.output(part)
        tail = e.slice(128 * rows, e.nbytes - 128 * rows)
        stable(tail)
        batch.input(view(tail), data=0)

    for (rank, name), e in fields.items():
        if name == "x":
            bind_x(rank, e)
        elif name == "header":
            static(e, _header(fields, rank, pages, start, rows))
        elif name == "wk":
            static(e, np.ascontiguousarray(inputs["wk"][:, 64 * rank : 64 * (rank + 1)]).tobytes())
        elif name in POST_NAMES[:5]:
            static(e, np.ascontiguousarray(inputs[name]).tobytes())
        elif name == "lanes":
            pass
        elif name == "notify":
            writes.append(storage.region(name, e.address, e.nbytes))
            batch.workspace(view(e), data=0)
        else:
            writes.append(storage.region(name, e.address, e.nbytes))
            batch.output(view(e))
    if "wk" in inputs:
        owner_rank = members.index(owner)
        order = [owner_rank] + [r for r in range(8) if r != owner_rank]
        slots = [(0, core) for core in cores]
        ordered = sorted(slots, key=lambda s: s[1])
        pe0 = {s: 4 * i for i, s in enumerate(ordered)}
        bases = {s: memories[0].get_base_addr(coreid=s[1]).base for s in slots}
        payload = rows * 512
        indices_bytes = struct.pack("<8I", *(pe0[slots[r]] for r in order))
        red_bufs = []
        bcast_bufs = []
        for l_rank, r in enumerate(order):
            s = slots[r]
            wb = bases[s]
            src_off = fields[r, "partial"].address.base - wb
            comm_off = fields[r, "comm"].address.base - wb
            notify_off = fields[r, "notify"].address.base - wb
            red_scratch, red_cnt = reqs.reduce_requirements(8, l_rank, payload, 4)
            dst_off = comm_off if l_rank == 0 else 0
            dst_bytes = payload if l_rank == 0 else 0
            scr_off = comm_off + (payload if l_rank == 0 else 0)
            red_bufs.append(
                reqs.pack_buffer(
                    src_off,
                    payload,
                    dst_off,
                    dst_bytes,
                    scr_off,
                    red_scratch,
                    notify_off if red_cnt else 0,
                    red_cnt,
                )
            )
            if pages is not None:
                rec_off = fields[r, "records"].address.base - wb
                _, b_cnt = reqs.broadcast_requirements(8, l_rank, rows * 68)
                b_src = rec_off if l_rank == 0 else 0
                b_src_bytes = rows * 68 if l_rank == 0 else 0
                b_dst = comm_off + 5 * payload if l_rank == 0 else rec_off
                bcast_bufs.append(
                    reqs.pack_buffer(
                        b_src,
                        b_src_bytes,
                        b_dst,
                        rows * 68,
                        0,
                        0,
                        notify_off + 32 if b_cnt else 0,
                        b_cnt,
                    )
                )
            else:
                bcast_bufs.append(bytes(32))
        table_payload = indices_bytes + b"".join(red_bufs) + b"".join(bcast_bufs)
        for r in range(8):
            table = fields[r, "lanes"]
            static(table, table_payload.ljust(table.nbytes, b"\x00"))
    return tuple(writes), tuple(prefix), tuple(immutable)


def _roles(worker, inputs, devices, placement):
    pipeline = "wk" in inputs
    members = tuple(inputs.get("k_members", range(8))) if pipeline else (0,)
    count = inputs.get("resident_cores", 120)
    if type(count) is not int or not 8 <= count <= 120:
        raise ValueError("invalid K resident count")
    owner = inputs.get("k_owner", members[0] if members else 0)
    if pipeline and (
        len(members) != 8
        or len(set(members)) != 8
        or any(type(m) is not int or not 0 <= m < count for m in members)
        or owner not in members
    ):
        raise ValueError("K requires eight ordered distinct logical members and one member owner")
    external, latent, shards = (inputs.get(name) for name in ("input_bindings", "latent_source", "latent_k64"))
    observe_input = inputs.get("observe_input", False)
    prefix_rows = inputs.get("prefix_rows")
    if sum(x is not None for x in (external, latent, shards, prefix_rows)) > 1:
        raise ValueError("choose one K input binding")
    if not pipeline and any(value is not None for value in (external, latent, shards, prefix_rows)):
        raise ValueError("K64 sources require the K projection pipeline")
    if observe_input and external is not None:
        raise ValueError("K input observation requires a local operand allocation")
    latent_image = validate_latent_k64(worker, shards, count, devices) if shards is not None else None
    cache = inputs.get("index_cache")
    if prefix_rows is not None and (type(prefix_rows) is not int or prefix_rows not in (4, 8) or placement is None):
        raise ValueError("pending K inputs require four or eight actual rows and explicit placement")
    if not pipeline and cache is not None:
        raise ValueError("index cache publication belongs to the K pipeline")
    if pipeline:
        shape = (prefix_rows, 64) if prefix_rows else shards["shape"] if shards else np.asarray(inputs["x"]).shape
        rows = shape[0] if len(shape) == 2 else 0
        if not 1 <= rows <= 8:
            raise ValueError("K pipeline requires 1..8 rows")
    else:
        rows = 3
    mode = inputs.get("quant_mode", 0)
    if mode not in ((0, 1, 2) if pipeline else (0, 1)):
        raise ValueError("invalid K quantization mode")
    _validate_arrays(inputs, rows, pipeline, shards is None and prefix_rows is None)
    if external is not None and set(external) != set(members):
        raise ValueError("external K input bindings must cover exactly the ordered members")
    return pipeline, members, owner, external, latent, shards, observe_input, cache, rows, mode, latent_image


def _delivery(batch, devices, fields, members, rows, inputs, records, direct):
    moves = []
    external, shards = inputs.get("input_bindings"), inputs.get("latent_k64")
    for i, member in enumerate(members):
        if i in direct:
            continue
        destination = fields[i, "x"]
        if records:
            for row, source in enumerate(records):
                moves.append((source["endpoint"].slice(128 * i, 128), destination.slice(128 * row, 128)))
        elif external is not None or shards is not None:
            ep = external[member] if external is not None else shards["endpoints"][shards["owners"][i]]
            moves.append((ep.slice(0, 128 * rows), destination.slice(0, 128 * rows)))
    return indexer_exchange.prepare(batch, moves, device_ids=devices, kernel=inputs.get("gather_kernel_id", 1), group=2)


def _prepare_cache(batch, devices, cache, targets, records, kernel):
    """Read each code or scale slice once per replica and write both cache layouts."""
    generation = index_generation(batch.worker, cache)
    moves = []
    for r, dest in enumerate(targets):
        for first in range(0, len(dest), 4):
            split, scale, packed, packed_scale = dest[first : first + 4]
            moves.extend(
                ((records.slice(68 * r, 64), split, packed), (records.slice(68 * r + 64, 4), scale, packed_scale))
            )
    plan = indexer_exchange.prepare(batch, moves, device_ids=devices, kernel=kernel, group=5)
    storage.preflight(batch.worker, plan.targets, update=(generation, generation.revision))
    return generation, plan


def _read_image(batch, immutable, borrowed, latent, records, producer, delivery, writeback):
    operands = ()
    if producer is not None:
        borrowed = tuple(src for src, _ in producer.transfers)
    elif records:
        live = tuple(record["endpoint"] for record in records)
        if latent.get("operand") is None:
            borrowed = live
        else:
            operands = live
    return indexer_runtime.read_image(
        batch, immutable, exchanges=(producer, delivery, writeback), borrowed=borrowed, operands=operands
    )


def prepare(
    batch,
    inputs,
    *,
    memories=None,
    device_ids=(0, 1, 2, 3),
    workspace_offset=None,
    live_endpoints=(),
    placement=None,
    producer=None,
    dependencies=(),
    binding_type=Binding,
):
    """Plan local K64 matrices, their ordered reduction and all requested record destinations."""
    worker = batch.worker
    devices = tuple(device_ids)
    pipeline, members, owner, external, latent, shards, observe, cache, rows, mode, latent_image = _roles(
        worker, inputs, devices, placement
    )
    records = validate_latent_source(latent, rows) if latent is not None else ()
    if records:
        if latent.get("operand") is not None:
            batch.indirect_input(latent["operand"])
        dependencies = tuple(r["ready_after_task"] for r in records if isinstance(r["ready_after_task"], TaskHandle))
        if producer is None and any(type(r["ready_after_task"]) is int for r in records):
            raise ValueError("pending K latent requires its actual producer in this graph")
    if latent_image is not None:
        latent_image.require(worker, 1)
        latent_image.retain(worker, batch)
        latent_image.retire_with(batch)
    cores = (placement_rows(inputs, placement=placement) if pipeline else core_lists(placement, (1, 0, 0, 0)))[0]
    memories = tuple(memories or require_die(worker, devices))
    if workspace_offset is not None and (
        type(workspace_offset) is not int or workspace_offset < 0 or workspace_offset % 64
    ):
        raise ValueError("K workspace_offset must be nonnegative and 64-byte aligned")
    if len(memories) != 4 or len(set(devices)) != 4 or len(devices) != 4:
        raise ValueError("K requires four distinct actual Device memory views")
    protected = _protected(worker, memories, devices, live_endpoints, records, external, shards, cache)
    start = inputs.get("start", 0)
    if type(start) is not int or not 0 <= start <= 131072 - rows:
        raise ValueError("K start must fit the declared index context")
    targets = index_target_spans(worker, cache, start, rows) if cache is not None else ()
    pages = cache if cache is not None and cache["split_k"].get("pending") else None
    if pages is not None:
        if rows not in (4, 8) or any(len(row) != 32 for row in targets):
            raise ValueError("K requires the eight local paired cache layouts and four or eight rows")
        for name in ("split_k", "split_s", "combined_k"):
            for view in pages[name]["pending"].values():
                batch.indirect_input(view)
    fields, frames, direct, borrowed = _storage(
        inputs, memories, devices, members, owner, cores, rows, protected, batch, workspace_offset
    )
    ranges = tuple(
        storage.region(name, e.address, e.nbytes)
        for (rank, name), e in fields.items()
        if name != "x" or rank not in direct
    )
    storage.preflight(worker, ranges, disjoint=True)
    if workspace_offset is not None:
        storage.begin_writes(worker, ranges)
    writes, prefix, immutable = _initialize_fields(
        batch, memories, cores, inputs, fields, members, owner, rows, pages, direct
    )
    delivery = _delivery(batch, devices, fields, members, rows, inputs, records, direct) if pipeline else None
    generation = writeback = None
    traffic = {}
    if cache is not None:
        output = fields[members.index(owner), "records"]
        traffic = track_transfers(
            records=(output,),
            **{
                name: tuple(cache[name]["endpoints"][o] for o in cache[name]["owners"])
                for name in ("split_k", "split_s", "combined_k")
            },
        )
        if pages is None:
            generation, writeback = _prepare_cache(
                batch, devices, cache, targets, output, inputs.get("gather_kernel_id", 1)
            )
    image = _read_image(batch, immutable, borrowed, latent, records, producer, delivery, writeback)
    args = _arg_list(frames, fields, cores, members, owner, rows, mode, inputs, pages, start)
    return binding_type(
        worker,
        args,
        fields,
        frames,
        pipeline,
        members,
        cores,
        owner,
        devices,
        batch,
        delivery,
        writeback,
        dependencies,
        producer,
        rows,
        mode,
        observe,
        traffic,
        image,
        generation,
        writes,
        cache,
        start,
        targets,
        prefix,
        latent_image,
    )
