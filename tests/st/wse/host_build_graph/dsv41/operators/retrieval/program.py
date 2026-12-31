# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile, prepare and invoke the shared Scan computation."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakSet

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import allocate_frames, bf16_bytes, device_id, physical_core_id, placement_override
from ..sparse_attn import program as attention

CORES = 120
RETICLES = 4
DEVICE_CORES = 120
REGION_CORES = 30
LOGICAL_OWNERS_PER_REGION = 30
LI_GROUPS = tuple(tuple(30 * (t // 2) + 3 * (t % 2) + s // 5 + 6 * (s % 5) for s in range(15)) for t in range(8))
FA_GROUPS = tuple(group[5 * h : 5 * (h + 1)] for group in LI_GROUPS for h in (0, 1))

HERE = Path(__file__).parent
# ── Program Build ─────────────────────


def scan_children(*, build_dir, c1=False):
    """Build K138 for the layer with eight byte views and two control scalars per block."""
    signature = [D.INOUT] * 8 + [D.SCALAR] * 2
    return [(138, _core(build_dir, None, "t138_retrieval.cpp", signature, platform="wsesim"))]


def children(platform="wsesim", *, build_dir, pto_isa_root=None):
    """Build the direct Scan kernel for standalone and reindex calls."""
    return scan_children(build_dir=build_dir)


def build_program(binding, work_dir, *, platform="wsesim", pto_isa_root=None):
    """Compile the direct Scan entry with attention only for a combined binding."""
    work_dir = Path(work_dir)
    kernels = children(platform, build_dir=work_dir / "scan", pto_isa_root=pto_isa_root)
    if binding.fa is not None:
        kernels += attention.fa_children(build_dir=work_dir / "attention")
    args = binding.task_args
    directions = {TensorArgType.INPUT: D.IN, TensorArgType.OUTPUT_EXISTING: D.OUT, TensorArgType.INOUT: D.INOUT}
    signature = [directions[args.tag(i)] for i in range(args.tensor_count())] + [D.SCALAR] * args.scalar_count()
    return _chip(work_dir, "orchestration.cpp", signature, kernels, platform=platform)


# ── Resource Planning ─────────────────


STRIPES = 15
SELECTION = 513
CAND_POOL = 2049


def _rescan_rows(visible, stripe):
    # Candidate order and count are runtime data. Each additional 15 blocks
    # increases every stripe's share by exactly one.
    limit = min((visible + 7) // 8, 2048)
    blocks = max(
        n * (stripe + 1) // STRIPES - n * stripe // STRIPES for n in range(max(0, limit - STRIPES + 1), limit + 1)
    )
    return min(visible, 8 * blocks)


@dataclass(frozen=True)
class Stripe:
    first: int
    end: int
    rows: int

    @property
    def take(self):
        return min(self.rows, SELECTION - 1)


def partition(visible, *, rescan=False):
    """Candidate order and the position of its short block are runtime values."""
    blocks = (visible + 7) // 8
    if rescan:
        rows = (_rescan_rows(visible, stripe) for stripe in range(STRIPES))
        return tuple(Stripe(0, (count + 7) // 8, count) for count in rows)
    starts = [blocks * s // STRIPES for s in range(STRIPES + 1)]
    return tuple(Stripe(a, b, min(visible, 8 * b) - 8 * a) for a, b in zip(starts[:-1], starts[1:], strict=True))


def _assign(slots, counts, local, merge, stripe):
    """Put the largest remaining position ranges at the local cache replicas."""
    available = set(slots) - {merge}
    resident = local & available
    ranked = sorted(
        (s for s in range(STRIPES) if s != stripe),
        key=lambda s: (-counts[s], slots[s] not in resident, s),
    )
    selected = set(ranked[: len(resident)])
    places = {stripe: merge}
    for s in ranked:
        if slots[s] in available and (s in selected) == (slots[s] in resident):
            places[s] = slots[s]
            available.remove(slots[s])
    for s in ranked:
        if s not in places:
            target = min(available & resident if s in selected else available - resident)
            places[s] = target
            available.remove(target)
    return tuple(places[s] for s in range(STRIPES))


def full_sites(slots, fragments, cache_sites):
    """Keep the physical output root while assigning both position and candidate summaries."""
    counts = tuple(f.rows for f in fragments)
    root = slots[0]
    choices = []
    for stripe in range(STRIPES):
        sites = _assign(slots, counts, cache_sites, root, stripe)
        cost = sum(
            68 * f.rows * (site not in cache_sites) + 6 * (f.take + f.end - f.first) * (site != root)
            for site, f in zip(sites, fragments, strict=True)
        )
        moved = sum(a != b for a, b in zip(sites, slots, strict=True))
        choices.append((cost, moved, sites))
    return min(choices)[2]


def choose_sites(slots, fragments, cache_sites, *, pinned):
    """Minimize split-cache, merge and terminal-return payloads."""
    root = slots[0]
    counts = tuple(f.rows for f in fragments)
    n = min(512, sum(counts))
    options = []
    for merge in slots:
        link = (merge != root) * (4 + 4 * n)
        assignments = (
            (slots,) if pinned else (_assign(slots, counts, cache_sites, merge, stripe) for stripe in range(STRIPES))
        )
        for assignment in assignments:
            traffic = sum(
                68 * f.rows * (x not in cache_sites) + 6 * f.take * (x != merge)
                for x, f in zip(assignment, fragments, strict=True)
            )
            moved = sum(a != b for a, b in zip(assignment, slots, strict=True))
            options.append((traffic + link, merge != root, merge, moved, assignment))
    _, _, merge, _, assignment = min(options)
    return assignment, merge


def check_scan_groups(token_sites, *, lanes=1, layer_barrier=False):
    """Account for the K138 token Groups and the optional whole-layer barrier."""
    cross_capacity = 8
    regions = [sorted({core // REGION_CORES for _, core in sites}) for sites in token_sites]
    crossing = {token: group for token, group in enumerate(regions) if len(group) > 1}
    layer_regions = sorted({region for group in regions for region in group}) if layer_barrier else []
    required = lanes * len(crossing) + int(len(layer_regions) > 1)
    if required > cross_capacity:
        raise ValueError(
            f"K138 needs {required} cross-region Group slots, capacity {cross_capacity}. "
            f"{lanes} Groups per token (token: regions): {crossing}. Layer Group regions: {layer_regions}"
        )


class RetrievalMode(Enum):
    C1 = "c1"
    C2 = "c2"


def _frame_size(parts, stripe, visible, rescan, *, ratio=1, merge=0, root=0, score_rows=0):
    """Size one stripe using the same ordered fields as the K138 plan."""
    f = parts[stripe]
    total = min(visible, 7680) if rescan else sum(x.take for x in parts)
    blocks = 0 if rescan or ratio != 1 else (visible + 7) // 8
    local = 0 if rescan or ratio != 1 else f.end - f.first
    cursor = 128

    def add(size, alignment):
        nonlocal cursor
        if size:
            cursor = (cursor + alignment - 1) // alignment * alignment + size

    if merge != root and stripe == merge:
        add(4 * (1 + min(512, visible)), 4)
    add(2 * local, 2)
    if rescan:
        add(4 * f.rows, 4)
    add(2 * (score_rows or f.rows), 4 if rescan else 2)
    if f.rows:
        if stripe != merge:
            add(4 * f.take, 4)
            add(2 * f.take, 2)
            add(6 * local, 4)
        add(8704, 64)
    if stripe == merge:
        add(4 * (total + blocks), 4)
        add(2 * (total + blocks), 2)
    bound = f.rows if stripe != merge else max(f.rows, total, blocks)
    if bound:
        scratch = next(n for cap, n in ((128, 31232), (1024, 40448), (8192, 112128), (16384, 194048)) if bound <= cap)
        add(scratch + 384, 128)
    return (cursor + 127) // 128 * 128 + 16384


def scan_plan(inputs, placement):
    """Scan uses the current Post results and holds no model constants."""
    if inputs["options"]["index_ratio"] == 1:
        return {}, _c1_fields(inputs, placement, graph=True)[0]
    return {}, _scan_fields(inputs, placement)[0]


# ── Request Preparation ───────────────


def graph_fields(inputs, placement):
    """Generate only the owning layer's page slices and writable header columns."""
    if inputs["options"]["index_ratio"] == 1:
        return _c1_fields(inputs, placement, graph=True)[1]
    _, pages, roots, _ = _scan_fields(inputs, placement)
    fields = {"Scan.pages.C2": {c: v.tobytes() for c, v in pages.items()}}
    if inputs["observe_roots"]:
        fields["C2.root"] = dict.fromkeys(roots)
    return fields


def bind_scan_fields(batch, inputs, placement):
    """Bind C2 pages and selections in the layer batch, held through FA and any L3 borrow."""
    if inputs["options"]["index_ratio"] == 1:
        return _bind_c1(batch, inputs, placement)
    _, slices, roots, receivers = _scan_fields(inputs, placement)
    args, columns = TaskArgs(), {}
    # Owners 0..7 read split pages from K. Only active remote readers need a page slice.
    cores = sorted(slices)
    addresses, _ = allocate_frames(batch, cores, [slices[c].nbytes for c in cores])
    pages = []
    for core, address in zip(cores, addresses, strict=True):
        data = slices[core]
        page = address.tensor((data.nbytes,), DataType.UINT8)
        batch.input(page, child=0, core=core, address=address, data=data.tobytes())
        args.add_tensor(page, TensorArgType.INPUT)
        pages.append(page)
    columns["Scan.pages.C2"] = tuple(pages)

    # K138 writes count and live IDs. The host owns the remaining -1 words in each short column.
    def bind_headers(name, targets):
        cores = sorted(targets)
        addresses, cleanup = allocate_frames(batch, cores, 2052)
        tensors, endpoints = [], {}
        for core, address in zip(cores, addresses, strict=True):
            token = targets[core]
            live = 1 + min(512, (placement.start + token + 1) // 2)
            tensor = address.tensor((2052,), DataType.UINT8)
            out = batch.output(address.tensor((4 * live,), DataType.UINT8), child=0, core=core, address=address)
            if live < 513:
                tail = address + 4 * live
                batch.input(
                    tail.tensor((4 * (513 - live),), DataType.UINT8),
                    child=0,
                    core=core,
                    address=tail,
                    data=b"\xff" * (4 * (513 - live)),
                )
            args.add_tensor(tensor, TensorArgType.INOUT if live < 513 else TensorArgType.OUTPUT_EXISTING)
            tensors.append(tensor)
            endpoints[core] = Endpoint(address, 2052, 0, core, out.device)
        columns[name] = tuple(tensors)
        return endpoints, cleanup

    # Entry takes physical core order. FA consumers use token order within each receiver panel.
    selected, root_cleanup = bind_headers("C2.root", roots)
    heads, _ = bind_headers("C2.fa", receivers)
    return dict(
        args=args,
        roots=columns,
        root_cleanup=root_cleanup,
        selected_positions=tuple(selected[c] for c in sorted(roots, key=roots.get)),
        headers=tuple(heads[c] for panel in placement.receivers for c in panel),
    )


@dataclass
class Projection:
    batch: object
    layout: object
    operands: dict


class _Replicas:
    """Only the owning cache and a borrowing SRAM batch retain image data."""

    def __init__(self, worker):
        self.lock = worker._fixed_memory_lock
        self.live = WeakSet()
        self.readers = Counter()
        self.pending = set()
        self.outputs = set()

    @classmethod
    def for_worker(cls, worker):
        if not hasattr(worker, "_scan_replicas"):
            worker.__dict__.setdefault("_scan_replicas", cls(worker))
        return worker._scan_replicas

    def check_writer(self, spans):
        with self.lock:
            if any(image.overlaps(spans) for image in self.readers):
                raise ValueError("cache generation has active readers")
            if any(image.overlaps(spans) for image in self.pending):
                raise ValueError("overlapping cache publication")
            if any(a < end and start < b for a, b in self.outputs for start, end in spans):
                raise ValueError("cache overlaps prepared Scan output")

    def invalidate_overlaps(self, spans):
        with self.lock:
            self.check_writer(spans)
            self.retire({image for image in self.live if image.overlaps(spans)})

    def retire(self, images):
        self.live.difference_update(images)
        for image in images:
            image.worker._release_fixed_inputs(image)

    def reserve_output(self, batch, window, offset, size):
        worker = batch.worker
        with self.lock:
            for identity, start, length in worker._fixed_input_ranges:
                if identity == window.identity and offset < start + length and start < offset + size:
                    raise ValueError("Scan output overlaps reserved SRAM input")
            span = window.base + offset, window.base + offset + size
            if any(span[0] < end and start < span[1] for start, end in vars(worker).get("_cache_writes", ())):
                raise ValueError("Scan output overlaps pending publication")
            batch.callback(self.release_output, span)
            self.outputs.add(span)

    def release_output(self, span):
        with self.lock:
            self.outputs.discard(span)

    def release(self, images):
        with self.lock:
            self.readers -= Counter(images)


@dataclass(frozen=True, eq=False)
class ReplicaImage:
    worker: object
    data: bytes
    endpoints: tuple
    generation: object
    shape: tuple
    name: str
    owners: tuple

    @property
    def live(self):
        return self in self.worker._scan_replicas.live

    def overlaps(self, spans):
        return any(
            ep.address.base < end and start < ep.address.base + ep.nbytes
            for ep in self.endpoints
            for start, end in spans
        )

    def verify(self, worker, devices, binding, *, words=None, batch=None):
        if self.worker is not worker:
            raise ValueError("replica belongs to another Worker")
        if (
            not self.live
            or binding["shape"] != self.shape
            or tuple(binding["endpoints"]) != self.owners
            or tuple(binding["endpoints"].values()) != self.endpoints
        ):
            raise ValueError("stale cache generation")
        if words is not None and _page_table(words).tobytes() != self.data:
            raise ValueError("cache page table differs from published order")
        if any(ep.device_id != devices[0] for ep in self.endpoints):
            raise ValueError("wrong cache Device")


@dataclass
class PoolUpload:
    address: object
    data: bytes
    batch: object
    owner: object

    def publish(self, worker, copy):
        if self.batch.worker is not worker or self.owner.published:
            raise ValueError("invalid pool generation")
        self.owner.published = False
        copy(worker, self.address, self.data)
        self.owner.published = True


@contextmanager
def _stage(worker, data):
    host = worker.create_buffer(len(data))
    try:
        host.host_view()[:] = data
        yield host
    finally:
        worker.release_buffer(host)


def _page_table(words):
    table = np.asarray(words)
    if (
        table.ndim != 1
        or not table.size
        or table.dtype.kind not in "iu"
        or np.any(table < 0)
        or np.any(table >= table.size)
    ):
        raise ValueError("invalid cache page table")
    return table.astype("<u4", copy=True)


def _check_allocations(worker, spans, windows):
    with worker._fixed_memory_lock:
        for identity, offset, size in worker._bound_input_ranges:
            if identity in windows:
                base = windows[identity] + offset
                if any(base < end and start < base + size for start, end in spans):
                    raise ValueError("cache overlaps borrowed SRAM input")
        for allocation, _, _, size in worker._fixed_allocations.values():
            if any(allocation.base < end and start < allocation.base + size for start, end in spans):
                raise ValueError("cache overlaps allocated SRAM")


def _replicas(worker, arrays, owners, offsets, devices, placement):
    device = device_id(worker, devices)
    memory = worker.device_memory()
    result = {}
    spans = []
    windows = {}
    generation = object()
    for name, data in arrays.items():
        data = np.ascontiguousarray(data)
        endpoints = {}
        for owner in owners:
            child, core = placement[owner] if placement else (0, physical_core_id(owner))
            offset = offsets[name]
            window = memory.get_base_addr(coreid=core)
            if child or offset < 0 or offset % 4 or offset + data.nbytes > window.nbytes:
                raise ValueError("invalid cache replica")
            windows[window.identity] = window.base
            start = window.base + offset
            if any(start < b and a < start + data.nbytes for a, b in spans):
                raise ValueError("overlap between cache replicas")
            spans.append((start, start + data.nbytes))
            endpoints[owner] = Endpoint(window + offset, data.nbytes, 0, core, device)
        result[name] = dict(
            shape=data.shape,
            owner_placement={o: (0, v.core) for o, v in endpoints.items()},
            endpoints=endpoints,
            image=ReplicaImage(worker, data.tobytes(), tuple(endpoints.values()), generation, data.shape, name, owners),
        )
    registry = _Replicas.for_worker(worker)
    images = tuple(binding["image"] for binding in result.values())
    try:
        with registry.lock:
            registry.check_writer(spans)
            if any(image.overlaps(getattr(worker, "_cache_writes", ())) for image in images):
                raise ValueError("overlapping cache publication")
            replaced = {image for image in registry.live if image.overlaps(spans)}
            _check_allocations(worker, spans, windows)
            for image in images:
                for ep in image.endpoints:
                    worker._bind_fixed_input(ep.child, ep.tensor(), (ep.nbytes,), DataType.UINT8, (1,), owner=image)
            registry.pending.update(images)
        for image in images:
            with _stage(worker, image.data) as host:
                if image is images[0]:
                    # Readers can acquire the old image during staging. Any copy can modify its destination.
                    with registry.lock:
                        if not replaced.isdisjoint(registry.readers):
                            raise ValueError("cache generation has active readers")
                        _check_allocations(worker, spans, windows)
                        registry.retire(replaced)
                for ep in image.endpoints:
                    worker.copy_to(ep.address, host)
        with registry.lock:
            registry.live.update(images)
    except BaseException:
        with registry.lock:
            registry.retire(images)
        raise
    finally:
        with registry.lock:
            registry.pending.difference_update(images)
    return result


def bind_index_cache(
    worker, split_table, combined_table, *, owners, offsets, initial, device_ids=(0,), owner_placement=None
):
    """Publish independent read-only split and combined cache replicas."""
    data = {k: np.asarray(initial[k]) for k in ("split_k", "split_s", "combined_k")}
    owners = tuple(owners)
    if owners != tuple(range(8)):
        raise ValueError("expected eight ordered cache owners")
    data.update(split_pages=_page_table(split_table), combined_pages=_page_table(combined_table))
    for name, width in (("split_k", 64), ("split_s", 4), ("combined_k", 544)):
        if data[name].dtype != np.uint8 or data[name].shape[1:] != (width,):
            raise ValueError("invalid packed index cache")
    rows = len(data["split_k"])
    if (
        rows < 128 * len(data["split_pages"])
        or len(data["split_s"]) != rows
        or len(data["combined_k"]) < 16 * len(data["combined_pages"])
    ):
        raise ValueError("short index cache")
    result = _replicas(worker, data, owners, offsets, device_ids, owner_placement)
    return dict(result, split_table=data["split_pages"], combined_table=data["combined_pages"])


def bind_main_cache(worker, pool, table, *, owners, offset, page_offset, device_ids=(0,), owner_placement=None):
    """Publish the main GM image and its per-owner page tables."""
    table = _page_table(table)
    data = np.asarray(pool)
    window = worker.device_memory().get_base_addr(memory="global")
    if (
        data.dtype != np.uint8
        or data.shape[1:] != (320,)
        or len(data) < 128 * len(table)
        or offset < 0
        or offset + data.nbytes > window.nbytes
    ):
        raise ValueError("invalid main cache")
    address = window + offset
    with attention.pool_write(worker, address, data.nbytes):
        pages = _replicas(worker, {"pages": table}, tuple(owners), {"pages": page_offset}, device_ids, owner_placement)
        with _stage(worker, data.tobytes()) as host:
            worker.copy_to(address, host)
    return dict(
        pages,
        table=table,
        pool=dict(
            worker=worker,
            device_ids=tuple(device_ids),
            shape=data.shape,
            global_offset=offset,
            addresses=(address,),
            home_tensors=(address.tensor(data.shape, DataType.UINT8),),
        ),
    )


def _cache_images(worker, cache, devices, *, batch=None):
    if cache is None:
        return ()
    names = ("split_k", "split_s", "split_pages")
    images = tuple(cache[name].get("image") for name in names)
    if not all(isinstance(image, ReplicaImage) for image in images):
        raise ValueError("missing index cache generation")
    registry = _Replicas.for_worker(worker)
    with registry.lock:
        for name, image in zip(names, images, strict=True):
            if image.overlaps(vars(worker).get("_cache_writes", ())):
                raise ValueError("cache generation has a pending writer")
            words = cache["split_table"] if name == "split_pages" else None
            image.verify(worker, devices, cache[name], words=words)
            if image.name != name or image.generation is not images[0].generation:
                raise ValueError("mixed index cache generations")
        if batch is not None:
            batch.callback(registry.release, images)
            registry.readers.update(images)
    return images


def prepare(worker, inputs, *, mode, device_ids=None, workspace_offset=0, global_offset=0, front=None):
    """Prepare all direct fields before allowing any independent invocation."""
    _require_worker(worker)
    device_id(worker, device_ids)
    with SramBinding(worker) as batch:
        result = bind_direct(batch, inputs, mode=mode, workspace_offset=workspace_offset, global_offset=global_offset)
        result.task_args.add_scalar(0)
        return result


def prepare_reindex(worker, inputs, *, device_ids=None, workspace_offset=0, global_offset=0):
    """One batch and one entry own both the candidate rescan and K134."""
    _require_worker(worker)
    device_id(worker, device_ids)
    prior = getattr(worker, "_attention_pool", None)
    if prior and prior.batch._state != "closed":
        raise ValueError("overlap with retained attention pool")
    if inputs.get("cand_pool") is None:
        raise ValueError("reindex requires the ordered candidate lists")
    with SramBinding(worker) as batch:
        scan = bind_direct(
            batch, inputs, mode=RetrievalMode.C1, workspace_offset=workspace_offset, global_offset=global_offset
        )
        values = dict(
            inputs,
            query=inputs["q"],
            selection_scan=scan,
            selection_fa=scan.outputs["selection_fa"],
            global_offset=global_offset,
        )
        fa = attention.prepare(worker, values, batch=batch, placement=inputs.get("core_ids"))
        scan.fa = fa
        combined = TaskArgs()
        for i in range(scan.task_args.tensor_count()):
            combined.add_tensor(scan.task_args.tensor(i), scan.task_args.tag(i))
        other = fa["tasks"]
        for i in range(other.tensor_count()):
            combined.add_tensor(other.tensor(i), other.tag(i))
        for i in range(scan.task_args.scalar_count()):
            combined.add_scalar(scan.task_args.scalar(i))
        scan.task_args = combined
        scan.task_args.add_scalar(1)
        for i in range(other.scalar_count()):
            scan.task_args.add_scalar(other.scalar(i))
    try:
        attention.publish_pool(fa)
    except BaseException:
        batch.close()
        raise
    return scan, fa


def bind_direct(batch, inputs, *, mode, projection=None, workspace_offset=0, global_offset=0):
    worker = batch.worker
    _require_worker(worker)
    if not isinstance(mode, RetrievalMode) or workspace_offset < 0 or workspace_offset % 4:
        raise ValueError("invalid Scan mode or workspace offset")
    start, ratio = inputs["start"], inputs["ratio"]
    if type(start) is not int or not 0 <= start <= 131064 or ratio not in (1, 2):
        raise ValueError("invalid Scan history")
    devices = (device_id(worker),)
    mapping = placement_override(inputs.get("core_ids"))
    cache = inputs.get("index_cache")
    # The projected K writeback composition validates and retains its own cache.
    images = _cache_images(worker, cache, devices, batch=batch) if projection is None else ()
    table = np.asarray(cache["split_table"] if cache else inputs["history"][0], "<u4")
    slots = {t: tuple((0, physical_core_id(o, mapping)) for o in group) for t, group in enumerate(LI_GROUPS)}
    if projection is not None:
        if projection.batch is not batch or projection.layout.start != start:
            raise ValueError("wrong Scan projection")
        slots = dict(enumerate(projection.layout.slots))
    rescan = inputs.get("cand_pool") is not None
    if rescan and mode != RetrievalMode.C1:
        raise ValueError("only C1 supports candidate rescoring")
    headers = {}
    if rescan:
        if len(inputs["cand_pool"]) != 8:
            raise ValueError("expected eight candidate lists")
        for t, row in enumerate(inputs["cand_pool"]):
            ids = np.asarray(row)
            if (
                ids.ndim != 1
                or len(ids) > 2048
                or (len(ids) and ids.dtype.kind not in "iu")
                or np.any(ids < 0)
                or (np.any(ids >= (start + t + 8) // 8) or len(np.unique(ids)) != len(ids))
            ):
                raise ValueError("candidate block exceeds visible history")
            h = np.full((1, 2049), -1, "<i4")
            h[0, 0] = len(ids)
            h[0, 1 : 1 + len(ids)] = ids
            headers[LI_GROUPS[t][0]] = h
    rows = cache["split_k"]["shape"][0] if cache else len(inputs["read_only_cache"]["split_k"])
    if (
        table.ndim != 1
        or len(table) * 128 < (start + 8) // ratio
        or np.any(table >= len(table))
        or rows < len(table) * 128
    ):
        raise ValueError("invalid or short scan page table")
    if "candidate_offset" in inputs:
        start_byte = inputs["candidate_offset"]
        if (
            type(start_byte) is not int
            or start_byte < 0
            or start_byte % 4
            or mode != RetrievalMode.C1
            or rescan
            or ratio != 1
        ):
            raise ValueError("candidate_offset requires a full C1 scan and an aligned SRAM destination")
        if start_byte < workspace_offset + 2180 and workspace_offset + 128 < start_byte + 8196:
            raise ValueError("candidate destination overlaps FA header")
    direct = SimpleNamespace(
        batch=batch,
        device_ids=devices,
        inputs=inputs,
        c1=mode == RetrievalMode.C1,
        slots=slots,
        projection=projection,
        outputs={},
        output_addresses={},
        arenas={},
        cache_sources={},
        fa=None,
        task_args=TaskArgs(),
        frames={},
        fixed_regions=bool(workspace_offset),
        rescan=rescan,
        cache=cache,
        cache_images=images,
    )
    _bind_stripes(direct, table, rows, headers, workspace_offset)
    return direct


# ── Execution ─────────────────────────


def launch(worker, handle, binding, config):
    _require_worker(worker)
    if worker is not binding.batch.worker:
        raise ValueError("SRAM binding belongs to another Worker")
    if binding.projection is None:
        images = _cache_images(worker, binding.inputs.get("index_cache"), binding.device_ids)
        if images != binding.cache_images:
            raise ValueError("prepared cache generation changed")
    return binding.batch.launch(handle, binding.task_args, config)


def launch_reindex(worker, handle, scan, fa, config):
    if scan.fa is not fa or scan.batch is not fa["batch"]:
        raise ValueError("reindex requires one prepared batch")
    fa.validate()
    return launch(worker, handle, scan, config)


# ── Private Implementation ────────────


def _header_image(words, visible):
    return None if visible >= words - 1 else b"\xff" * (4 * words)


def _candidate_image(inputs, t, blocks, incoming):
    if incoming:
        source = inputs["incoming"]
        n = int(source["lengths"][t])
        ids = np.asarray(source["candidates"][t])
        if (
            not 0 <= n <= min(2048, blocks)
            or ids.shape != (2048,)
            or ids.dtype.kind not in "iu"
            or (
                np.any(ids[:n] < 0)
                or np.any(ids[:n] >= blocks)
                or len(np.unique(ids[:n])) != n
                or np.any(ids[n:] != -1)
            )
        ):
            raise ValueError("invalid C1 candidate header")
        candidate = np.concatenate(([n], ids)).astype("<i4").tobytes()
    else:
        candidate = _header_image(2049, blocks)
    return candidate


def _scan_budget(inputs, placement, parts, stripe, visible, core):
    if not inputs.get("publish_layer_output"):
        return _frame_size(parts, stripe, visible, placement.rescan) + (24576 if core < 8 else 0)
    # Total grants include all published headers and local cache service for this role.
    if placement.start == 8:
        kib = 48 if not stripe else 56 if parts[stripe].rows else 17
    else:
        kib = 72 if not stripe else 57
    if inputs.get("graph_inputs"):
        kib += (0 if placement.rescan else 9) + (3 if stripe < 10 else 0)
    return (kib + 24 * (core < 8)) * 1024


def _c1_fields(inputs, placement, *, graph):
    start = placement.start
    rescan = placement.rescan
    if start != inputs["options"]["index_start"] or start not in (8, 640, 1016, 131064):
        raise ValueError("invalid C1 start")
    table = np.asarray(inputs["index"]["history"][0])
    count = (start + 135) // 128
    if (
        table.dtype != np.dtype("<u4")
        or table.shape != (count,)
        or not np.array_equal(np.sort(table), np.arange(count))
    ):
        raise ValueError("invalid C1 page mapping")
    sizes, pages, candidates, heads, live = {}, {}, {}, {}, {}
    for t, owners in enumerate(LI_GROUPS):
        visible = start + t + 1
        parts = partition(visible, rescan=rescan)
        slots = tuple((0, physical_core_id(o)) for o in owners)
        if (
            placement.sites[t] != slots
            or placement.merges[t] != slots[0]
            or placement.rows[t] != tuple(f.rows for f in parts)
        ):
            raise ValueError("C1 Scan placement differs from projection")
        blocks = (visible + 7) // 8
        candidate = None if graph else _candidate_image(inputs, t, blocks, rescan)
        for stripe, (_, core) in enumerate(slots):
            sizes[core] = _scan_budget(inputs, placement, parts, stripe, visible, core)
            if parts[stripe].rows and (core >= 8 or (rescan and not graph)):
                span = slice(None) if rescan else scan_page_slice(start, 1, t, stripe)
                pages[core] = table[span].tobytes()
            if graph and inputs.get("graph_inputs"):
                if stripe in inputs["observe_stripes"]:
                    heads[core] = None
            else:
                if not graph or not rescan:
                    candidates[core] = candidate
                if stripe < 10:
                    heads[core] = None if graph else _header_image(513, visible)
            if not graph:
                live[core] = (4 * (1 + min(blocks, 2048)), 4 * (1 + min(visible, 512)))
    fields = {"Scan.pages.C1": pages}
    if candidates:
        fields["C1.candidate"] = candidates
    if heads:
        fields["C1.fa"] = heads
    return sizes, fields, live


def _bind_c1(batch, inputs, placement):
    _, fields, live = _c1_fields(inputs, placement, graph=False)
    args, roots, heads = TaskArgs(), {}, {}
    candidate = []
    for name, values in fields.items():
        cores = sorted(values)
        pages = name == "Scan.pages.C1"
        candidates = name == "C1.candidate"
        sizes = [len(values[c]) if pages else 8196 if candidates else 2052 for c in cores]
        addresses, _ = allocate_frames(batch, cores, sizes)
        tensors = []
        for core, size, address in zip(cores, sizes, addresses, strict=True):
            tensor = address.tensor((size,), DataType.UINT8)
            if pages or candidates and placement.rescan:
                batch.input(tensor, child=0, core=core, address=address, data=values[core])
                tag = TensorArgType.INPUT
            else:
                n = live[core][0 if candidates else 1]
                out = batch.output(address.tensor((n,), DataType.UINT8), child=0, core=core, address=address)
                if n < size:
                    tail = address + n
                    batch.input(
                        tail.tensor((size - n,), DataType.UINT8),
                        child=0,
                        core=core,
                        address=tail,
                        data=values[core][n:],
                    )
                tag = TensorArgType.INOUT if n < size else TensorArgType.OUTPUT_EXISTING
                if not candidates:
                    heads[core] = Endpoint(address, size, 0, core, out.device)
            args.add_tensor(tensor, tag)
            if candidates:
                candidate.append(Endpoint(address, size, 0, core, device_id(batch.worker)))
            tensors.append(tensor)
        roots[name] = tuple(tensors)
    headers = tuple(heads[physical_core_id(o)] for group in LI_GROUPS for o in group[:10])
    return dict(args=args, roots=roots, candidate=tuple(candidate), headers=headers, selected_positions=headers[::10])


def _scan_fields(inputs, placement):
    start = placement.start
    options = inputs["options"]
    if start not in (1, 1023, 131064) or start != options["index_start"] or options["index_ratio"] != 2:
        raise ValueError("unsupported C2 Scan context")
    pages = np.asarray(inputs["index"]["history"][0])
    count = (start + 8 + 255) // 256
    if (
        pages.dtype != np.dtype("<u4")
        or pages.shape != (count,)
        or not np.array_equal(np.sort(pages), np.arange(count))
    ):
        raise ValueError("invalid C2 split page order")
    # Both Index Post and FA must agree with the Scan stripe placement before allocation.
    slices, sizes, roots, receivers = {}, {}, {}, {}
    cache = frozenset((0, i) for i in range(8))
    for t, owners in enumerate(LI_GROUPS):
        remap = placement.slots[0][0] == (0, 113)
        slots = tuple(
            (0, 113 if remap and o == 0 else 0 if remap and o == 113 else physical_core_id(o)) for o in owners
        )
        fragments = partition((start + t + 1) // 2)
        sites, merge = choose_sites(slots, fragments, cache, pinned=remap)
        if (
            placement.slots[t] != slots
            or placement.sites[t] != sites
            or placement.cache_sites != cache
            or placement.rows[t] != tuple(f.rows for f in fragments)
            or placement.merges[t] != merge
            or (not remap and merge != slots[0])
        ):
            raise ValueError("C2 Scan differs from Index or Cache placement")
        roots[slots[0][1]] = t
        for s, (_, core) in enumerate(sites):
            if core >= 8 and fragments[s].rows:
                slices[core] = pages[scan_page_slice(start, 2, t, s)]
            frame = (192640 if core == merge[1] else 149632) if start != 1 else (56960 if core == merge[1] else 16512)
            if start == 1023:
                frame = 70528 if core == merge[1] else 57216
            if remap:
                frame = 56960 if s in (0, 14) else 16512
            if inputs.get("graph_inputs"):
                sizes[core] = ((61 if core == merge[1] else 20) + 24 * (core < 8)) * 1024
            else:
                sizes[core] = frame + (24576 if core < 8 else 0)
        for slot, (_, core) in enumerate(slots[:10]):
            if placement.receivers[t // 2][10 * (t % 2) + slot] != core:
                raise ValueError("C2 Scan differs from FA placement")
            receivers[core] = t
    return sizes, slices, roots, receivers


def _core(work_dir, pto_isa_root, source, signature, *, platform):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=signature,
        binary=compiler.compile_incore(
            str(HERE / "kernels/incore" / source),
            core_type="",
            build_dir=str(work_dir),
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def _chip(work_dir, source, signature, kernels, *, platform):
    return ChipCallable.build(
        platform=platform,
        signature=signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph", str(HERE / "kernels/orchestration" / source), build_dir=str(work_dir)
        ),
        children=kernels,
    )


def scan_page_slice(start, ratio, token, stripe):
    """Mirror index_scan_tile::run, with eight positions per block and 16 blocks per page."""
    blocks = ((start + token + 1) // ratio + 7) // 8
    stripes = len(LI_GROUPS[token])
    first = blocks * stripe // stripes
    end = blocks * (stripe + 1) // stripes
    return slice(first // 16, (end + 15) // 16) if first < end else slice(0, 0)


def _fa_sites(plan):
    if plan.c1:
        return {}
    sites = {}
    for token, slots in plan.slots.items():
        destination = slots[:10]
        if plan.projection is not None:
            panel, local = divmod(token, 2)
            cores = plan.projection.layout.receivers[panel][10 * local : 10 * (local + 1)]
            destination = tuple((0, core) for core in cores)
        for lane, site in enumerate(destination):
            sites[site] = token, lane // 5, lane % 5
    return sites


def _candidate_rows(visible, stripe, header):
    # This Host header has already been validated. The device still partitions its own live copy.
    n = int(header[0])
    first, end = n * stripe // STRIPES, n * (stripe + 1) // STRIPES
    rows = 8 * (end - first)
    if visible % 8 and visible // 8 in header[1 + first : 1 + end]:
        rows -= 8 - visible % 8
    return rows


def host_cache_sites(inputs, placement, *, headers):
    """Place eight K/S replicas at the largest co-consumed ranges across the whole die."""
    rescan = inputs.get("cand_pool") is not None
    observed = inputs.get("observe_scores", False)
    loads = []
    for token in range(8):
        visible = (inputs["start"] + token + 1) // inputs["ratio"]
        parts = partition(visible, rescan=rescan)
        sites = [placement[token, stripe] for stripe in range(STRIPES)]
        if not (rescan or observed):
            # At equal K traffic the largest summary belongs on the selection root.
            winner = max(
                range(STRIPES),
                key=lambda s: parts[s].take + ((parts[s].end - parts[s].first) if inputs["ratio"] == 1 else 0),
            )
            sites[0], sites[winner] = sites[winner], sites[0]
        for stripe, part in enumerate(parts):
            if headers:
                count = _candidate_rows(visible, stripe, headers[LI_GROUPS[token][0]][0])
            else:
                count = part.rows
            loads.append(((count + 7) // 8 * 8 if observed else count, sites[stripe]))
    return tuple(site for _, site in sorted(loads, key=lambda pair: -pair[0])[:8])


def _bind_replicas(scan, rows, replicas, allocate):
    storage = {}
    args = scan.task_args
    device = scan.device_ids[0]
    inputs = scan.inputs
    batch = scan.batch
    for name, width in (("split_k", 64), ("split_s", 4)):
        if scan.cache:
            binding = scan.cache[name]
            endpoints = binding["endpoints"]
            for rank, ep in endpoints.items():
                if (ep.child, ep.core) != replicas[rank] or ep.nbytes != width * rows or ep.device_id != device:
                    raise ValueError("invalid cache replica")
                if scan.projection is None:
                    ep.protected_input(batch)
                    args.add_tensor(ep.tensor(), TensorArgType.INPUT)
        else:
            data = np.asarray(inputs["read_only_cache"][name])
            if data.dtype != np.uint8 or data.shape != (rows, width):
                raise ValueError("invalid split cache shape")
            payload = data.tobytes()
            endpoints = {
                k: allocate(c, len(payload), TensorArgType.INPUT, payload) for k, (_, c) in enumerate(replicas)
            }
            binding = dict(endpoints=endpoints, shape=data.shape)
        storage[name] = endpoints
        scan.outputs[name] = binding
    if "main_cache" in inputs:
        scan.outputs["compressed_pool"] = inputs["main_cache"]["pool"]
    return storage


def _direct_plan(scan, local):
    inputs = scan.inputs
    start, ratio = inputs["start"], inputs["ratio"]
    rescan = scan.rescan
    full = ratio == 1 and not rescan
    observe = bool(inputs.get("observe_scores"))
    assignments = []
    for t, slots in scan.slots.items():
        parts = partition((start + t + 1) // ratio, rescan=rescan)
        if scan.projection:
            layout = scan.projection.layout
            assignment, merge = layout.sites[t], layout.merges[t]
            if set(assignment) != set(slots) or layout.rows[t] != tuple(f.rows for f in parts):
                raise ValueError("Scan and Post disagree")
        elif scan.c1 or ratio == 1:
            assignment = full_sites(slots, parts, local) if full and not observe else slots
            merge = slots[0]
        else:
            assignment, merge = choose_sites(slots, parts, local, pinned=observe)
        assignments.append((assignment, merge, parts))
    check_scan_groups([a for a, _, _ in assignments])
    sizes = {}
    limit = ((start + 8) // ratio + 7) // 8
    padded = max(16, 1 << (max(1, (limit + 14) // 15) - 1).bit_length()) * 8 if observe else 0
    for t, (assignment, merge, parts) in enumerate(assignments):
        for stripe, (_, core) in enumerate(assignment):
            root = assignment.index(scan.slots[t][0])
            size = _frame_size(
                parts,
                stripe,
                (start + t + 1) // ratio,
                rescan,
                ratio=ratio,
                merge=assignment.index(merge),
                root=root,
                score_rows=padded,
            )
            if not scan.c1 and full and stripe == root:
                size += 8320
            sizes[core] = size
    return assignments, sizes


def _bind_direct_stripe(scan, allocate, storage, table, headers, rank, owner, frame, all_blocks):
    inputs = scan.inputs
    weights = scan.output_addresses["scan_weights"]
    blocks = scan.output_addresses["candidate_blocks"]
    selected = scan.output_addresses["selected_positions"]
    t, s = frame.token, frame.stripe
    core = frame.site[1]
    f = frame.fragment
    visible = frame.visible
    full = inputs["ratio"] == 1 and not scan.rescan
    start, ratio = inputs["start"], inputs["ratio"]
    rescan = scan.rescan
    slot = frame.sites.index(frame.root) != s
    if f.rows:
        scan.cache_sources[t, s] = tuple(storage[k][rank].address for k in ("split_k", "split_s"))
        if scan.projection:
            for name in ("scan_q", "scan_weights"):
                view = scan.projection.operands[name][t, s]
                if view.core != core:
                    raise ValueError("projected Scan input is not local")

        else:
            q = np.asarray(inputs["query_codes"][t])
            w = np.asarray(inputs["scan_weights"][t])
            if q.dtype != np.uint8 or q.size != 2176 or w.size != 32:
                raise ValueError("invalid query or weight")
            allocate(core, 2176, TensorArgType.INPUT, q.tobytes())
            weights[owner] = allocate(core, 64, TensorArgType.INPUT, bf16_bytes(w))
        pages = table if rescan else table[scan_page_slice(start, ratio, t, s)]
        allocate(core, pages.nbytes, TensorArgType.INPUT, pages.tobytes())
    if rescan:
        allocate(core, 8196, TensorArgType.INPUT, headers[LI_GROUPS[t][0]].tobytes())
    if full and not scan.c1 and not slot:
        ep = scan.arenas[t, s].slice(frame.length - 8196, 8196)
        blocks[owner] = all_blocks[owner] = ep
    if full and scan.c1:
        ep = allocate(
            core,
            8196,
            TensorArgType.OUTPUT_EXISTING,
            live=4 * (1 + min(2048, (visible + 7) // 8)),
            offset=inputs.get("candidate_offset"),
        )
        all_blocks[owner] = ep
        if not slot:
            blocks[owner] = ep
    if not slot and not scan.c1:
        selected[owner] = allocate(core, 2052, TensorArgType.OUTPUT_EXISTING, live=4 * (1 + min(512, visible)))


def _bind_stripes(scan, table, rows, headers, workspace_offset):
    """Bind cache replicas, stripe-local data and the actual publication destinations."""
    batch = scan.batch
    args = scan.task_args
    inputs = scan.inputs
    device = scan.device_ids[0]
    symbols = {site: (t, s) for t, slots in scan.slots.items() for s, site in enumerate(slots)}
    if len(symbols) != 120:
        raise ValueError("Scan requires 120 distinct cores")
    sites = {key: site for site, key in symbols.items()}
    if scan.cache:
        replicas = tuple((ep.child, ep.core) for ep in scan.cache["split_k"]["endpoints"].values())
    else:
        replicas = host_cache_sites(inputs, sites, headers=headers)
    if len(set(replicas)) != 8:
        raise ValueError("Scan requires eight independent split replicas")

    def allocate(core, size, role, data=None, live=None, offset=None, address=None):
        if address is None and offset is None:
            (address,), _ = allocate_frames(batch, (core,), size)
        elif address is None:
            base = batch.worker.device_memory().get_base_addr(coreid=core)
            if offset < 0 or offset + size > base.nbytes or offset % 4:
                raise ValueError("invalid Scan header placement")
            _Replicas.for_worker(batch.worker).reserve_output(batch, base, offset, size)
            address = base + offset
        ep = Endpoint(address, size, 0, core, device)
        tag = role
        if role == TensorArgType.OUTPUT_EXISTING:
            batch.output(ep.slice(0, live).tensor(), child=0, core=core, address=address)
            if live < size:
                tag = TensorArgType.INOUT
                tail = ep.slice(live, size - live)
                batch.input(tail.tensor(), child=0, core=core, address=tail.address, data=b"\xff" * (size - live))
        elif role == TensorArgType.INPUT:
            batch.input(ep.tensor(), child=0, core=core, address=address, data=data)
        else:
            batch.workspace(ep.tensor(), child=0, core=core, address=address)
        args.add_tensor(ep.tensor(), tag)
        return ep

    # Header identity stays stable across requests even if candidate counts move the cache servers.
    locations = {}
    if scan.c1:
        cores = [core for slots in scan.slots.values() for _, core in slots[:10]]
        addresses, _ = allocate_frames(batch, cores, 2052)
        locations = dict(zip(cores, addresses, strict=True))
    storage = _bind_replicas(scan, rows, replicas, allocate)
    local = set(replicas)
    assignments, sizes = _direct_plan(scan, local)
    start, ratio = inputs["start"], inputs["ratio"]
    observe = bool(inputs.get("observe_scores"))
    rescan = scan.rescan
    full = ratio == 1 and not rescan
    shared = {core: allocate(core, 24576 + sizes.get(core, 0), TensorArgType.INOUT) for _, core in replicas}

    active = {site for a, _, parts in assignments for site, f in zip(a, parts, strict=True) if f.rows}
    ranks = [r for r, x in enumerate(replicas) if x in symbols] or list(range(8))
    remote = iter(r for r in ranks if rescan and replicas[r] not in active)
    fa = (
        dict(_fa_sites(scan))
        if not scan.c1
        else {scan.slots[t][s]: (t, s // 5, s % 5) for t in range(8) for s in range(10)}
    )
    flags = int(scan.c1) | int(rescan) << 1 | int(observe) << 2 | ratio << 3
    words = []
    words.append(start)
    words.append(flags | (32 if scan.projection else 0))
    words.append(rows)
    words.append(sum(c << (8 * i) for i, (_, c) in enumerate(replicas)))
    selected, blocks, heads, all_blocks, weights, scores = {}, {}, {}, {}, {}, {}
    scan.output_addresses = dict(
        selected_positions=selected, candidate_blocks=blocks, scan_weights=weights, scan_scores=scores
    )
    for t, (assignment, merge, parts) in enumerate(assignments):
        visible = (start + t + 1) // ratio
        slots = scan.slots[t]
        for s, ((child, core), f) in enumerate(zip(assignment, parts, strict=True)):
            slot = slots.index((child, core))
            owner = LI_GROUPS[t][slot]
            rank = (
                replicas.index((child, core))
                if (child, core) in local
                else (next(remote, owner % 8 if owner % 8 in ranks else ranks[owner % len(ranks)]) if f.rows else 0)
            )
            words.append(core | slot << 8 | assignment.index(merge) << 12 | rank << 16)
            size = sizes[core]
            frame = shared[core].slice(0, size) if core in shared else allocate(core, size, TensorArgType.INOUT)
            scan.arenas[t, s] = frame
            if observe:
                limit = ((start + 8) // ratio + 7) // 8
                padded = max(16, 1 << (max(1, (limit + 14) // 15) - 1).bit_length()) * 8
                score_offset = 128 + 2 * (f.end - f.first if full else 0)
                scores[LI_GROUPS[t][s]] = frame.slice(score_offset, 2 * padded)
            scan.frames[t, s] = SimpleNamespace(
                token=t,
                stripe=s,
                fragment=f,
                site=(0, core),
                sites=assignment,
                merge=merge,
                root=slots[0],
                visible=visible,
                length=size,
            )
            _bind_direct_stripe(
                scan,
                allocate,
                storage,
                table,
                headers,
                rank,
                owner,
                scan.frames[t, s],
                all_blocks,
            )
        for i in range(10):
            key = t, i // 5, i % 5
            _, core = next(c for c, k in fa.items() if k == key)
            words.append(core | (256 if (0, core) not in symbols else 0))
            ep = allocate(
                core, 2052, TensorArgType.OUTPUT_EXISTING, live=4 * (1 + min(512, visible)), address=locations.get(core)
            )
            if (0, core) not in symbols:
                allocate(core, 64, TensorArgType.INOUT)
            heads[key] = ep
            if scan.c1 and not i:
                selected[LI_GROUPS[t][0]] = ep
    for word in words:
        args.add_scalar(word)
    scan.outputs.update(selection_fa=heads, selected_positions=selected)
    if full:
        scan.outputs["cand_pool"] = all_blocks


ABSENT = 0xFFFFFFFF
ACTIVE = 1
MERGE = 2
ROOT = 4
C1 = 8
RESCAN = 16
GATHER = 32
RETURN = 64
LOCAL_CACHE = 128
PREPADDED = 256
OBSERVE = 512
CANDIDATES = 1024
FA_REPLICA = 2048
POOL_REPLICA = 4096
SERVER_ARENA_BYTES = 24576
COMM_LEAF_BYTES = 16384
SCRATCH_BYTES = {128: 31232, 1024: 40448, 8192: 112128, 16384: 194048}


def align(n, boundary=512):
    return (n + boundary - 1) // boundary * boundary


def sentinel_offset(capacity):
    return align(2 * (capacity + 32)) + 2 * align(4 * (capacity + 32))


def counter_offset(capacity):
    # The final int32_t in Scratch follows the three arrays of 2048 + 32 selected elements.
    selection_bytes = 4 * (2048 + 32)
    return sentinel_offset(capacity) + 2 * align(selection_bytes) + selection_bytes


def scratch_writes(frame):
    """Union of field prefixes used by successive selections in this arena."""
    rows, total = frame.fragment.rows, frame.total
    blocks = frame.block_capacity
    merged = total if frame.flags & MERGE else 0
    merged_blocks = (frame.visible + 7) // 8 if frame.flags & MERGE and frame.flags & CANDIDATES else 0
    count = max(rows, blocks, merged, merged_blocks)
    if not count:
        return
    if count > frame.capacity:
        raise ValueError("Scan selection exceeds its scratch capacity")

    local = max(min(rows, SELECTION - 1), blocks)
    selected = min(merged, SELECTION - 1)
    if frame.flags & (C1 | CANDIDATES):
        selected = align(selected, 32)
    selected = max(local, selected, align(min(merged_blocks, 2048), 32))
    ids = sentinel_offset(frame.capacity)
    slots = counter_offset(frame.capacity)
    hist = align(slots + 4)
    # C++ Scratch keeps the same alignment and capacity even for a short tile.
    yield 0, 2 * count
    yield align(2 * (frame.capacity + 32)), 4 * count
    yield ids - align(4 * (frame.capacity + 32)), 4 * max(rows, blocks)
    yield ids, 4 * selected
    yield ids + align(4 * (2048 + 32)), 4 * local
    yield slots, 4
    yield hist, 512 * 4
    yield hist + 512 * 4, 4


def _require_worker(worker):
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed DSv4.1 device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", None):
        raise RuntimeError("unconfirmed DSv4.1 registration requires Worker teardown")
