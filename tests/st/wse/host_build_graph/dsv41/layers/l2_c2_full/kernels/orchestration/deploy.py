# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve the physical L2 owners once, from projected inputs through attention."""

from dataclasses import dataclass, field

import numpy as np

from .....common import fixed_global_regions, indexer_qw
from .....common.deployment import LI_GROUPS, core_lists
from .....common.index_cache_binding import index_target_spans
from .....operators.retrieval.kernels.orchestration import deploy as retrieval
from .....operators.retrieval.kernels.orchestration import layout
from .....operators.sparse_attn.kernels.orchestration import deploy as attention
from .publication import Sources, Terminals, front_identity, hold_frames, tensor_identity

MIB = 1024 * 1024
CACHE_OFFSETS = dict(
    split_k=32 * MIB,
    split_s=40 * MIB,
    combined_k=41 * MIB,
    main_pages=50 * MIB,
    split_pages=50 * MIB + 4096,
    combined_pages=50 * MIB + 8192,
)


def _cache_sizes(inputs):
    sp, cp = inputs["index"]["history"][:2]
    sparse = inputs["attention"]
    return dict(
        split_k=128 * len(sp) * 64,
        split_s=128 * len(sp) * 4,
        combined_k=16 * len(cp) * 544,
        main_pages=np.asarray(sparse["table"]).size * 4,
        split_pages=len(sp) * 4,
        combined_pages=len(cp) * 4,
    )


def cache_frames(binding, inputs, child, core):
    if child == 0 and core < 8:
        for name, size in _cache_sizes(inputs).items():
            if name != "main_pages" or core < 4:
                yield name, binding.offset(name, CACHE_OFFSETS[name]), size


def pool_offset(inputs):
    return inputs["attention"].get("pool_offset", inputs["options"].get("compressed_pool_offset", 2 * 1024 * MIB))


def check_pool(worker, inputs):
    """An already accepted L2 pool must survive every rejected replacement."""
    window = worker.device_memory(worker_id=0).get_base_addr(memory="global")
    offset = pool_offset(inputs)
    nbytes = np.asarray(inputs["attention"]["pool"]).nbytes
    if type(offset) is not int or offset < 0 or offset + nbytes > window.nbytes:
        raise ValueError("invalid C2 main pool interval")
    fixed_global_regions.preflight(worker, [fixed_global_regions.region("L2 pool", window + offset, nbytes)])


def reserve_sources(binding, inputs, memories):
    """Exclude the real fixed cache ranges before the first dynamic allocation."""
    devices = binding.device_ids
    main = [
        fixed_global_regions.global_region(
            "L2 pool", memories, devices, pool_offset(inputs), np.asarray(inputs["attention"]["pool"]).nbytes
        )
    ]
    index = []
    for core in range(8):
        window = memories[0].get_base_addr(coreid=core)
        for name, offset, size in cache_frames(binding, inputs, 0, core):
            if not 0 < size <= window.nbytes - offset:
                raise ValueError(f"invalid C2 cache extent for {name}")
            target = main if name == "main_pages" else index
            target.append(fixed_global_regions.region(name, window + offset, size))
    fixed_global_regions.preflight(binding.worker, (*main, *index), replacing=True, disjoint=True)
    return Sources(binding, main, index, inputs.get("incoming", {}).get("provenance", ()))


@dataclass(frozen=True)
class ScanLayout:
    start: int
    slots: tuple
    sites: tuple
    rows: tuple
    merges: tuple
    cache_sites: frozenset
    receivers: tuple
    fixed_receivers: bool
    q_placement: tuple | None
    remapped: bool


def plan_layout(options, placements):
    """Separate logical root order from the actual scoring and merging sites."""
    start = options["index_start"]
    if options["index_ratio"] != 2 or type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("L2 cache production requires a legal C2 batch")
    for name in ("q", "scan", "attention"):
        if name in placements and placements[name] is None:
            raise ValueError(f"{name} requires explicit placement rows")
    q = core_lists(placements["q"], 30) if "q" in placements else None
    scan = core_lists(placements["scan"], 30) if "scan" in placements else None
    receivers = attention.placement_rows(placement=placements.get("attention"))
    fixed = "attention" in placements
    cache = frozenset((0, i) for i in range(8))
    slots, sites, rows, merges = [], [], [], []
    for t, owners in enumerate(LI_GROUPS):
        child, token = divmod(t, 2)
        row = tuple(q[child][r % 30] if q else r % 30 for r in owners)
        if scan is not None:
            pinned = scan[child][15 * token : 15 * (token + 1)]
            if q is not None and pinned != row:
                raise ValueError("explicit Scan placement differs from the actual Q and W owners")
            row = pinned
        original = tuple((child, c) for c in row)
        fragments = layout.partition((start + t + 1) // 2)
        positions, merge = layout.choose_sites(
            original,
            fragments,
            cache,
            pinned=q is not None or scan is not None,
            receivers=tuple((child, c) for c in receivers[child][10 * token : 10 * (token + 1)]),
            fixed_receivers=fixed,
        )
        slots.append(original)
        sites.append(positions)
        rows.append(tuple(f.rows for f in fragments))
        merges.append(merge)
    return ScanLayout(
        start, tuple(slots), tuple(sites), tuple(rows), tuple(merges), cache, receivers, fixed, q, bool(placements)
    )


def _target(ep):
    return ep.child, ep.core, ep.device_id, tensor_identity(ep.tensor())


def _check_key(binding, start, mode):
    key = binding.stages["key"]
    if key.rows != 4 or key.quant_mode != mode or tuple(key.device_ids) != binding.device_ids:
        raise ValueError("Scan requires the four-row K producer from this layer")
    targets = index_target_spans(binding.worker, binding.stages["index_cache"], start // 2, 4)
    if (
        len(key.targets) != 4
        or any(len(row) != 32 for row in key.targets)
        or any(
            _target(actual) != _target(expected)
            for lhs, rhs in zip(key.targets, targets, strict=True)
            for actual, expected in zip(lhs, rhs, strict=True)
        )
    ):
        raise ValueError("K writeback does not cover the exact split and combined replicas")


@dataclass
class Producer:
    """Current in-graph producers and the exact content revisions of the last successful Run."""

    binding: object
    ownership: Sources
    cache: object
    index: object
    layout: ScanLayout
    basis: str
    mode: int
    last_run: object = None
    versions: tuple = ()
    images: tuple = ()

    def __post_init__(self):
        stages = self.binding.stages
        self.sources = tuple(stages.items())
        self.window = stages["front"]["cache"]["outputs"]["window"]["image"]
        self.delivery = front_identity(stages["front"])
        self.ownership.published = self

    def published(self, run=None):
        """Capture identities once after initialization. Advance only from an actual wait."""
        if run is None:
            if self.images:
                raise ValueError("cache initialization was already published")
            index, main = self.cache.index_cache, self.cache.main_cache
            self.images = tuple(
                (obj, name, obj[name]["image"], words)
                for obj, name, words in (
                    (index, "split_k", None),
                    (index, "split_s", None),
                    (index, "combined_k", None),
                    (index, "split_pages", "split_table"),
                    (index, "combined_pages", "combined_table"),
                    (main, "pages", "table"),
                )
            )
            self.versions = tuple(
                (holder, generation, 0)
                for holder, generation in (
                    (self.ownership.main, main["pool"]["generation"]),
                    (self.ownership.index, index["split_k"]["image"].generation),
                )
            )
        else:
            if (
                run is self.last_run
                or self.binding.calls.completed[-1] is not run
                or self.ownership.edge.submitted is not run
            ):
                raise ValueError("cache publication requires this invocation's real completion")
            self.versions = tuple((holder, image, rev + 1) for holder, image, rev in self.versions)
            self.last_run = run
        self.require_live()

    def require_live(self):
        worker = self.binding.worker
        if (
            not self.images
            or self.ownership.published is not self
            or tuple(self.binding.runs) != self.binding.calls.completed
            or any(self.binding.stages.get(name) is not obj for name, obj in self.sources)
            or self.binding.layer_contract["index_cache_basis"] != self.basis
            or self.last_run is not None
            and self.binding.completion is not self.last_run
        ):
            raise ValueError("Scan input generation is no longer live")
        for holder, generation, revision in self.versions:
            holder.require_live(worker)
            if holder.writing is not None or holder.remaining != int(self.last_run is None):
                raise ValueError("unexpected outstanding cache publication")
            generation.require(worker, revision)
        for obj, name, image, table in self.images:
            if obj[name]["image"] is not image:
                raise ValueError("cache image changed since the producer completed")
            image.verify(worker, self.binding.device_ids, obj[name], words=None if table is None else obj[table])
        self.cache.validate()
        self.index.validate(frame_owner=self.ownership.frame_owner)
        _check_key(self.binding, self.layout.start, self.mode)
        front = self.binding.stages["front"]
        if front_identity(front) != self.delivery:
            raise ValueError("bound Query or Window allocation changed")
        if front["outputs"]["window"]["image"] != self.window or tuple(map(len, self.window)) != (256 * 544, 32):
            raise ValueError("Window initial records or ordered writes changed")
        query = front["outputs"]["query"]
        targets, tables = front["delivery"]["query"]
        if not (len(targets) == len(tables) == len(front["cache"]["slots"]) == len(front["cache"]["tables"]) == 80):
            raise ValueError("incomplete Query or Window delivery")
        for rank, target in enumerate(targets):
            child = rank % 4
            core = query["cores"][child][rank // 4]
            if target != query["windows"][child][core]:
                raise ValueError("Query changed its head delivery")


@dataclass
class PreparedLayer:
    batch: object
    producer: Producer
    scan: object
    attention: object
    tasks: tuple
    held: object
    remapped: bool
    submitted: object = None
    completed: tuple = ()
    terminals: Terminals | None = None
    receipt: object = None
    exported: object = None
    handle: object = None
    signature: tuple = field(init=False, repr=False)

    def __post_init__(self):
        self.signature = tuple(fixed_global_regions.arguments(args) for args in self.tasks)
        self.producer.ownership.edge = self

    def finish(self, binding):
        """Mark only a completely successful layer replaceable."""
        self.producer.require_live()
        self.held.require_live(binding.worker)
        self.terminals = Terminals.completed(binding, self)
        self.producer.ownership.terminals = self.terminals
        self.completed = self.terminals.stages
        for owner in (*self.producer.ownership.retained, self.held.roots, self.held.scan, self.held.attention):
            owner.replaceable = True

    def require_live(self, worker, handle):
        if (
            worker is not self.batch.worker
            or self.producer.ownership.edge is not self
            or self.producer.binding.stages.get("scan_attention") is not self
            or self.producer.binding.batch is not self.batch
            or handle is not self.handle
            or self.completed
            or self.submitted is not self.producer.last_run
            or self.signature != tuple(fixed_global_regions.arguments(args) for args in self.tasks)
        ):
            raise ValueError("L2 requires its original Worker, handle and live operand generation")
        self.producer.binding.calls.require_registration(handle)
        self.producer.require_live()
        self.held.require_live(worker)
        self.scan.validate()
        self.producer.binding.bindings.require_live(self.batch, self.tasks)


def _fixed_operands(cache):
    for name in ("split_k", "split_s", "combined_k", "split_pages", "combined_pages"):
        yield from cache.index_cache[name]["pending"].values()
    yield from cache.main_cache["pages"]["pending"].values()


def prepare_attention(binding, inputs, cache, index, placement):
    batch, abi = binding.batch, binding.bindings
    abi.bind_home(batch, cache.main_cache["pool"]["home_tensors"], writer_children=(0,))
    abi.bind_operands(batch, _fixed_operands(cache))
    for stage in (cache, index):
        for name, args in stage.arguments.items():
            abi.add(name, args)
    plan = retrieval.plan_scan(
        binding.worker,
        dict(
            index.scan_inputs,
            main_cache=cache.main_cache,
            index_cache=cache.index_cache,
            ratio=2,
            start=placement.start,
            publish_pages=True,
            history=inputs["index"]["history"],
        ),
        mode=retrieval.RetrievalMode.C2,
        device_ids=binding.device_ids,
        projection=retrieval.Projection(batch, placement, index.scan_operands),
    )
    scan = retrieval.prepare(batch, plan, global_offset=binding.next_global_offset)
    attended = attention.prepare(
        batch,
        dict(
            inputs["attention"],
            front=binding.stages["front"],
            scan=scan,
            main_cache=cache.main_cache,
            fixed_receivers=placement.fixed_receivers,
        ),
        device_ids=binding.device_ids,
        group_id=2,
        placement=placement.receivers,
    )
    abi.add("scan", scan.task_args)
    abi.add("attention", attended.task_args_by_device)
    binding.stages.update(retrieval=scan, attention=attended)
    binding.next_global_offset = scan.next_global_offset
    return scan, attended


def seal(binding, sources, cache, index, placement, options):
    tasks = binding.bindings.seal(binding.batch, dependencies=binding.stages["front"]["dependencies"])
    producer = Producer(
        binding,
        sources,
        cache,
        index,
        placement,
        binding.layer_contract["index_cache_basis"],
        indexer_qw.index_quant_mode(options),
    )
    scan, attended = binding.stages["retrieval"], binding.stages["attention"]
    held = hold_frames(sources, scan, attended, (*binding.bindings.allocation_tensors, *index.allocations))
    layer = PreparedLayer(binding.batch, producer, scan, attended, tasks, held, placement.remapped)
    binding.stages["scan_attention"] = layer
    binding.scan_producer = producer
    return layer
