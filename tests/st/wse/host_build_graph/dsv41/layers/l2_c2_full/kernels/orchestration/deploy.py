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
from simpler.task_interface import TaskArgs, TensorArgType

from .....common import fixed_global_regions, indexer_qw
from .....common.deployment import FA_GROUPS, LI_GROUPS
from .....common.index_cache_binding import index_target_spans
from .....common.topology import physical_core_id, placement_override
from .....operators.retrieval.kernels.orchestration import deploy as retrieval
from .....operators.retrieval.kernels.orchestration import layout
from .....operators.sparse_attn.kernels.orchestration import deploy as attention
from .publication import Sources, Terminals, front_identity, hold_frames, tensor_identity

MIB = 1024 * 1024


def pool_offset(inputs):
    return inputs["attention"].get("pool_offset", inputs["options"].get("compressed_pool_offset", 2 * 1024 * MIB))


def check_pool(worker, inputs):
    """An already accepted L2 pool must survive every rejected replacement."""
    window = worker.device_memory().get_base_addr(memory="global")
    offset = pool_offset(inputs)
    nbytes = np.asarray(inputs["attention"]["pool"]).nbytes
    if type(offset) is not int or offset < 0 or offset + nbytes > window.nbytes:
        raise ValueError("invalid C2 main pool interval")
    fixed_global_regions.preflight(worker, [fixed_global_regions.region("L2 pool", window + offset, nbytes)])


def pool_region(binding, inputs, memories):
    return fixed_global_regions.global_region(
        "L2 pool", memories, binding.device_ids, pool_offset(inputs), np.asarray(inputs["attention"]["pool"]).nbytes
    )


def reserve_sources(binding, inputs, memories):
    """Allocate cache replicas before planning the rest of the layer."""
    main = [pool_region(binding, inputs, memories)]
    return Sources(binding, inputs, memories[0], main, inputs.get("incoming", {}).get("provenance", ()))


@dataclass(frozen=True)
class ScanLayout:
    start: int
    slots: tuple
    sites: tuple
    rows: tuple
    merges: tuple
    cache_sites: frozenset
    receivers: tuple
    q_placement: tuple | None
    remapped: bool
    receiver_core_ids: tuple | None = None


def plan_layout(options, placements):
    """Separate logical root order from the actual scoring and merging sites."""
    start = options["index_start"]
    if options["index_ratio"] != 2 or type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("L2 cache production requires a legal C2 batch")
    for name in ("q", "scan", "attention"):
        if name in placements and placements[name] is None:
            raise ValueError(f"{name} requires explicit placement rows")
    q = placement_override(placements.get("q"))
    scan = placement_override(placements.get("scan"))
    if q is not None and scan is not None and q != scan:
        raise ValueError("explicit Scan placement differs from the actual Q and W owners")
    q = q if q is not None else scan
    receiver_core_ids = placement_override(placements.get("attention"))
    receivers = tuple(
        tuple(physical_core_id(o, receiver_core_ids) for group in FA_GROUPS[i : i + 4] for o in group)
        for i in range(0, 16, 4)
    )
    cache = frozenset((0, i) for i in range(8))
    slots, sites, rows, merges = [], [], [], []
    for t, owners in enumerate(LI_GROUPS):
        panel, token = divmod(t, 2)
        original = tuple((0, physical_core_id(r, q)) for r in owners)
        fragments = layout.partition((start + t + 1) // 2)
        positions, merge = layout.choose_sites(
            original,
            fragments,
            cache,
            pinned=q is not None or scan is not None,
        )
        slots.append(original)
        sites.append(positions)
        rows.append(tuple(f.rows for f in fragments))
        merges.append(merge)
    retrieval.check_scan_groups(sites, layer_barrier=True)
    return ScanLayout(
        start,
        tuple(slots),
        tuple(sites),
        tuple(rows),
        tuple(merges),
        cache,
        receivers,
        q,
        bool(placements),
        receiver_core_ids,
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
        targets, sources = front["delivery"]["query"]
        cache = front["cache"]
        receivers = {core for row in cache["outputs"]["window"]["operands"] for core in row}
        expected = 0 if "ranks" in query else 80
        if not (
            len(sources) == 64
            and len(targets) == expected
            and len(cache["slots"]) == len(receivers) == 80
            and len(cache["workspace"]) == 120
        ):
            raise ValueError("incomplete Query or Window delivery")
        if not receivers.issubset(cache["workspace"]):
            raise ValueError("missing Window receiver workspace")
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
    receiver_core_ids: tuple | None = None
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
        self.producer.binding.bindings.require_callable(handle)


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
    home = TaskArgs()
    home.add_tensor(cache.main_cache["pool"]["home_tensors"][0], TensorArgType.INOUT)
    abi.add("main_pool", (home,))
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
            core_ids=(placement.q_placement),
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
        ),
        device_ids=binding.device_ids,
        group_id=2,
        placement=(placement.receiver_core_ids),
        publish=True,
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
    # A graph-owned exchange buffer is not a published C2 result. Its batch
    # holds the allocation across all layers; Combine still preflights every write.
    tensors = binding.bindings.allocation_tensors
    combine = binding.stages.get("combine")
    if combine is not None and combine.graph_workspace_ids:
        tensors = tuple(t for t in tensors if t.buffer.identity not in combine.graph_workspace_ids)
    held = hold_frames(sources, scan, attended, (*tensors, *index.allocations))
    layer = PreparedLayer(binding.batch, producer, scan, attended, tasks, held, placement.remapped)
    binding.stages["scan_attention"] = layer
    binding.scan_producer = producer
    return layer
