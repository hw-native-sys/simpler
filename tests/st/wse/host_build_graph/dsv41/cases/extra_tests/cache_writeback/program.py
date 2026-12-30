# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One native root for the paired cache writers, immediate observers and optional Scan."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, TaskArgs, TensorArgType
from simpler.worker import RunReclamationUnconfirmed
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ....common.communication.tensor_transfer import Endpoint
from ....operators.c1_compressor import program as c1
from ....operators.c2_compressor import program as c2
from ....operators.hc_qa.program import allocate_frames, device_id, physical_core_id, physical_core_words
from ....operators.indexer_qw import program as indexer_qw
from ....operators.k import program as key
from ....operators.retrieval import program as retrieval
from ...common.test_support.inputs import CORES, LI_GROUPS

# ── Program Build ─────────────────────
HERE = Path(__file__).parent / "kernels"


@dataclass(frozen=True)
class Build:
    platform: str
    directory: Path
    pin: object
    post: str


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    return Build(platform, Path(build_dir), pto_isa_root, k_postprocess)


def _children(built, plan):
    compiler = KernelCompiler(built.platform)
    root = built.directory
    probe = root / "probe"
    probe.mkdir(parents=True, exist_ok=True)
    exchange = CoreCallable.build(
        signature=[D.INOUT] + [D.SCALAR] * 8,
        binary=compiler.compile_incore(
            str(HERE / "incore/t62_cache_probe.cpp"),
            core_type="",
            build_dir=probe,
            pto_isa_root=built.pin,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    options = dict(platform=built.platform, pto_isa_root=built.pin)
    fused = plan.keys[0].rows == 4
    children = [
        (62, exchange),
        *key.children(build_dir=root / "key", k_postprocess=built.post, fused_k=fused, **options),
    ]
    if plan.compressor is not None:
        module = c1 if plan.keys[0].rows == 8 else c2
        children.extend(module.children(build_dir=root / "compressor", **options))
    if plan.projection is not None:
        children.extend(indexer_qw.index_children(build_dir=root / "projection", fused_q=True))
        children.extend(retrieval.children(built.platform, build_dir=root / "scan", pto_isa_root=built.pin))
    return children


# ── Resource Planning ─────────────────
INDEX_FIELDS = (*key.INDEX_LAYOUTS, "split_pages", "combined_pages")
OFFSETS = dict(
    split_k=0xC00000,
    split_s=0xC10000,
    combined_k=0xC20000,
    split_pages=0xC30000,
    combined_pages=0xC30100,
)


class Cache:
    """Hold both page layouts, main home aliases and exact ordered writer positions."""

    def __init__(self, batch, inputs, devices, main_sites, replica_sites, *, main_writer, pool_offset):
        worker = batch.worker
        self.batch = batch
        self.devices = devices
        self.main_plan = key.plan_main_cache(
            worker,
            inputs["pool"],
            inputs["main"],
            owners=tuple(main_sites),
            owner_placement=main_sites,
            offset=pool_offset,
            page_offset=0xC30200,
            batch=batch,
            device_ids=devices,
        )
        self.index_plan = key.plan_index_cache(
            worker,
            inputs["split"],
            inputs["combined"],
            owners=tuple(replica_sites),
            owner_placement=replica_sites,
            offsets=OFFSETS,
            history=(inputs["keys"], inputs["scales"]),
            batch=batch,
            device_ids=devices,
        )
        self.main = self.main_plan.result
        self.index = self.index_plan.result
        self.pool = self.main_plan.pool[1], np.ascontiguousarray(inputs["pool"]).tobytes()
        self.phase = "planning"
        self.run = None
        self.revisions = (0, 0)
        key.claim_cache(batch, self.main, self.index)
        self.images = (self.main["pool"]["generation"], self.index["split_k"]["image"].generation)
        self.images[0].regions = (self.main_plan.pool[0], *self.images[0].regions)
        key.require_disjoint((*self.images[0].regions, *self.images[1].regions))
        batch.callback(self.close)

    @property
    def worker(self):
        return self.batch.worker

    def close(self):
        if self.phase not in ("updating", "submitted", "quarantined"):
            self.phase = "closed"
            for image in self.images:
                image.close()

    def declare(self, compressor, probes):
        if self.phase != "planning":
            raise ValueError("cache is no longer in its planning batch")
        self.pool_updates = () if compressor is None else compressor.pool_updates
        self.probes = tuple(probes)
        rows = tuple(row for probe in probes for row in probe.targets)
        self.targets = tuple(key.region("K row", e.address, e.nbytes) for row in rows for e in row)
        main = tuple(key.initial_segments(self.main_plan))
        index = tuple(key.initial_segments(self.index_plan, rows))
        # Initialize only the bytes outside this graph's publication intervals.
        for addr, data, view in (*main, *index):
            endpoint = Endpoint(addr, len(data), view.child, view.core, view.device)
            self.batch.input(_view(self.batch, endpoint), data=data)
        for row in rows:
            for e in row:
                self.batch.output(self.batch.view(e.tensor(), child=e.child, core=e.core, address=e.address))
        self.original = self._signature()
        self.validate()

    def _signature(self):
        return (
            self.batch,
            self.devices,
            self.images,
            self.pool_updates,
            self.targets,
            tuple((p.start, p.rows, p.targets) for p in self.probes),
            tuple(self.main["pool"]["home_tensors"]),
            tuple(
                (name, tuple(cache[name]["pending"].items()))
                for cache, fields in ((self.main, ("pages",)), (self.index, INDEX_FIELDS))
                for name in fields
            ),
        )

    def validate(self):
        if self.phase not in ("planning", "ready", "completed") or self._signature() != self.original:
            raise ValueError("stale or substituted cache arguments")
        worker = self.worker
        current = key.index_generation(worker, self.index, batch=self.batch)
        pages = self.main["pages"]
        pages["image"].verify(worker, self.devices, pages, words=self.main["table"], batch=self.batch)
        home = self.main["pool"]["generation"]
        if pages["image"].generation is not home or self.images and self.images != (home, current):
            raise ValueError("cache lost its current pool or index generation")
        if self.images:
            for image, revision in zip(self.images, self.revisions, strict=True):
                image.require(worker, revision)
        for probe in self.probes:
            if probe.targets != key.index_target_spans(worker, self.index, probe.start, probe.rows):
                raise ValueError("cache target positions or replica order changed")

    def publish_static(self):
        self.validate()
        if self.phase != "planning":
            raise ValueError("cache already published")
        key.upload(self.worker, *self.pool)
        self.main_plan = self.index_plan = self.pool = None
        self.phase = "ready"

    def begin(self):
        self.validate()
        if self.phase not in ("ready", "completed"):
            raise ValueError("unavailable cache writer")
        self.active = [(self.images[1], self.targets)]
        if self.pool_updates:
            self.active.insert(0, (self.images[0], self.pool_updates))
        for image, writes in self.active:
            image.check(self.worker, image.revision, writes)
        self.phase = "updating"
        for image, writes in self.active:
            image.begin(self.worker, image.revision, writes)

    def submitted(self, run):
        if self.phase != "updating" or run is self.run:
            raise ValueError("unexpected cache Run")
        self.run = run
        self.phase = "submitted"

    def abort(self, error):
        if isinstance(error, RunReclamationUnconfirmed):
            self.phase = "quarantined"
            return
        self.phase = "aborted"
        for image, _ in self.active:
            if image.pending:
                image.complete(self.worker, revision=image.revision, error=error)

    def finish(self, run):
        if self.phase != "submitted" or self.run is not run or not run.finalized:
            raise ValueError("unconfirmed cache update")
        for image, _ in self.active:
            image.complete(self.worker, revision=image.revision)
        self.revisions = tuple(image.revision for image in self.images)
        self.phase = "completed"


# ── Request Preparation ───────────────


def prepare(worker, inputs, built, *, device_ids, rows, scope, replicas, probe, k_members, k_owner):
    key.require_available(worker)
    device_ids = (device_id(worker, device_ids),)
    pool_offset = 0x100000 if rows == 8 else 0
    home = worker.device_memory().get_base_addr(memory="global")
    key.check_retained_write(worker, home.base + pool_offset, inputs["pool"].nbytes)
    with SramBinding(worker) as batch:
        plan = _prepare(
            batch,
            inputs,
            pool_offset=pool_offset,
            device_ids=device_ids,
            rows=rows,
            scope=scope,
            replicas=replicas,
            probe=probe,
            k_members=k_members,
            k_owner=k_owner,
        )
        source = HERE / "orchestration/orchestration.cpp"
        args = plan.tasks[0]
        directions = {TensorArgType.INPUT: D.IN, TensorArgType.INOUT: D.INOUT, TensorArgType.OUTPUT_EXISTING: D.OUT}
        signature = [directions[args.tag(i)] for i in range(args.tensor_count())] + [D.SCALAR] * args.scalar_count()
        children = _children(built, plan)
        binary = KernelCompiler(built.platform).compile_orchestration(
            "host_build_graph", str(source), build_dir=str(built.directory)
        )
        chip = ChipCallable.build(
            platform=built.platform,
            signature=signature,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=binary,
            children=children,
        )
        plan.handle = plan.registration = worker.register(chip)
        batch.callback(key.retire_registration, worker, plan.handle)
        plan.validate()
    try:
        plan.cache.publish_static()
        plan.validate()
    except BaseException as error:
        key.record_failure(batch, error)
        try:
            batch.close()
        except BaseException as cleanup_error:
            key.record_failure(batch, cleanup_error)
        raise
    return plan


# ── Execution ─────────────────────────


def launch(plan, *, config=None):
    """A replay starts only after the previous writer and all eight owners have retired."""
    key.require_available(plan.batch.worker)
    plan.validate()
    cache = plan.cache
    config = config or CallConfig()

    cache.begin()
    try:
        for image in plan.images:
            image.retain(plan.batch.worker, plan.readers)
            image.require(plan.batch.worker, 0)
        run = plan.batch.launch(plan.handle, plan.tasks[0], config)
        cache.submitted(run)
        try:
            plan.batch.wait(run, timeout=600)
        except TimeoutError:
            plan.batch.wait(run)
        cache.finish(run)
        plan.readers.close()
    except BaseException as error:
        key.record_failure(plan.batch, error)
        try:
            plan.batch.close()
        except BaseException as cause:
            cache.abort(RunReclamationUnconfirmed(cause))
        else:
            cache.abort(error)
        raise
    plan.completion = run
    return run


# ── Private Implementation ────────────
@dataclass(frozen=True)
class Probe:
    start: int
    rows: int
    targets: tuple
    writers: dict
    result: Endpoint
    arguments: tuple


def _address(batch, memories, devices, site, size):
    child, core = site
    if child != 0 or len(memories) != 1 or len(devices) != 1:
        raise ValueError("single-device writeback address requires the selected Device")
    allocations, _ = allocate_frames(batch, (core,), size)
    return Endpoint(allocations[0], size, 0, core, devices[0])


def _view(batch, endpoint):
    return batch.view(endpoint.tensor(), child=endpoint.child, core=endpoint.core, address=endpoint.address)


def _pages(table, start, rows):
    return int(table[start // 128]) | int(table[(start + rows - 1) // 128]) << 32


def _probe(batch, memories, cache, producer, start, site):
    index, devices = cache.index, cache.devices
    rows = producer.rows
    spans = key.index_target_spans(batch.worker, index, start, rows)
    if len(spans) != rows or any(len(part) != 32 for part in spans):
        raise ValueError("one cache probe must read the eight full split and combined replicas")
    if producer.targets and producer.targets != spans:
        raise ValueError("K and the cache reader disagree on the physical slots")
    records = producer.outputs["records"]
    result = _address(batch, memories, devices, site, 16 * 68)
    batch.output(_view(batch, result))
    by_site = {x: owner for owner, x in index["split_k"]["owner_placement"].items()}
    if len(by_site) != 8:
        raise ValueError("K records require eight distinct cache owners")
    writers = {}

    task = TaskArgs()
    entries = []
    if not producer.targets:
        # The observer consumes its fields after all writers.
        for here in sorted(by_site, key=lambda candidate: (candidate == site, candidate)):
            local = here == (records.child, records.core)
            writers[here] = records

            entries.append(here[1] | (int(local) << 8))

    task.add_tensor(result.tensor(), TensorArgType.INOUT)
    cores = tuple(physical_core_id(i) for i in range(CORES))
    frames, _ = allocate_frames(batch, cores, 5120)
    for core, addr in zip(cores, frames, strict=True):
        ep = Endpoint(addr, 5120, 0, core, devices[0])
        batch.workspace(_view(batch, ep), data=0)
        task.add_tensor(ep.tensor(), TensorArgType.INOUT)
    for value in (
        0 if producer.targets else rows,
        start % 128,
        _pages(index["split_table"], start, rows),
        _pages(index["combined_table"], start, rows),
        site[1],
        records.core,
        *physical_core_words(tuple(ep.core for ep in spans[-1][::4])),
        *entries,
    ):
        task.add_scalar(value)
    return Probe(start, rows, spans, writers, result, (task,))


def _prepare_scan(batch, inputs, scope, cache):
    devices = cache.devices
    start = inputs["batches"][0]["start"]
    qw = indexer_qw.prepare_host(
        batch, inputs["query"], fused_q=True, device_ids=devices, scope_owners=scope, group_ids=(3, 4)
    )
    slots = tuple(tuple((0, physical_core_id(scope[owner])) for owner in group) for group in LI_GROUPS)
    receivers = tuple(
        tuple(core for token in range(2 * panel, 2 * panel + 2) for _, core in slots[token][:10]) for panel in range(4)
    )
    rows = tuple(tuple(f.rows for f in retrieval.partition((start + t + 1) // 2)) for t in range(8))
    layout = SimpleNamespace(
        start=start,
        slots=slots,
        sites=slots,
        rows=rows,
        merges=tuple(row[0] for row in slots),
        cache_sites=frozenset(cache.index["split_k"]["owner_placement"].values()),
        receivers=receivers,
    )

    def active(views):
        return {name: {k: v for k, v in views[name].items() if rows[k[0]][k[1]]} for name in ("scan_q", "scan_weights")}

    projection = retrieval.Projection(batch, layout, active(qw.scan_operands))
    parameters = dict(
        active(qw.scan_inputs),
        query_rows=1,
        ratio=2,
        start=start,
        core_ids=tuple(physical_core_id(owner) for owner in scope),
        main_cache=cache.main,
        index_cache=cache.index,
        history=(inputs["split"], inputs["combined"]),
        observe_scores=True,
    )
    return qw, retrieval.bind_direct(batch, parameters, mode=retrieval.RetrievalMode.C2, projection=projection)


def _keys(batch, inputs, cache, rows, members, owner, cores):
    stages = []
    # K132 writes all eight replicas in place or K62 publishes the complete set before probing.
    replicas = set(cache.index["split_k"]["owner_placement"].values())
    in_place = rows == 4 and replicas == {(0, core) for core in cores}
    for data in inputs["batches"]:
        if rows == 8:
            values = {name: value for name, value in inputs["k"].items() if name != "x"}
        else:
            values = key.index_key_arguments(
                (*inputs["key_parameters"], data["rotation"]), indexer_qw.index_transform_operand({}), rows=rows
            )
        if "latent" in inputs:
            values["x"] = indexer_qw.bf16(inputs["latent"])
        else:
            values["prefix_rows"] = rows
        if in_place:
            values["index_cache"] = cache.index
            values["publish_delay_iters"] = inputs.get("publish_delay_iters", 0)
        start = data["start"] // (8 // rows)
        values.update(start=start, kernel_id=132, group_id=0, k_members=members, k_owner=owner, observe_input=True)
        selected = (*cores, *(physical_core_id(i) for i in range(CORES) if physical_core_id(i) not in cores))
        stages.append(key.prepare_pipeline(batch, values, device_ids=cache.devices, placement=selected))
    return tuple(stages)


def _compress(batch, inputs, cache, rows, scope, keys):
    if "latent" in inputs:
        return None
    batches = inputs["batches"]
    rotation = np.concatenate([b["rotation"] for b in batches])
    targets = tuple(v for k in keys for v in k.prefix)
    values = dict(start=batches[0]["start"], main_cache=cache.main)
    if rows == 8:
        values.update(batches=tuple(b["x"] for b in batches), wk=inputs["wk"], gamma=inputs["gamma"], rotation=rotation)
        return c1.prepare_in_graph(batch, values, device_ids=cache.devices, targets=targets)
    values["x"] = batches[0]["x"]
    if len(batches) == 2:
        values["following"] = batches[1]["x"]
    slots = {owner: i for i, owner in enumerate(sorted(scope[:80]))}
    members = tuple(slots[owner] for owner in scope[:80])
    values.update(inputs["compressor"], main_rotation=rotation)
    return c2.prepare_in_graph(batch, values, device_ids=cache.devices, members=members, targets=targets)


def check_disjoint(memories, devices, normalized, destinations):
    """Packed K inputs and all K scratch are disjoint from the observable normalized rows."""
    c1._validate(
        memories,
        devices,
        live=[(f"normalized[{r}]", source) for r, source in enumerate(normalized)],
        writes=[(f"K[{i}]", target) for i, target in enumerate(destinations)],
    )


def _check_compression(compressor, keys, memories, devices):
    if compressor is None:
        if any(k.prefix for k in keys):
            raise ValueError("a direct K input must not claim a pending compression")
        return
    compressor.validate()
    for n, stage in enumerate(keys):
        prefix = f"k_prefix{n}" if stage.rows == 8 else ("latent", "following")[n]
        for r, target in enumerate(stage.prefix):
            src = compressor.fields[r, prefix]
            if (
                (src.child, src.core, src.device_id, src.nbytes)
                != (target.child, target.core, target.device, target.nbytes)
                or src.address.identity != target.address.identity
                or src.address.base != target.base
            ):
                raise ValueError("K must consume the ordered prefix of its actual compressor")
        if stage.rows == 8:
            normalized = tuple(compressor.fields[r, f"row{n}"] for r in range(8))
            check_disjoint(memories, devices, normalized, (*stage.frames, *stage.outputs["input_k64"]))


def _seal(batch, cache, compressor, keys, probes, qw, scan):
    root = TaskArgs()
    stages = [compressor.arguments] if compressor else []
    for stage, probe in zip(keys, probes, strict=True):
        stages.extend((stage.arguments, probe.arguments[0]))
    if scan is not None:
        stages.extend((qw.args, scan.task_args))
    # A single set of cache roots covers both batches, their probes and optional Scan.
    order = tuple(cache.index["split_k"]["owners"])
    if keys[0].targets:
        sites = cache.index["split_k"]["owner_placement"]
        order = tuple(sorted(order, key=lambda owner: keys[0].cores.index(sites[owner][1])))
    for owner in order:
        for name in key.INDEX_LAYOUTS:
            root.add_tensor(cache.index[name]["pending"][owner].tensor, TensorArgType.INOUT)
    for args in stages:
        count = 24 if any(args is stage.arguments for stage in keys) else args.tensor_count()
        for n in range(count):
            root.add_tensor(args.tensor(n), args.tag(n))
    layout = physical_core_words([cache.index["split_k"]["endpoints"][owner].core for owner in order])[0]
    for word in (keys[0].rows, len(keys), int(compressor is not None), int(scan is not None), layout):
        root.add_scalar(word)
    for args in stages:
        for n in range(args.scalar_count()):
            root.add_scalar(args.scalar(n))
    return key.argument_signature(root), (root,)


@dataclass
class Binding:
    batch: object
    cache: Cache
    compressor: object
    keys: tuple
    probes: tuple
    projection: object
    scan: object
    signature: tuple
    tasks: tuple
    handle: object = None
    registration: object = None
    completion: object = None
    images: tuple = field(init=False)
    readers: ExitStack = field(init=False, default_factory=ExitStack)

    def __post_init__(self):
        self.images = self._inputs()
        self.batch.callback(self.readers.close)

    def _inputs(self):
        return tuple(stage.image for stage in self.keys)

    def validate(self):
        if self.handle is not self.registration or self.completion is not self.cache.run:
            raise ValueError("cache registration or completion no longer belongs to this invocation")
        if self.images != self._inputs():
            raise ValueError("cache writeback inputs changed after preparation")
        devices = self.cache.devices
        if self.signature != key.argument_signature(self.tasks[0]):
            raise ValueError("changed cache arguments")
        self.cache.validate()
        _check_compression(self.compressor, self.keys, (self.batch.worker.device_memory(),), devices)
        for stage in self.keys:
            stage.validate()


def _prepare(batch, inputs, *, pool_offset, device_ids, rows, scope, replicas, probe, k_members, k_owner):
    devices = tuple(device_ids)
    memories = (batch.worker.device_memory(),)
    if (
        rows not in (4, 8)
        or len(scope) != 120
        or any(type(o) is not int for o in scope)
        or set(scope) != set(range(120))
    ):
        raise ValueError("cache writeback requires a permutation of the 120 physical owners")
    if len(inputs["batches"]) not in (1, 2) or len(k_members) != 8 or k_owner not in k_members:
        raise ValueError("cache writeback requires one or two batches and eight ordered K members")
    start = inputs["batches"][0]["start"]
    if any(batch_input["start"] != start + 8 * i for i, batch_input in enumerate(inputs["batches"])):
        raise ValueError("cache updates must describe successive token positions")
    sites = {block: (0, physical_core_id(scope[block])) for block in replicas}
    cores = list(range(8))
    if rows == 8:
        # A local replica can read the original K records on their own producer Core.
        owner = k_members.index(k_owner)
        local = next((core for child, core in sites.values() if not child and core < 20), None)
        if local is not None:
            if local in cores:
                cores[cores.index(local)] = cores[owner]
            cores[owner] = local
    main_sites = {r: (0, cores[r]) for r in range(rows)}
    cache = Cache(
        batch,
        inputs,
        devices,
        main_sites,
        sites,
        main_writer="latent" not in inputs,
        pool_offset=pool_offset,
    )
    keys = _keys(batch, inputs, cache, rows, k_members, k_owner, tuple(cores))
    compressor = _compress(batch, inputs, cache, rows, scope, keys)
    _check_compression(compressor, keys, memories, devices)
    probes = tuple(
        _probe(batch, memories, cache, stage, data["start"] // (8 // rows), (0, physical_core_id(scope[probe])))
        for stage, data in zip(keys, inputs["batches"], strict=True)
    )
    cache.declare(compressor, probes)
    projection, scan = _prepare_scan(batch, inputs, scope, cache) if "query" in inputs else (None, None)
    native, tasks = _seal(batch, cache, compressor, keys, probes, projection, scan)
    result = Binding(batch, cache, compressor, keys, probes, projection, scan, native, tasks)
    result.validate()
    return result
