# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the L2 C2 decode layer and submit it once on the executing Device."""

import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import combinations
from math import prod
from pathlib import Path
from types import MappingProxyType

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs, TensorArgType, get_element_size
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ...operators.c2_compressor import program as compressor
from ...operators.engram import program as engram
from ...operators.ffn import program as ffn
from ...operators.gate import program as gate
from ...operators.indexer_qw import program as index
from ...operators.mla_prolog import program as mla_program
from ...operators.retrieval import program as retrieval
from ...operators.sparse_attn import program as attention
from ..l0_swa.program import checked_children

SOURCE_REVISION = "1e53e700343148eaa3e2558e289881e531afcf97"
LI_GROUPS = retrieval.LI_GROUPS
FA_GROUPS = tuple(g[h : h + 5] for g in LI_GROUPS for h in (0, 5))
EXPERT_UP = ffn.EXPERT_UP
_CORES = tuple(36 * (o // 30) + o % 30 for o in range(120))
_DENSE = tuple(36 * (r % 4) + r // 4 for r in range(80))
_FA = tuple(_CORES[o] for group in FA_GROUPS for o in group)
_WINDOW = tuple(sorted(_FA))
_ROOTS = tuple(_CORES[group[0]] for group in LI_GROUPS)


# ── Program Build ─────────────────────


def build_full(*, build_dir, with_engram=False):
    """Build one Full entry with the shared WO through local expert kernels."""

    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    children = checked_children(
        [
            *mla_program.mla_children(build_dir=root / "front", c2_reuse=False),
            *compressor.c2_children(build_dir=root / "cache"),
            *index.index_children(build_dir=root / "index", fused_q=True),
            *retrieval.scan_children(build_dir=root / "scan"),
            *attention.fa_children(build_dir=root / "fa", c2_reuse=False),
            *ffn.local_tail_children(build_dir=root),
            *(engram.engram_children(build_dir=root / "engram") if with_engram else []),
        ]
    )
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration("host_build_graph", str(source), build_dir=str(root))
    return binary, children


# ── Resource Planning ─────────────────


@dataclass
class Binding:
    worker: object
    device_ids: tuple
    config: CallConfig
    built: tuple
    build_dir: Path
    next_global_offset: int
    stages: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
    layer_contract: dict = field(default_factory=dict)
    batch: object = None
    handle: object = None

    @property
    def completion(self):
        return self.runs[-1]

    def wait(self, run):
        try:
            self._wait(run)
        except BaseException:
            if not run.finalized:
                self.worker._dsv41_pending = (self, self.handle)
            raise

    def _wait(self, run):
        try:
            self.batch.wait(run, timeout=1200)
        except TimeoutError:
            if run.finalized:
                raise
            self.batch.wait(run, timeout=1200)
        self.runs.append(run)

    def abort(self):
        """Close a failed batch without masking the submission or fence error."""
        if self.batch is None or reclamation_pending(self.worker):
            return
        try:
            self.batch.close()
        except BaseException:
            self.worker._dsv41_pending = (self, self.handle)

    def retire(self, propagate=True):
        if self.handle is not None:
            handle, self.handle = self.handle, None
            try:
                self.worker.unregister(handle)
            except BaseException as error:
                lost = getattr(self.worker, "_dsv41_lost_registration", [])
                lost.append((handle, type(error).__name__, str(error)))
                self.worker._dsv41_lost_registration = lost
                # Batch callbacks run on failure too. Preserve the original execution error.
                if propagate:
                    raise


def reclamation_pending(worker):
    return getattr(worker, "_dsv41_pending", None) is not None


def quarantined(worker):
    return reclamation_pending(worker) or bool(getattr(worker, "_dsv41_lost_registration", ()))


def preflight(worker, regions):
    """Check the original device addresses, including aliases through the home window."""
    if reclamation_pending(worker):
        raise RuntimeError("unconfirmed C2 reclamation requires Worker teardown")
    if quarantined(worker):
        raise RuntimeError("unconfirmed C2 registration requires Worker teardown")
    held = getattr(worker, "_c2_resident", None)
    for address, size in regions:
        if size <= 0 or size > address.nbytes:
            raise ValueError("invalid C2 write span")
        start = address.base
        if held is not None and any(start < end and low < start + size for low, end in held.spans):
            raise ValueError("write overlaps retained C2 storage")


def check_pool(worker, inputs, *, replacing=False):
    offset = inputs["attention"].get("pool_offset", inputs["options"].get("compressed_pool_offset", 2 << 30))
    memory = worker.device_memory()
    window = memory.get_base_addr(memory="global")
    device = worker._config.get("device_id", 0)
    home = memory.get_base_addr(memory="global", deviceid=device)
    if (home.identity, home.base, home.nbytes) != (window.identity, window.base, window.nbytes):
        raise ValueError("C2 pool mapping differs from the executing Device")
    size = np.asarray(inputs["attention"]["pool"]).nbytes
    if type(offset) is not int or offset < 0 or offset + size > window.nbytes:
        raise ValueError("invalid C2 main pool interval")
    held = getattr(worker, "_c2_resident", None)
    if replacing and isinstance(held, FullProducer) and held.replaceable:
        # Entering the next batch retires this idle standalone generation before initialization.
        preflight(worker, ())
        return
    preflight(worker, ((window + offset, size),))


def upload(worker, address, payload):
    preflight(worker, ((address, len(payload)),))
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


def create_binding(worker, *, built, build_dir, device_ids=None, global_offset=160 << 20, config=None):
    preflight(worker, ())
    device = worker._config.get("device_id", 0)
    selected = (device_ids,) if isinstance(device_ids, int) else device_ids
    if worker.level != 2 or (selected is not None and tuple(selected) != (device,)):
        raise ValueError("C2 requires the executing L2 Worker's Device")
    call = CallConfig()
    if config is not None:
        for name in (
            "enable_dep_gen",
            "enable_chip_swimlane",
            "enable_core_swimlane",
            "enable_scope_stats",
            "enable_dump_args",
            "enable_pmu",
            "calendar_pgo_mode",
            "core_swimlane_ring_size_mib",
        ):
            setattr(call, name, getattr(config, name))
        if config.output_prefix:
            call.output_prefix = f"{config.output_prefix}-layer"
    return Binding(worker, (device,), call, built, Path(build_dir), global_offset)


def plan_layout(inputs, stage_placements=None):
    """Validate the historical index basis and resolve all Core roles before allocation."""
    options = inputs["options"]
    if len(inputs["index"]["history"][-2]):
        index.require_index_cache_basis(options.get("index_history_basis"), options)
    if stage_placements is not None and not isinstance(stage_placements, dict):
        raise ValueError("stage_placements must be a dictionary")
    placements = stage_placements or {}
    placement = _scan_layout(options, placements)
    stages = {k: v for k, v in placements.items() if k not in ("scan", "q", "attention")}
    return placement, stages, index.index_cache_basis(options)


def plan_fields(inputs, placement):
    query, kv = _projection(placement, inputs.get("pack_cores", ()) if inputs.get("graph_inputs") else ())
    pack = inputs["pack_cores"] if "pack_cores" in inputs else mla_program.mla_pack_cores(query)
    plans = dict(
        mla=mla_program.mla_plan(inputs, query, kv),
        cache=compressor.c2_plan(inputs),
        index=index.index_plan(inputs, placement, query),
        scan=retrieval.scan_plan(inputs, placement),
        fa=attention.fa_plan(inputs),
        **ffn.tail_plan(inputs, pack),
    )

    if inputs["options"]["layer"] == 14 and engram.active(inputs["engram"]):
        plans["engram"] = engram.engram_plan(inputs["engram"])
    return plans


def activate(binding, prepared, registration):
    """Register the sealed layer once and publish its cache image before launch."""
    preflight(binding.worker, ())
    prepared.producer.require_live()
    binary, children = binding.built
    directions = {TensorArgType.INPUT: D.IN, TensorArgType.INOUT: D.INOUT, TensorArgType.OUTPUT_EXISTING: D.OUT}
    binding.layer_program = ChipCallable.build(
        platform="wsesim",
        signature=[directions[tag] for tag, _, _ in prepared.producer.signature[0]],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )
    handle = binding.worker.register(binding.layer_program)

    binding.handle = handle
    registration.callback(binding.retire, False)
    home = binding.worker.device_memory().get_base_addr(memory="global")
    pool = prepared.main["pool"]
    preflight(binding.worker, ((home + pool.byte_offset, prod(pool.shapes)),))
    prepared.producer.retain()
    binding.stages["cache"]["publish"]()
    return FullSession(binding, prepared, handle)


# ── Request Preparation ───────────────


def graph_fields(inputs):
    """Plan graph-owned columns in the same stage order as the layer entry."""
    placement, _, _ = plan_layout(inputs)
    query, kv = _projection(placement, inputs["pack_cores"])
    inputs = dict(inputs, compensated_wq_b=True)
    fields = mla_program.graph_fields(inputs, query, kv)
    fields.update(compressor.graph_fields(inputs))
    fields.update(index.graph_fields(inputs, placement, query))
    fields.update(retrieval.graph_fields(inputs, placement))
    fields.update(attention.graph_fields(inputs, placement))
    fields.update(ffn.tail_graph_fields(inputs, inputs["pack_cores"]))
    if inputs["options"]["layer"] == 14 and engram.active(inputs["engram"]):
        fields.update(engram.graph_fields(inputs["engram"]))
    return fields, plan_fields(inputs, placement), query, kv


def plan(batch, binding, inputs, placement):
    """Prepare one generation. The caller owns the batch through any resident reader."""

    check_pool(binding.worker, inputs)
    if batch.worker is not binding.worker:
        raise ValueError("C2 binding requires the admitted Worker")
    if placement.start not in (1, 1023, 131064):
        raise ValueError("unverified C2 Full field placement")
    binding.placement = placement
    long_context = placement.start != 1
    if placement.remapped:
        remap = (143, *_CORES[1:])
        if long_context or inputs["stage_placements"] != dict(q=remap, attention=remap, gate=remap):
            raise ValueError("unsupported C2 placement")
    active = inputs["options"]["layer"] == 14 and engram.active(inputs["engram"])
    if active and (long_context or placement.remapped):
        raise ValueError("L14 Engram requires the short C2 signature")
    binding.batch = batch
    stages = binding.stages
    query, kv = _projection(placement)
    inputs = dict(inputs, compensated_wq_b=True, rotation_bytes=placement.remapped, compact_bytes=placement.remapped)
    # K138 writes the local selections for K134. The writable GM pool belongs to this generation.
    front = stages["mla"] = mla_program.bind_mla_fields(batch, inputs, query, kv)
    cache = stages["cache"] = compressor.bind_c2_fields(batch, inputs)
    idx = stages["index"] = index.bind_index_fields(batch, inputs, placement)
    scan = stages["scan"] = retrieval.bind_scan_fields(batch, inputs, placement)
    binding.headers = tuple(scan["headers"])
    binding.table = inputs["attention"]["table"]
    att = stages["fa"] = attention.bind_fa_fields(
        batch, inputs, scan=binding.headers, main=dict(table=binding.table, slots=len(inputs["attention"]["pool"]))
    )

    # MLA fixes the pack placement for both tail targets and per-Core storage.
    pack = front["pack_cores"]
    stages.update(ffn.prepare_tail(batch, inputs, pack))

    plans = plan_fields(dict(inputs, pack_cores=pack), placement)
    if active:
        stages["engram"] = engram.bind_engram_fields(batch, inputs["engram"])

    # Each batch loads read-only weights once and initializes writable scratch from stage data or zeros.
    weights, model_layout = _allocate_columns(batch, plans, stages, 0)
    workspace, ws_layout = _allocate_columns(batch, plans, stages, 1)
    binding.layout = dict(ModelWeights=model_layout, layer_workspace=ws_layout)

    # WO and expert roots occupy separate entry ranges. The graph connects FA, HC and Gate.
    mla = front["args"]
    if mla.tensor_count() != 936 or mla.scalar_count():
        raise ValueError("C2 MLA requires exactly 936 fields")
    parts = [
        _part(mla, 0, 80),
        _column(workspace[:120], TensorArgType.INOUT),
        _part(mla, 80, 240),
        _column((cache["pool"],), TensorArgType.INOUT),
        _part(mla, 240, 680),
        stages["wo"]["args"],
        _part(mla, 680),
        _column(weights[:120], TensorArgType.INPUT),
        stages["experts"]["args"],
        idx["args"],
        cache["args"],
        att["args"],
        scan["args"],
    ]
    if placement.remapped:
        parts.extend((_column(workspace[120:], TensorArgType.INOUT), _column(weights[120:], TensorArgType.INPUT)))
    if active:
        parts.append(stages["engram"]["args"])
    tasks = binding.tasks = _assemble(binding, parts, long_context, active, query, kv, scan["args"].tensor_count())

    # A paired L3 can bind these views now. Its owner must accept the completed L2 before L3 reads them.
    registration = ExitStack()
    batch.callback(registration.close)
    main = dict(pool=cache["pool"], table=binding.table, pages=binding.roots["Cache.main_pages"])
    producer = binding.scan_producer = FullProducer(binding, batch, tasks[0], binding.roots, binding.table.tobytes())
    batch.callback(producer.release)
    prepared = stages["scan_attention"] = FullPlan(
        producer,
        tasks,
        binding.headers,
        main,
        json.dumps(
            list(inputs.get("incoming", {}).get("provenance", ())), sort_keys=True, separators=(",", ":")
        ).encode(),
    )
    prepared.remapped = placement.remapped
    return prepared, registration


@dataclass
class FullProducer:
    binding: object
    batch: object
    args: object
    roots: object
    page_bytes: bytes
    signature: tuple = field(init=False)
    spans: tuple = field(default=(), init=False)

    def __post_init__(self):
        self.signature = arguments(self.args)

    @property
    def replaceable(self):
        plan = self.binding.stages["scan_attention"]
        return not plan.paired and plan.terminals is not None and plan.receipt is None and plan.exported is None

    def retain(self):
        worker = self.binding.worker
        if getattr(worker, "_c2_resident", None) is not None:
            raise ValueError("C2 generation is still retained")
        tensors = [
            t for name in ("L2.compressed_pool", "Cache.main_pages", "C2.root", "C2.fa") for t in self.roots[name]
        ]
        self.spans = tuple(_span(t) for t in tensors)
        worker._c2_resident = self

    def release(self):
        worker = self.binding.worker
        if getattr(worker, "_c2_resident", None) is self:
            worker._c2_resident = None

    def require_live(self):
        b = self.binding
        if (
            b.batch is not self.batch
            or b.worker is not self.batch.worker
            or b.scan_producer is not self
            or b.roots is not self.roots
            or b.tasks[0] is not self.args
            or arguments(self.args) != self.signature
        ):
            raise ValueError("C2 Full original roots are no longer live")
        if b.table.tobytes() != self.page_bytes:
            raise ValueError("cache page table differs")
        memory = b.worker.device_memory()
        for tensor in self.roots["C2.root"]:
            memory.bind_input(tensor, shape=tensor.shapes, dtype=DataType(tensor.dtype), strides=tensor.strides)


@dataclass
class FullPlan:
    producer: FullProducer
    tasks: tuple
    scan: tuple
    main: dict
    provenance: bytes
    paired: bool = False
    remapped: bool = False
    submitted: object = None
    terminals: object = None
    receipt: object = None
    exported: object = None


@contextmanager
def prepare(
    worker, inputs, *, built, build_dir, device_ids=None, global_offset=160 << 20, config=None, stage_placements=None
):
    """Retain one registration across replays of the same request."""
    inputs = inputs if isinstance(inputs, dict) else vars(inputs)
    placement, _, basis = plan_layout(inputs, stage_placements)
    values = dict(inputs, stage_placements=stage_placements or {})
    b = create_binding(
        worker, built=built, build_dir=build_dir, device_ids=device_ids, global_offset=global_offset, config=config
    )
    b.layer_contract = dict(index_cache_basis=basis, dsv41_layer=inputs["options"]["layer"])
    check_pool(worker, values, replacing=True)
    with SramBinding(worker) as batch:
        prepared, registration = plan(batch, b, values, placement)
    try:
        session = activate(b, prepared, registration)
        yield session
        session.close()
    except BaseException:
        b.abort()
        raise


# ── Execution ─────────────────────────


def deploy_full(worker, inputs, **options):
    with prepare(worker, inputs, **options) as session:
        session.launch()
        return session.binding


@dataclass
class FullSession:
    binding: object
    prepared: FullPlan
    handle: object

    def launch(self, *, config=None):
        b, p = self.binding, self.prepared
        preflight(b.worker, ())
        p.producer.require_live()
        if self.handle is not b.handle:
            raise ValueError("C2 registration retired")
        if p.terminals is not None or p.receipt is not None or p.exported is not None:
            raise ValueError("C2 generation already exported")

        # Cache updates span the single Run through local experts.
        cache = b.stages["cache"]
        cache["begin_updates"]()
        run = None
        try:
            run = b.batch.launch(self.handle, p.tasks[0], config or b.config)
            p.submitted = run
            cache["submitted"](run)
            b.wait(run)
        except BaseException as error:
            # An unconfirmed close keeps the Worker and its global regions quarantined.
            b.abort()
            cache["finish_updates"](run, error=error, confirmed=not reclamation_pending(b.worker))
            raise
        cache["finish_updates"](run)
        return run

    def close(self):
        """Retire the handle after the wait. Terminal views still borrow the live batch."""
        b, p = self.binding, self.prepared
        if p.terminals is not None:
            return
        if p.submitted is None or b.completion is not p.submitted:
            raise ValueError("C2 needs the actual successful tail wait")
        b.retire()
        p.producer.require_live()
        p.terminals = FullTerminals(
            _full_outputs(b), b.layer_contract["index_cache_basis"], b.device_ids, p.provenance, p.submitted
        )
        b.outputs.update({name: f.endpoints for name, f in p.terminals.fields.items()})


# ── Results ───────────────────────────


@dataclass(frozen=True)
class FullTerminals:
    fields: object
    basis: str
    devices: tuple
    provenance: bytes
    run: object

    def verify_all(self, binding, edge):
        edge.producer.require_live()
        if (
            binding.stages["scan_attention"] is not edge
            or edge.terminals is not self
            or self.run is not binding.completion
            or edge.submitted is not self.run
            or binding.device_ids != self.devices
            or binding.layer_contract["index_cache_basis"] != self.basis
        ):
            raise ValueError("invalid completed C2 generation")
        current = _full_outputs(binding)
        if current.keys() != self.fields.keys():
            raise ValueError("C2 terminal roster changed")
        for name, original in self.fields.items():
            other = current[name]
            original.verify(name, other.owners, other.endpoints, other.shape, other.dtype)


def _full_outputs(binding):
    stages = binding.stages
    cache = stages["cache"]
    produced = ffn.expert_outputs(stages["experts"])
    fields = {}

    def add(name, owners, shape, endpoints, dtype="|u1"):
        owners, endpoints = tuple(owners), tuple(endpoints)
        n = prod(shape) * {"|u1": 1, "<f4": 4, "bf16": 2}[dtype]
        if len(owners) != len(endpoints) or any(ep.nbytes != n for ep in endpoints):
            raise ValueError(f"{name}: C2 output size differs")
        fields[name] = Field(owners, shape, dtype, endpoints)

    def tail(name, owners, shape, dtype="|u1"):
        add(name, owners, shape, produced[name], dtype)

    windows = {ep.core: ep for ep in stages["mla"]["window"]}
    owners = tuple(sorted(o for group in FA_GROUPS for o in group))
    add("window", owners, (256, 544), (windows[_CORES[o]] for o in owners))
    cap = 16
    tail("selected", range(8), (1, 24))
    tail("weights", range(8), (1, 6), "<f4")
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        root = members[:1]
        tail(prefix + "count", members, (1, 8))
        tail(prefix + "result", root, (cap, 5120), "bf16")
        if slot < 3:
            tail(prefix + "map", root, (cap, 8))
            for row in range(cap):
                tail(prefix + f"index_{row}", root, (1, 4))
                tail(prefix + f"weight_{row}", root, (1, 1), "<f4")

    for name in ("split_k", "split_s", "combined_k"):
        add(name, range(8), tuple(binding.roots["Cache." + name][0].shapes), cache[name])
    for name, source in (("combined_pages", "combined_pages"), ("compressed_pages", "main_pages")):
        ep = cache[source][0]
        add(name, (0,), (1, ep.nbytes), (ep,))
    pool = cache["pool"]
    offset = pool.byte_offset
    address = binding.worker.device_memory().get_base_addr(memory="global") + offset
    add(
        "compressed_pool",
        (2**32 - 1,),
        tuple(pool.shapes),
        (Endpoint(address, prod(pool.shapes), 0, 0, binding.device_ids[0]),),
    )
    add("c2_state", range(8), (2, 64), cache["state"], "<f4")
    add("selected_positions", (g[0] for g in LI_GROUPS), (1, 2052), stages["scan"]["selected_positions"])
    if "engram" in stages:
        add(
            "engram_y",
            range(80),
            (8, 256),
            tuple(ep.slice(0, 4096) for ep in stages["mla"]["hc_work"]),
            "bf16",
        )
    return MappingProxyType(fields)


@dataclass(frozen=True)
class Field:
    owners: tuple
    shape: tuple
    dtype: str
    endpoints: tuple

    def verify(self, name, owners, endpoints, shape, dtype):
        if tuple(owners) != self.owners or tuple(shape) != self.shape or dtype != self.dtype:
            raise ValueError(f"{name}: terminal owner order, storage type or shape changed")
        if len(endpoints) != len(self.endpoints):
            raise ValueError(f"{name}: terminal owner count changed")
        for owner, ep, source in zip(self.owners, endpoints, self.endpoints, strict=True):
            if (
                not isinstance(ep, Endpoint)
                or (ep.child, ep.device_id, ep.core, ep.nbytes)
                != (source.child, source.device_id, source.core, source.nbytes)
                or ep.address.base != source.address.base
                or ep.address.identity != source.address.identity
            ):
                raise ValueError(f"{name}[{owner}]: terminal source address, backing or extent changed")


@dataclass(frozen=True)
class Acceptance:
    terminals: FullTerminals
    manifest: bytes
    run_id: str


def _check_entry(entry, source, owner):
    if (
        entry["owner"],
        entry["child"],
        entry["device_id"],
        entry["core"],
        entry["bytes"],
        entry["address"],
        entry["backing_identity"],
    ) != (
        owner,
        source.child,
        source.device_id,
        source.core,
        source.nbytes,
        source.address.base,
        repr(source.address.identity),
    ):
        raise ValueError("L2 acceptance has a different physical owner or backing")


def prepare_acceptance(binding, manifest):
    """Finish every fallible check while this archive is still private."""
    edge = binding.stages["scan_attention"]
    terms = edge.terminals
    if edge.receipt is not None or edge.remapped or terms is None or not terms.fields:
        raise ValueError("only the completed original L2 deployment can publish an acceptance")
    terms.verify_all(binding, edge)
    outputs = manifest["outputs"]
    if (
        manifest["status"] != "PASS"
        or manifest["backend"] != "simpler-native-wsesim-layer-v1"
        or manifest["layer"] != 2
        or manifest["case"] not in ("l2_c2_full", "l2_c2_full_128k")
        or not manifest["run_id"]
        or manifest["source_revision"] != SOURCE_REVISION
        or manifest["index_cache_basis"] != terms.basis
        or _serialized(manifest["provenance"]) != terms.provenance
        or tuple(row["device_id"] for row in manifest["topology"]) != terms.devices
        or outputs.keys() != manifest["comparisons"].keys()
        or outputs.keys() != terms.fields.keys()
        or not all(test["passed"] for test in manifest["comparisons"].values())
        or len(outputs) != 118
        or sum(len(record["owners"]) for record in outputs.values()) != 350
    ):
        raise ValueError("L2 handoff requires every original numerical comparison and owner")
    for name, terminal in terms.fields.items():
        for entry, ep, rank in zip(outputs[name]["owners"], terminal.endpoints, terminal.owners, strict=True):
            _check_entry(entry, ep, rank)
            if tuple(entry["shape"]) != terminal.shape or entry["storage_dtype"] != terminal.dtype:
                raise ValueError(f"{name}[{rank}]: L2 acceptance storage layout changed")
    return Acceptance(terms, _serialized(manifest), manifest["run_id"])


def require_acceptance(binding, acceptance):
    """Verify the completed generation before either type of L3 handoff."""
    edge = binding.stages["scan_attention"]
    accepted = edge.receipt
    if (
        accepted is None
        or accepted.terminals is not edge.terminals
        or _serialized(acceptance) != accepted.manifest
        or edge.exported is not None
    ):
        raise ValueError("L2 resident handoff requires this invocation's unused acceptance")
    edge.producer.require_live()
    terms = accepted.terminals
    terms.verify_all(binding, edge)
    return accepted


@dataclass
class SelectionLease:
    producer: FullProducer
    accepted: Acceptance
    cleanup: ExitStack
    roots: tuple
    pool: object
    spans: tuple
    state: str = "ready"

    def verify(self, worker, native):
        if (
            self.state != "ready"
            or getattr(worker, "_c2_resident", None) is not self
            or self.producer.binding is not native["storage"]
            or self.producer.binding.stages["scan_attention"].exported is not self
            or self.accepted.terminals.run is not native["completion"]
            or self.accepted.run_id != native["pool_run_id"]
            or self.roots is not native["selection_sources"]
            or self.pool is not native["pool"]
            or native["home_tensors"] != (self.pool,)
            or native["table"].tobytes() != self.producer.page_bytes
        ):
            raise ValueError("invalid or expired L2 selection lease")

    def release(self):
        if self.state == "reading":
            raise ValueError("C2 selection is busy")
        if self.state != "released":
            self.cleanup.close()
            self.state = "released"
            worker = self.producer.binding.worker
            if getattr(worker, "_c2_resident", None) is self:
                worker._c2_resident = None


def resident_outputs(binding, *, acceptance):
    """Move only K138 root allocations into the next batch. GM remains at the original home."""
    accepted = require_acceptance(binding, acceptance)
    edge = binding.stages["scan_attention"]
    if edge.paired or binding.placement.start != 1:
        raise ValueError("a cross-batch loan requires an independent short Full generation")
    scan = binding.stages["scan"]
    roots = tuple(scan["selected_positions"])
    pool = edge.main["pool"]
    spans = tuple(_span(t) for t in (pool, *binding.roots["C2.root"]))
    lease = SelectionLease(edge.producer, accepted, scan["root_cleanup"].pop_all(), roots, pool, spans)
    binding.worker._c2_resident = lease
    edge.exported = lease
    return dict(
        worker=binding.worker,
        layer=2,
        source_revision=SOURCE_REVISION,
        completion=binding.completion,
        device_ids=binding.device_ids,
        storage=binding,
        table=binding.table.copy(),
        selection_run_id=accepted.run_id,
        pool_run_id=accepted.run_id,
        lease=lease,
        selection_sources=roots,
        home_tensors=(pool,),
        pool=pool,
    )


# ── Private Implementation ────────────


def _span(tensor):
    start = int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset
    return start, start + prod(tensor.shapes) * get_element_size(DataType(tensor.dtype))


def _serialized(record):
    return json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def arguments(args):
    return (
        tuple((args.tag(i), args.transfer(i), args.tensor(i)) for i in range(args.tensor_count())),
        tuple(args.scalar(i) for i in range(args.scalar_count())),
    )


def _placement(core_ids):
    if core_ids is None:
        return None
    cores = tuple(core_ids)
    if len(cores) != 120 or len(set(cores)) != 120 or any(type(c) is not int or not 0 <= c < 144 for c in cores):
        raise ValueError("invalid C2 placement")
    return cores


def _projection_rows(active, heads):
    """Keep the 14 Query and six KV matches with the fixed FA receiver columns."""
    query_columns = (tuple(range(0, 20, 3)), tuple(range(1, 20, 3)))
    window_columns = tuple(core for core in range(20, 30) if core % 3 != 2)
    query_free, kv_free = range(2, 20, 3), range(20, 30, 3)

    def candidates():
        for a, b in combinations(query_free, 2):
            query = (*query_columns[0], a, *query_columns[1], b)
            missing = active.difference(query)
            for pair in combinations(kv_free, 2):
                cache = (*window_columns, *pair)
                copies = heads.difference(query, cache)
                # Each active Post reads a 128-byte slice of each local QB result.
                key = 128 * len(missing), 2048 * len(copies), len({8, 17, 26, 29}.difference(query, cache))
                yield key, query, (*cache, *(c for c in kv_free if c not in pair))

    _, query, kv = min(candidates())
    return query, kv


def _projection(placement, pack=()):
    active = {
        core
        for sites, rows in zip(placement.sites, placement.rows, strict=True)
        for (_, core), n in zip(sites, rows, strict=True)
        if n
    }
    return tuple(
        zip(
            *(
                _projection_rows(
                    {i for i in range(30) if 36 * region + i in active},
                    {core % 36 for core in pack if core // 36 == region},
                )
                for region in range(4)
            ),
            strict=True,
        )
    )


def _segments(plans, core, kind):
    offset = 0
    for name, plan in plans.items():
        value = plan[kind].get(core)
        if value is None:
            continue
        if kind == 0:
            if not isinstance(value, bytes):
                raise TypeError(f"{name}: expected encoded model bytes")
            size = len(value)
        else:
            size = value
        if type(size) is not int or size < 0:
            raise ValueError(f"{name}: invalid size on Core {core}")
        if size:
            offset = (offset + 127) & ~127
            yield name, offset, size
            offset += size


def _allocate_columns(batch, plans, stages, kind):
    """Reserve one continuous column per Core before registering any stage writes."""
    layout = {}
    cores = (*_CORES, 143) if any(143 in plan[kind] for plan in plans.values()) else _CORES
    for name, plan in plans.items():
        if set(plan[kind]).difference(cores):
            raise ValueError(f"{name}: unbound Core in C2 layout")
    for core in cores:
        segments = tuple(_segments(plans, core, kind))
        if not segments:
            raise ValueError(f"missing C2 storage on Core {core}")
        layout[core] = segments
    lengths = tuple(row[-1][1] + row[-1][2] for row in layout.values())
    memory = batch.worker.device_memory()
    by_core = {}
    for size in dict.fromkeys(lengths):
        owners = tuple(core for core, n in zip(layout, lengths, strict=True) if n == size)
        allocations = memory.alloc_local(owners, shape=(size,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, allocations)
        by_core.update(zip(owners, allocations, strict=True))
    addresses = tuple(by_core[c] for c in layout)
    tensors = []
    for core, address, size in zip(cores, addresses, lengths, strict=True):
        tensor = address.tensor((size,), DataType.UINT8)
        register = batch.input if kind == 0 else batch.workspace
        payload = bytearray(size)
        for name, offset, count in layout[core]:
            data = plans[name][0][core] if kind == 0 else stages[name].get("init", {}).get(core)
            if data is not None:
                if len(data) != count:
                    raise ValueError(f"{name}: initializer extent differs on Core {core}")
                payload[offset : offset + count] = data
        register(tensor, child=0, core=core, address=address, data=bytes(payload))
        tensors.append(tensor)
    return tuple(tensors), MappingProxyType(layout)


def _entry_columns(long_context, query, kv, *, cross=False, remapped=False):
    """Order the public roots independently of the Blocks that consume them."""
    i, m, o = TensorArgType.INPUT, TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING
    u8, u32, f32, bf = DataType.UINT8, DataType.UINT32, DataType.FLOAT32, DataType.BFLOAT16
    queries = tuple(sorted(36 * r + c for r, row in enumerate(query) for c in row))
    shards = tuple(sorted(36 * r + c for r, row in enumerate(kv) for c in row[:8]))
    hidden = tuple(36 * (k % 4) + 20 + k // 4 for k in range(40))
    yield "Window", m, u8, (256, 544), _WINDOW
    yield "layer_workspace", m, u8, None, _CORES
    # K134 has a separate Core 0 sender only when the first FA lane runs on Core 143.
    yield "compact", o, u8 if remapped else bf, (32768,) if remapped else (32, 512), _WINDOW
    yield "slot_storage", i, u32, (8,), _WINDOW
    yield "L2.compressed_pool", m, u8, (640 if cross else 65536 if long_context else 256, 320), (None,)
    yield "K221.gather_mask", m, u32, (1,), tuple(c for c in _CORES if c not in _WINDOW)
    yield "HCQA.work", m, u8, (215040,), _DENSE
    yield "QANorm.packet", o, u8, (132,), _DENSE
    yield "QKV.query", o, bf, (8, 512), queries
    yield "QKV.kv", m, u8, (70720,), hidden
    yield "Window.shard", o, u8, (136,), shards
    yield "MLA.hidden", o, u8, (2048,), hidden
    yield "MLA.qr", o, u8, (10560,), queries
    yield "WO.pack", o, u8, (41984,), queries
    yield "WO.local", m, u8, (313344,), queries
    yield "WO.reduce", m, u8, (149504,), tuple(sorted(set(_DENSE) - set(queries)))
    yield "WO.attention", o, bf, (8, 64), _DENSE
    yield "HCFFN.post_z", o, bf, (8, 4, 64), _DENSE
    yield "HCFFN.xffn", o, u8, (1024,), _DENSE
    yield "HCFFN.ffn_coeff", o, f32, (8, 24), _DENSE
    yield "first.x", i, bf, (8, 4, 64), _DENSE
    yield "first.pre_mix", i, f32, (8, 4), _DENSE
    yield (
        "rotation",
        i,
        u8 if remapped else f32,
        (2048,) if remapped else (8, 32, 2),
        tuple(sorted((*queries, *shards))),
    )
    yield "ModelWeights", i, u8, None, _CORES
    experts = ffn.expert_owners()
    mapping = (143, *_CORES[1:]) if remapped else _CORES
    dispatch = ffn.expert_owners(placement=mapping)
    for slot, rows in enumerate((2, 2, 1)):
        core = (dispatch[slot * 30],)
        yield f"Gate.requests[{slot}]", i, u8, (rows, 8), core
        if slot < 2:
            yield f"Gate.external_q[{slot}]", i, u8, (slot + 1, 5120), core
            yield f"Gate.external_s[{slot}]", i, u8, (slot + 1, 160), core
    yield "Gate.selection", o, u8, (48,), gate.selection_cores({}, dispatch)
    yield "Gate.pair", o, u8, (128,), dispatch[:90:30]
    yield "Gate.dispatch.routed", o, u8, (84616,), tuple(dispatch[r] for group in EXPERT_UP[:3] for r in group)
    yield "Gate.dispatch.shared", m, u8, (84616,), tuple(dispatch[r] for r in EXPERT_UP[3])
    yield "FFN.output.routed", o, u8, (163840,), experts[:90:30]
    yield "FFN.output.shared", m, u8, (163840,), (experts[90],)
    post = tuple(36 * r + c for r in range(4) for c in (26, 29)) if remapped else _CORES if long_context else _ROOTS
    yield "Indexer.Post.angles", i, u8, (512,), post
    yield "Indexer.Post.record", o, u8, (2176,), post
    yield "Indexer.W.result", o, u8, (512,), (0,)
    yield "Indexer.Post.wrow", o, u8, (64,), post if remapped else post[1:]
    yield "C2.rotation", i, f32, (64,), (0, 2, 3, 4) if long_context and not cross else (2, 3, 4, 5)
    if not long_context or cross:
        yield "C2.carry", i, f32, (2, 512), (2,)
    yield "C2.kg", m, f32, (2, 8, 512), tuple(sorted(_DENSE[:8]))
    yield "C2.sin", i, f32, (4, 64), (0,)
    yield "C2.cos", i, f32, (4, 64), (0,)
    yield "C2.records", o, u8, (4, 68), (0,)
    yield "K.X", m, bf, (128, 64), range(8)
    p = 5 if cross else 512 if long_context else 1
    yield "Cache.split_k", m, u8, (128 * p, 64), range(8)
    yield "Cache.split_s", m, u8, (128 * p, 4), range(8)
    yield "Cache.combined_k", m, u8, (16 * p, 544), range(8)
    yield "Cache.split_pages", i, u8, (4 * p,), range(8)
    yield "Cache.combined_pages", i, u32, (p,), range(8)
    yield "Cache.main_pages", i, u32, (p if long_context else 2,), range(4)
    fa = tuple(mapping[o] for group in FA_GROUPS for o in group)
    yield "fa_result", o, u8, (32768,), fa[::5]
    yield "fa_meta", i, u8 if remapped else DataType.UINT64, (64,) if remapped else (8,), fa
    yield "fa_mask", i, u8 if remapped else f32, (512,) if remapped else (128,), fa
    yield "page_pos", i, u8, (512,), fa[::5]
    yield (
        "FA.pages.C2",
        i,
        u8,
        (4 * p,),
        tuple(fa[t * 10 + lane] for t in range(8) for lane in range(1, 5 if long_context else 2)),
    )
    yield "Scan.pages.C2", i, u8, None, tuple(c for c in post if c >= 8)
    yield "C2.root", o if long_context else m, u8, (2052,), tuple(sorted(mapping[g[0]] for g in LI_GROUPS))
    yield "C2.fa", o if long_context else m, u8, (2052,), tuple(sorted(fa))
    if remapped:
        yield "extra_workspace", m, u8, None, (143,)
        yield "extra_model", i, u8, None, (143,)


def _engram_columns():
    yield "Engram.image_mask", TensorArgType.INPUT, DataType.UINT8, (8,), _DENSE
    for name, size in zip(
        ("windows", "multipliers", "buckets", "offsets", "count", "table_ids"), (32, 32, 96, 96, 4, 192), strict=True
    ):
        yield "Engram." + name, TensorArgType.INPUT, DataType.UINT8, (size,), _DENSE[:4]


def _assemble(binding, parts, large, engram, query, kv, scan_count):
    args = TaskArgs()
    for part in parts:
        if part.scalar_count():
            raise ValueError("C2 entry expects only tensor columns")
        for j in range(part.tensor_count()):
            args.add_tensor(part.tensor(j), part.tag(j))
    binding.roots = _validate_ranges(binding, args, large, engram, query, kv, scan_count)
    return (args,)


def _validate_ranges(binding, args, large, engram, query, kv, scan_count):
    # The U8 FA page replicas end at Scan. L14 appends 104 lookup fields after the last selection.
    placement = binding.placement
    cross = placement.start == 1023
    remapped = placement.remapped
    scan_first = (2422 if large else 2063) + int(cross or remapped)
    if scan_count != (200 if large else 96 if remapped else 94):
        raise ValueError("invalid C2 Scan field count")
    if (
        (large and engram)
        or args.scalar_count()
        or args.tensor_count() != scan_first + scan_count + 104 * engram + 2 * remapped
    ):
        raise ValueError("unexpected C2 Full entry signature")
    columns = list(_entry_columns(large, query, kv, cross=cross, remapped=remapped))
    if engram:
        columns.extend(_engram_columns())
    memory = binding.worker.device_memory()
    roots = {}
    position = 0
    seen = set()
    boundaries = {
        "L2.compressed_pool": 360,
        "FA.pages.C2": scan_first - (32 if large else 8),
        "Scan.pages.C2": scan_first,
    }
    scan_bytes = _scan_bytes(placement)
    for name, tag, dtype, shape, cores in columns:
        if name in boundaries and position != boundaries[name]:
            raise ValueError(f"misplaced C2 field {name}")
        values = []
        for core in cores:
            tensor = args.tensor(position)
            actual = tuple(tensor.shapes)
            expected = shape
            if name == "Scan.pages.C2":
                expected = (scan_bytes[core],)
            if cross and name == "FA.pages.C2":
                expected = (16 if core in _FA[:20] else 20,)
            if expected is None:
                layout_name = {"extra_workspace": "layer_workspace", "extra_model": "ModelWeights"}.get(name, name)
                segments = binding.layout[layout_name][core]
                expected = (segments[-1][1] + segments[-1][2],)
            if (
                args.tag(position) != tag
                or DataType(tensor.dtype) != dtype
                or actual != expected
                or tuple(tensor.strides) != tuple(prod(actual[k + 1 :]) for k in range(len(actual)))
            ):
                raise ValueError(
                    f"C2 root {position} {name} on Core {core} differs: {actual} {tensor.strides} "
                    f"{tensor.dtype} {args.tag(position)} expected {expected} {dtype.name} {tag}"
                )
            _validate_storage(memory, tensor, core, seen, position, name, dtype)
            values.append(tensor)
            position += 1
        roots[name] = tuple(values)
    if position != args.tensor_count():
        raise ValueError("unconsumed C2 operands")
    return MappingProxyType(roots)


def _part(args, start=0, stop=None):
    result = TaskArgs()
    for k in range(start, args.tensor_count() if stop is None else stop):
        result.add_tensor(args.tensor(k), args.tag(k))
    return result


def _column(tensors, tag):
    result = TaskArgs()
    for tensor in tensors:
        result.add_tensor(tensor, tag)
    return result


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


def _scan_layout(options, placements):
    """Separate logical root order from the actual scoring and merging sites."""
    start = options["index_start"]
    if options["index_ratio"] != 2 or type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("L2 cache production requires a legal C2 batch")
    for name in ("q", "scan", "attention"):
        if name in placements and placements[name] is None:
            raise ValueError(f"{name} requires explicit placement rows")
    q = _placement(placements.get("q"))
    scan = _placement(placements.get("scan"))
    if q is not None and scan is not None and q != scan:
        raise ValueError("explicit Scan placement differs from the actual Q and W owners")
    q = q if q is not None else scan
    receiver_core_ids = _placement(placements.get("attention"))
    receivers = tuple(
        tuple((receiver_core_ids or _CORES)[o] for group in FA_GROUPS[i : i + 4] for o in group)
        for i in range(0, 16, 4)
    )
    cache = frozenset((0, i) for i in range(8))
    slots, sites, rows, merges = [], [], [], []
    for t, owners in enumerate(LI_GROUPS):
        original = tuple((0, (q or _CORES)[r]) for r in owners)
        fragments = retrieval.partition((start + t + 1) // 2)
        positions, merge = retrieval.choose_sites(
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


def _scan_bytes(placement):
    # K138 readers consume only the page words covering their own eight-row stripes.
    scan_bytes = {}
    for token, sites in enumerate(placement.sites):
        blocks = ((placement.start + token + 1) // 2 + 7) // 8
        for stripe, (_, core) in enumerate(sites):
            first, end = blocks * stripe // 15, blocks * (stripe + 1) // 15
            if end > first and core >= 8:
                scan_bytes[core] = 4 * ((end + 15) // 16 - first // 16)
    return scan_bytes


def _validate_storage(memory, tensor, core, seen, position, name, dtype):
    address, end = _span(tensor)
    alignment = {"compact": 64, "fa_meta": 8, "fa_mask": 4, "rotation": 4}.get(name, 1)
    if address % alignment:
        raise ValueError(f"{position} {name} is not aligned to {alignment} bytes")
    if core is None:
        home = memory.get_base_addr(memory="global")
        if not home.base <= address < end <= home.base + home.nbytes:
            raise ValueError("C2 pool must be in home GM")
        return
    window = memory.get_base_addr(coreid=core)
    if not window.base <= address < end <= window.base + window.nbytes:
        raise ValueError(f"{position} {name} outside Core {core}")
    if tensor.buffer.identity in seen or tensor.buffer.identity == window.identity:
        raise ValueError(f"{position} {name} requires an independent SRAM allocation")
    seen.add(tensor.buffer.identity)
    memory.bind_input(tensor, shape=tensor.shapes, dtype=dtype, strides=tensor.strides)
