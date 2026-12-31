# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone C1 preparation and launch with the shared native compression kernel."""

import struct
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.worker import RunHandle
from simpler.wse import SramOperand

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import (
    NormPublication,
    allocate_frames,
    device_id,
    encode_bf16,
    interleaved_owner,
    physical_core_id,
    physical_core_words,
    placement_override,
    preparation,
)
from ..indexer_k.program import (
    CacheGeneration,
    argument_signature,
    bind_cache_fields,
    cache_fields,
    cache_slots,
    k_children,
    k_plan,
    main_updates,
    record_failure,
    region,
    require_available,
    require_disjoint,
    resident_compression_bytes,
)

__all__ = ["Program", "build", "children", "prepare"]


# ── Program Build ─────────────────────


@dataclass(frozen=True)
class Program:
    core: object
    orchestration: bytes
    platform: str = "wsesim"

    def chip(self, batches, *, cache=False):
        if cache:
            raise ValueError("C1 cache writeback requires K prefixes from a composed program")
        return ChipCallable.build(
            platform=self.platform,
            signature=[D.INOUT, D.IN, D.IN] * 80
            + [D.IN] * (80 * (batches - 1))
            + [D.SCALAR] * (SCALARS + 10 * batches),
            func_name="dsv41_compressor_60",
            config_name="aicpu_orchestration_config",
            binary=self.orchestration,
            children=[(60, self.core)],
        )

    def register(self, worker, *, batches=1):
        require_available(worker)
        return worker.register(self.chip(batches))

    def register_device(self, binding):
        require_available(binding.worker)
        binding.validate()
        args = binding.arguments
        return binding.worker.register(self.chip(args.scalar(2), cache=binding.cache is not None))


def children(platform="wsesim", *, build_dir, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    source = Path(__file__).parent / "kernels/incore/t60_c1_compress.cpp"
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.INOUT, D.INOUT, D.IN, D.INOUT, D.INOUT] + [D.SCALAR] * 7,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(60, core)]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    ((_, core),) = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return Program(core, binary, platform)


def c1_children(*, build_dir, compiled=None):
    root = Path(build_dir)
    return [
        *children(build_dir=root / "compress"),
        *k_children(build_dir=root / "key", fused_k=False, compiled=compiled),
    ]


# ── Resource Planning ─────────────────


def c1_plan(inputs):
    """Pack the eight row owners' gamma and K weights after their local projection."""
    if inputs["options"]["index_ratio"] != 1:
        raise ValueError("C1 requires index ratio 1")
    wk, _, gamma = inputs["index"]["operands"][3:6]
    if np.shape(wk) != (512, 5120) or np.shape(gamma) != (512,):
        raise ValueError("C1 requires WK[512,5120] and gamma[512]")
    key, scratch = k_plan(inputs)
    weights, sizes = {}, {}
    for rank in range(80):
        core = 30 * (rank % 4) + rank // 4
        data = encode_bf16(np.asarray(wk)[:, rank * 64 : rank * 64 + 64].T)
        if core < 8:
            data += np.asarray(gamma, "<f4").tobytes() + key[core]
        weights[core] = data
        if inputs.get("publish_layer_output"):
            sizes[core] = (192 if not core else 171 if core < 8 else 89) * 1024
        else:
            sizes[core] = 90176 + (1152 + scratch[core] if core < 8 else 0)
    return weights, sizes


ROWS = 8
MISSING = 0xFFFFFFFF
PROJECT, NORMALIZE, CACHE = range(3)


class Frame:
    def __init__(self, row, mode, batches, gathers, host):
        self.row = row
        self.gathers = gathers
        owner = row != MISSING
        self.fields = {"header": (0, 64)}
        self.size = 64
        self.reserve("partial0", 16384)
        split = batches == 2 and owner and mode != CACHE
        if split:
            self.reserve("partial1", 16384)
        self.reserve("exchange", 73728 * batches)
        for b in range(batches):
            if owner and mode != PROJECT:
                self.reserve(f"normalized{b}", 1024)
        if mode == CACHE and owner:
            self.reserve("rotation", 256 * batches)
            self.reserve("rotated", 128)
        if gathers:
            self.reserve("scratch", 1024 * batches)
        self.workspace = self.size
        self.reserve("wk", 65536)
        if owner and mode != PROJECT:
            self.reserve("gamma", 2048)
        for b in range(batches):
            if host[b]:
                self.reserve(f"x{b}", 1024)

    def reserve(self, name, nbytes):
        start = (self.size + 63) // 64 * 64
        self.fields[name] = start, nbytes
        self.size = start + nbytes

    def offset(self, name):
        return self.fields.get(name, (0, 0))[0]

    def header(self, slots):
        return struct.pack(
            "<16I",
            self.row,
            self.gathers,
            self.offset("partial0"),
            self.offset("partial1") or self.offset("partial0"),
            self.offset("exchange"),
            self.offset("gamma"),
            self.offset("normalized0"),
            self.offset("normalized1"),
            self.offset("next_prefix"),
            0,
            0,
            self.offset("rotation"),
            self.offset("rotated"),
            *slots,
            self.offset("scratch"),
        )


# ── Request Preparation ───────────────


def graph_fields(inputs, placement=None):
    return cache_fields(inputs)


def bind_c1_fields(batch, inputs):
    return bind_cache_fields(batch, inputs)


def prepare(worker, inputs, *, device_ids=None, placement=None, arena_offset=16 * 1024**2):
    """Adopt completed standalone HC outputs before the next binding retires their producer."""
    _, sources = inputs_for_batches(inputs)
    require_available(worker)
    upstream = []
    for source in sources:
        if isinstance(source, dict):
            activation(source, worker, None)
            publication = source["publication"]
            publication.producer["batch"].wait(publication.completion)
            if all(producer is not publication.producer for producer in upstream):
                upstream.append(publication.producer)
    with preparation(worker, None, *upstream) as batch:
        binding = prepare_in_graph(
            batch,
            inputs,
            device_ids=device_ids,
            placement=placement,
            arena_offset=arena_offset,
            binding_type=Deployment,
        )
        return binding


BLOCKS = 80
SCALARS = 5 + 10


def inputs_for_batches(inputs):
    if "following" in inputs:
        raise ValueError("use explicit C1 batches")
    if "batches" in inputs:
        sources = tuple(inputs["batches"])
        if len(sources) not in (1, 2) or "norm" in inputs or "x" in inputs:
            raise ValueError("expected one or two independent C1 batches")
        return CACHE if "main_cache" in inputs else NORMALIZE, sources
    source = inputs["norm"] if "norm" in inputs else inputs["x"]
    return CACHE if "main_cache" in inputs else PROJECT, (source,)


@dataclass
class Binding:
    batch: object
    device_ids: tuple
    placement: tuple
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
    arguments: object = None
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
            argument_signature(self.arguments),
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


def _bind(plan, sources, weight, gamma, rotation, slots, targets):  # noqa: PLR0912
    fields, batch = plan.fields, plan.batch
    operands, writes, fixed = {}, [], []

    byte_inputs = resident_compression_bytes(sources, targets)

    def view(e, *, activation=False):
        t = e.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16) if activation and not byte_inputs else e.tensor()
        return batch.view(t, child=e.child, core=e.core, address=e.address)

    def static(e, data):
        batch.input(view(e), data=data)
        fixed.append(region("C1 static", e.address, e.nbytes))

    def runtime(e):
        batch.output(view(e))
        writes.append(region("C1 workspace", e.address, e.nbytes))

    for rank, (layout, frame) in enumerate(zip(plan.layouts, plan.frames, strict=True)):
        row = layout.row
        for name, (offset, size) in layout.fields.items():
            fields[rank, name] = frame.slice(offset, size)
        batch.workspace(view(fields[rank, "exchange"]), data=0)
        selected = [0, 0]
        if plan.mode == CACHE and row != MISSING:
            selected[: plan.batches] = map(int, slots[row::8])
            static(fields[rank, "rotation"], rotation[row::8].tobytes())
            runtime(fields[rank, "rotated"])
            for b in range(plan.batches):
                e = fields[rank, f"normalized{b}"]
                fields[row, f"row{b}"] = e
                runtime(e)
                target = targets[8 * b + row]
                prefix = Endpoint(target.address, 1024, target.child, target.core, target.device)
                fields[row, f"k_prefix{b}"] = prefix
            fields[row, "normalized"] = fields[row, "row0"]
        static(fields[rank, "header"], layout.header(selected))
        static(fields[rank, "wk"], encode_bf16(weight[:, rank * 64 : (rank + 1) * 64].T))
        if "gamma" in layout.fields:
            static(fields[rank, "gamma"], gamma.tobytes())
        if layout.gathers:
            runtime(fields[rank, "scratch"])
        for b, source in enumerate(sources):
            if f"partial{b}" in layout.fields:
                runtime(fields[rank, f"partial{b}"])
            if plan.mode == NORMALIZE and row != MISSING:
                runtime(fields[rank, f"normalized{b}"])
            if not plan.source_bindings[b]:
                local = fields[rank, f"x{b}"]
                static(local, encode_bf16(np.asarray(source)[:, 64 * rank : 64 * (rank + 1)]))
                x = view(local, activation=True)
            else:
                ep, _ = plan.source_bindings[b][rank]
                if isinstance(source, dict):
                    x = view(ep, activation=True)
                    batch.input(x)
                else:
                    x = source[rank]
            operands[b, rank] = x.tensor

    plan.writes = tuple(writes)
    return operands, fixed


def arguments(binding, workspaces, operands, targets, group):
    args = TaskArgs()
    for rank, workspace in enumerate(workspaces):
        args.add_tensor(workspace, TensorArgType.INOUT)
        args.add_tensor(operands[0, rank], TensorArgType.INPUT)
        weight = binding.fields[rank, "wk"]
        size = 65536 + 2048 * ((rank, "gamma") in binding.fields)
        args.add_tensor(weight.address.tensor((size,), DataType.UINT8), TensorArgType.INPUT)
    if binding.batches == 2:
        for rank in range(BLOCKS):
            args.add_tensor(operands[1, rank], TensorArgType.INPUT)
    prefixes = {rank: row for row, rank in enumerate(binding.roots)} if targets else {}
    if binding.cache is not None:
        (home,) = binding.cache["pool"]["home_tensors"]
        args.add_tensor(home, TensorArgType.INOUT)

    writers = sum(1 << rank for rank in prefixes)
    cores = tuple(core for _, core in binding.placement)
    for scalar in (
        group,
        binding.mode,
        binding.batches,
        writers & ((1 << 64) - 1),
        writers >> 64,
        *physical_core_words(cores),
    ):
        args.add_scalar(scalar)
    for source in binding.source_bindings:
        # HC may send from a core outside the projection cohort.
        source_cores = tuple(ep.core for ep, _ in source) if source else cores
        for word in physical_core_words(source_cores, distinct=False):
            args.add_scalar(word)
    return args


def prepare_in_graph(
    batch,
    inputs,
    *,
    device_ids=None,
    placement=None,
    targets=(),
    group_id=3,
    arena_offset=None,
    binding_type=Binding,
):
    """Plan every operand in the caller's batch before its first upload."""
    worker = batch.worker
    mode, sources = inputs_for_batches(inputs)
    count = len(sources)
    if type(group_id) is not int or not 0 <= group_id < 8 or (mode == CACHE) != bool(targets):
        raise ValueError("C1 cache writes require the actual local K prefixes and a valid Group")
    members = tuple(inputs.get("members", range(80)))
    devices, memories, sites = deployment_sites(worker, device_ids, placement, members)
    bindings = tuple(activation(src, worker, batch) for src in sources)
    publications = tuple(src["publication"] for src in sources if isinstance(src, dict))
    if publications:
        held = ExitStack()
        batch.callback(held.close)
        for pub in dict.fromkeys(publications):
            if not pub.completion.finalized:
                raise ValueError("C1 requires a completed HC norm producer")
            pub.require(worker)
    weight = np.asarray(inputs["wk"])
    gamma = np.asarray(inputs["gamma"], "<f4") if mode != PROJECT else None
    if weight.shape != (512, 5120) or (gamma is not None and gamma.shape != (512,)):
        raise ValueError("C1 requires WK[512,5120] and one scale per normalized channel")
    start, cache = inputs.get("start", 0), inputs.get("main_cache")
    updates, slots, rotation = (), (), None
    roots = tuple(range(8))
    if cache is not None:
        destinations = _prefixes(batch, targets, devices, 8, count)
        if not set(destinations) <= set(sites):
            raise ValueError("C1 K64 destinations must be active projection sites")
        roots = tuple(sites.index(x) for x in destinations)
        updates = main_updates(worker, cache, devices, start, 8 * count, batch=batch)
        slots = cache_slots(cache["table"], cache["pool"]["shape"][0], start, 8 * count)
        rotation = np.asarray(inputs["rotation"], "<f4").reshape(8 * count, 64)
    layouts = []
    for rank, site in enumerate(sites):
        row = roots.index(rank) if rank in roots else MISSING
        gathers = sum(
            1 << b for b, parts in enumerate(bindings) if parts and (parts[rank][0].child, parts[rank][0].core) != site
        )
        layouts.append(Frame(row, mode, count, gathers, [not part for part in bindings]))
    frames = _frames(
        worker,
        memories,
        devices,
        sites,
        [f.size for f in layouts],
        batch if arena_offset is None else None,
        arena_offset,
        bindings,
    )
    result = binding_type(
        batch,
        devices,
        sites,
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
    operands, static = _bind(result, sources, weight, gamma, rotation, slots, targets)
    frames = tuple(frame.slice(0, layout.workspace).tensor() for frame, layout in zip(frames, layouts, strict=True))
    result.arguments = arguments(result, frames, operands, targets, group_id)
    result.image = CacheGeneration(worker, static, batch=batch)
    batch.callback(result.image.close)
    result.original = result._signature()
    result.validate()
    return result


# ── Execution ─────────────────────────
class Deployment(Binding):
    _output_run: RunHandle | None = None
    _confirmed: RunHandle | None = None

    def launch(self, entry, *, config=None):
        self.validate()
        config = config or CallConfig()

        try:
            completion = self.batch.launch(
                entry,
                self.arguments,
                config,
                before_submit=lambda: require_disjoint((*self.image.regions, *self.writes)),
            )
        except BaseException as error:
            record_failure(self.batch, error)
            raise
        self._output_run = self.metadata["completion"] = completion
        self._confirmed = None
        return completion

    def wait(self, completion, *, timeout=None):
        """Confirm one invocation before making any of its batches available."""
        if (
            not isinstance(completion, RunHandle)
            or completion is not self._output_run
            or completion is not self.metadata.get("completion")
        ):
            raise ValueError("expected the actual C1 producing Run")
        if completion is not self._confirmed:
            try:
                self.batch.wait(completion, timeout=timeout)
            except BaseException as error:
                record_failure(self.batch, error)
                raise
            self._confirmed = completion

    # ── Results ───────────────────────────
    def output_bindings(self, batch):
        run = self.metadata.get("completion")
        if not isinstance(run, RunHandle) or not run.finalized or not 0 <= batch < self.batches:
            raise ValueError("expected a completed C1 batch")
        self.wait(run)
        self.validate()
        rows = [self.fields[r, f"partial{batch}"].slice(2048 * t, 2048) for t, r in enumerate(self.roots)]
        result = {"latent": rows}
        if self.mode == NORMALIZE:
            result["latent_out"] = [self.fields[r, f"normalized{batch}"] for r in self.roots]
        return result


# ── Private Implementation ────────────


def activation(source, worker, batch):
    if isinstance(source, tuple) and source and isinstance(source[0], SramOperand):
        if batch is None or len(source) != 80:
            raise ValueError("pending norm must belong to this SRAM batch")
        for v in source:
            if (
                v.address is None
                or not v.contiguous
                or tuple(v.tensor.shapes) != (8, 64)
                or v.tensor.dtype != DataType.BFLOAT16.value
            ):
                raise ValueError("requires eighty native BF16 [8,64] shards")
            batch.indirect_input(v)
        return tuple((Endpoint(v.address, 1024, v.child, v.core, v.device), 128) for v in source)
    if isinstance(source, dict):
        publication = source.get("publication")
        if not isinstance(publication, NormPublication):
            raise ValueError("resident activation requires an actual HC norm publication")
        return publication.inputs(worker, source)
    if np.asarray(source).shape != (8, 5120):
        raise ValueError("activation requires [8,5120]")
    return ()


def deployment_sites(worker, device_ids, placement, members):
    devices = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    sites = positions(members, placement)
    return devices, (worker.device_memory(),), sites


def positions(members, rows):
    """Map logical owners directly to physical Cores and rank order."""
    if len(members) != 80 or len(set(members)) != 80 or any(type(i) is not int or not 0 <= i < 120 for i in members):
        raise ValueError("requires eighty distinct source logical owners")
    return tuple((0, physical_core_id(interleaved_owner(owner), rows)) for owner in members)


def _frames(worker, memories, devices, sites, sizes, batch, offset, activations):
    for memory, device in zip(memories, devices, strict=True):
        if worker._config.get("device_id", 0) != device:
            raise ValueError("compressor physical Device differs from the selected Device")
        memory.get_base_addr(coreid=0)
    cores = tuple(site[1] for site in sites)
    if batch is not None:
        allocated, _ = allocate_frames(batch, cores, sizes)
    else:
        if type(offset) is not int or offset < 0 or offset % 64:
            raise ValueError("compressor arena offset must be nonnegative and 64-byte aligned")
        allocated = tuple(memories[0].get_base_addr(coreid=k) + offset for k in cores)
    frames = [
        Endpoint(address, size, 0, core, devices[0])
        for address, size, core in zip(allocated, sizes, cores, strict=True)
    ]
    _validate(
        memories,
        devices,
        live=[(f"batch_{b}.hidden_{r}", e) for b, act in enumerate(activations) for r, (e, _) in enumerate(act)],
        writes=[(f"arena_{r}", e) for r, e in enumerate(frames)],
    )
    require_disjoint(region("compressor arena", e.address, e.nbytes) for e in frames)
    return tuple(frames)


def _prefixes(batch, targets, devices, rows, batches):
    """One writable K prefix per ordered column shard and batch."""
    if batch is None or len(targets) != 8 * batches:
        raise ValueError("one K projection needs eight ordered prefixes per batch")
    seen = set()
    sites = []
    for v in targets:
        if (
            not isinstance(v, SramOperand)
            or v.child != 0
            or v.device != devices[0]
            or v.address is None
            or not v.contiguous
            or tuple(v.tensor.shapes) != (rows, 64)
            or v.tensor.dtype != DataType.BFLOAT16.value
            or v.nbytes != 128 * rows
            or v.base in seen
        ):
            raise ValueError("invalid or repeated K64 destination")
        seen.add(v.base)
        sites.append((v.child, v.core))
        batch.indirect_input(v)
    if len(set(sites[:8])) != 8 or any(site != sites[i % 8] for i, site in enumerate(sites)):
        raise ValueError("K prefixes must have eight distinct, stable physical owners")
    return tuple(sites[:8])


def _validate(memories, device_ids, *, live, writes):
    """Check named Endpoint pairs against actual Core windows and each other.

    Both arguments are flat iterables of (source-field-name, Endpoint). They
    include every deployment member before any write begins. GM-only inputs
    must be checked by their owning GM interface, not described as SRAM here.
    No binding, copying, allocation, completion wait or upload occurs here.
    """

    memories = tuple(memories) if isinstance(memories, (tuple, list)) else (memories,)
    devices = (device_ids,) if isinstance(device_ids, int) else tuple(device_ids)
    if len(memories) != 1 or len(devices) != 1:
        raise ValueError("DSv4.1 SRAM preflight requires one Device and one memory view")
    live, writes = tuple(live), tuple(writes)
    windows = {}
    for name, endpoint in live + writes:
        if not isinstance(endpoint, Endpoint):
            raise TypeError(f"{name}: SRAM preflight requires an explicit Endpoint")
        if endpoint.child != 0 or endpoint.device_id != devices[0]:
            raise ValueError(f"{name}: endpoint must belong to the selected Device")
        key = endpoint.child, endpoint.core
        if key not in windows:
            windows[key] = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        window = windows[key]
        if endpoint.address.identity != window.identity:
            from simpler.task_interface import DataType  # noqa: PLC0415

            memories[endpoint.child].bind_input(endpoint.tensor(), shape=(endpoint.nbytes,), dtype=DataType.UINT8)
        relative = endpoint.address.base - window.base
        if relative < 0 or relative > window.nbytes or endpoint.nbytes > window.nbytes - relative:
            raise ValueError(f"{name}: endpoint exceeds its actual Core application SRAM")
    for source_name, source in live:
        for target_name, target in writes:
            if (source.device_id, source.core) != (target.device_id, target.core):
                continue
            if max(source.address.base, target.address.base) < min(
                source.address.base + source.nbytes, target.address.base + target.nbytes
            ):
                raise ValueError(
                    f"live SRAM {source_name} overlaps writable {target_name}; choose a disjoint arena offset"
                )
