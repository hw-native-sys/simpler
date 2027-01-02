# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone C2 and the L2 Full compressor with resident K writeback."""

import logging
import struct
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np
from simpler.buffer import FixedMemoryAddress
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import RunHandle, RunReclamationUnconfirmed, Worker
from simpler.wse import SramBinding, SramOperand

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import (
    NormPublication,
    allocate_frames,
    device_id,
    encode_bf16,
    flash_norm_compiler,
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
    reserve_fixed_output,
    resident_compression_bytes,
)

__all__ = ["build", "children", "prepare", "Program", "c2_children", "c2_plan", "bind_c2_fields"]

# ── Program Build ─────────────────────


@dataclass(frozen=True)
class Program:
    core: object
    orchestration: bytes
    platform: str = "wsesim"

    def chip(self, batches, *, cache=False):
        return ChipCallable.build(
            platform=self.platform,
            signature=[D.INOUT, D.IN, D.IN] * 80
            + [D.IN] * (80 * (batches - 1))
            + [D.INOUT] * int(cache)
            + [D.SCALAR] * (SCALARS + 10 * batches),
            func_name="dsv41_compressor_61",
            config_name="aicpu_orchestration_config",
            binary=self.orchestration,
            children=[(61, self.core)],
        )

    def register(self, worker, *, batches=1):
        require_available(worker)
        return worker.register(self.chip(batches))

    def register_device(self, binding):
        require_available(binding.worker)
        binding.validate()
        args = binding.arguments
        return binding.worker.register(self.chip(args.scalar(2), cache=binding.cache is not None))


def c2_children(*, build_dir, graph=False, compiled=None):
    """Bind flash normalization and fused K to the L2 entry owned by the layer."""
    root = Path(build_dir)
    (root / "compress").mkdir(parents=True, exist_ok=True)
    compiler = flash_norm_compiler("wsesim", flash_norm=True)
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.INOUT, D.INOUT, D.IN, D.INOUT, D.INOUT] + [D.SCALAR] * 9,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/t61_c2_compress.cpp"),
            core_type="",
            build_dir=str(root / "compress"),
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(61, core), (250 if graph else 132, k_children(build_dir=root / "key", compiled=compiled)[0][1])]


def children(platform="wsesim", *, build_dir, pto_isa_root=None, flash_norm=False):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels/incore/t61_c2_compress.cpp"
    compiler = flash_norm_compiler(platform, flash_norm=flash_norm)
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.INOUT, D.INOUT, D.IN, D.INOUT, D.INOUT] + [D.SCALAR] * 9,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(61, core)]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    ((_, core),) = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return Program(core, binary, platform)


# ── Resource Planning ─────────────────


def c2_plan(inputs):
    """Plan per-core model bytes and writable extents for K61 followed by K132."""
    cores, pools = _sites(inputs)
    wk, wg, gamma = inputs["index"]["operands"][3:6]
    if any(np.shape(w) != (512, 5120) for w in (wk, wg)) or np.shape(gamma) != (512,):
        raise ValueError("C2 requires two [512,5120] projection matrices and gamma[512]")
    key, scratch = k_plan(inputs)
    weights, sizes = {}, {}
    for rank, core in enumerate(cores):
        data = b"".join(encode_bf16(np.asarray(w)[:, rank * 64 : rank * 64 + 64].T) for w in (wk, wg))
        # State ranks project into independent KG roots instead of inline scratch.
        size = 188480 - 32768 * (rank < 8)
        if core in pools:
            data += np.asarray(gamma, "<f4").reshape(512).tobytes()
            size += 1024
        # The K model is packed tightly. Only its workspace starts on a 128-byte boundary.
        if core in key:
            data += key[core]
            size = ((size + 127) & ~127) + scratch[core]
        weights[core], sizes[core] = data, size
    return weights, sizes


MISSING = 0xFFFFFFFF
PARTIAL = 64
FIELDS = ("exchange", "gamma", "carry", "next_carry", "rotation", "rotated", "normalized", "reserved0", "reserved1")


@dataclass(frozen=True)
class Role:
    reducer: int
    pool: int
    state: int
    latent: int

    def state_offset(self, odd):
        token = 6 + odd
        first = 4 * token + 2 * (self.state % 2)
        gate = self.reducer in (first + 32, first + 33)
        return PARTIAL + token * 2048 + 256 * self.state + (16384 - 256) * gate


def _positions(placement, targets, odd):
    # The same eight receivers own the live column prefixes in every batch.
    if targets:
        latent = tuple(placement.index((v.child, v.core)) for v in targets)
        pool = tuple(latent[i] for i in (2, 3, 4, 5 if odd else 0))
    else:
        latent = tuple(range(8))
        pool = latent[:4]
    if len(set(latent)) != 8:
        raise ValueError("C2 requires eight distinct K64 destinations")
    # One resident N32 per PE is kept by each pool. The even final pool also consumes state row six.
    jobs = (0, 4, 12, 20) if odd else (0, 8, 16, 28)
    chosen = dict(zip(jobs, pool, strict=True))
    # For each state keep a compatible K or G chunk at the output's physical address.
    if odd:
        state_jobs = (29, 62, 61, 63, 60, 31, 28, 30) if targets else (60, 62, 61, 63, 29, 31, 28, 30)
    else:
        state_jobs = (57, 27, 56, 59, 24, 58, 25, 26) if targets else (56, 58, 57, 59, 24, 27, 25, 26)
    for state, j in enumerate(state_jobs):
        if state not in pool:
            chosen[j] = state
    # Retain the certified matching's tie order for jobs with equally distant consumers.
    if targets:
        displaced = (62, 29, 61, 63, 60, 31, 28, 30) if odd else (27, 24, 56, 59, 28, 58, 25, 26)
    else:
        displaced = (29, 12, 20, 31, 28, 30) if odd else (8, 16, 24, 28, 27, 25, 26)
    occupied = set(chosen.values())
    free = (x for x in dict.fromkeys((*displaced, *range(80))) if x not in occupied)
    receivers = tuple(chosen[j] if j in chosen else next(free) for j in range(64))
    if len(set(receivers)) != 64 or not set((*pool, *range(8))) <= set(receivers):
        raise ValueError("invalid C2 reduction coverage")
    return latent, pool, receivers


def _roles(placement, targets, *, odd, batches):
    latent, pool, receivers = _positions(placement, targets, odd)

    def role(owners, r):
        return owners.index(r) if r in owners else MISSING

    result = []
    for r in range(80):
        b = role(pool, r)
        result.append(Role(role(receivers, r), b, r if r < 8 else MISSING, role(latent, r)))
    return tuple(result)


class Frame:
    def __init__(self, role):
        self.role = role
        self.fields = {"header": (0, 64), "kg": (PARTIAL, 32768)}
        self.size = PARTIAL + 32768

    def reserve(self, name, size):
        if size:
            start = (self.size + 63) // 64 * 64
            self.fields[name] = (start, size)
            self.size = start + size

    def offset(self, name):
        return self.fields.get(name, (0, 0))[0]

    def header(self, slots, gathers, *, paired):
        r = self.role
        destination = self.offset("latent")
        flags = int(paired) << 31 | (destination // 64) << 16 | (self.offset("scratch") // 64) << 2 | gathers
        return struct.pack(
            "<16I", r.reducer, r.pool, r.state, r.latent, *(self.offset(f) for f in FIELDS), *slots, flags
        )


# ── Request Preparation ───────────────


def graph_fields(inputs, placement=None):
    return cache_fields(inputs)


def bind_c2_fields(batch, inputs):
    cores, _ = _sites(inputs)
    options = inputs["options"]
    result = bind_cache_fields(batch, inputs)
    kg = dict(zip(sorted(cores[:8]), result["kg"], strict=True))
    # The last token's K and gate fragments share a 512-byte pair in each state rank's KG projection.
    token = 6 + (options["index_start"] & 1)
    gate_ranks = (2, 3, 5) if not options["index_start"] & 1 else (1, 2, 3, 4)
    result["state"] = tuple(
        kg[core].slice(2048 * token + 256 * r + (16384 - 256) * (r in gate_ranks), 512)
        for r, core in enumerate(cores[:8])
    )
    return result


def prepare(
    worker,
    inputs,
    *,
    device_ids=None,
    placement=None,
    members=None,
    arena_offset=16 * 1024**2,
):
    """Adopt completed HC frames and initialize one fixed SRAM batch."""
    require_available(worker)
    upstream = []
    for source in activations(inputs):
        if isinstance(source, dict):
            activation(source, worker, None)
            publication = source["publication"]
            if not isinstance(publication.completion, RunHandle):
                raise ValueError("C2 standalone preparation requires completed resident producers")
            if all(producer is not publication.producer for producer in upstream):
                publication.producer["batch"].wait(publication.completion)
                upstream.append(publication.producer)
    with preparation(worker, None, *upstream) as batch:
        cache = inputs.get("main_cache")
        generation = cache["pool"]["generation"] if cache is not None else None
        with ExitStack() as protected:
            if generation is not None:
                generation.retain(worker, protected)
            binding = prepare_in_graph(
                batch,
                inputs,
                device_ids=device_ids,
                placement=placement,
                members=members,
                arena_offset=arena_offset,
                binding_type=Deployment,
            )
        permit = inputs.get("pool_write")
        revision = generation.revision if generation is not None else 0
        if generation is not None:
            if permit is not None:
                permit.expect(binding.pool_updates)
            generation.check(worker, revision, binding.pool_updates)
        binding.metadata.update(permit=permit, generation=generation, revision=revision)
        return binding


BLOCKS = 80
SCALARS = 7 + 10


def _plan_role(role, site, rank, activations, *, odd, main, targets):
    f = Frame(role)
    pool = role.pool != MISSING
    f.reserve("exchange", 155648)
    if pool:
        if role.pool == 0 and odd:
            f.reserve("carry", 4096)
            f.reserve("next_carry", 4096 if len(activations) > 1 else 0)
        if main:
            f.reserve("rotation", 256 * len(activations))
            f.reserve("rotated", 128)
        f.reserve("normalized", 896)
    if role.latent != MISSING:
        if not targets:
            f.reserve("latent", 1024)
    gathers = 0
    for n, parts in enumerate(activations):
        if parts:
            src, stride = parts[rank]
            if (src.child, src.core) != site or stride != 128:
                gathers |= 1 << n
    if gathers:
        f.reserve("scratch", 1024 * len(activations))
    f.reserve("wk", 65536)
    f.reserve("wg", 65536)
    if pool:
        f.reserve("gamma", 2048)
    for n, parts in enumerate(activations):
        if not parts:
            f.reserve(f"x{n}", 1024)

    return f, gathers


class _Output(TypedDict):
    worker: Worker
    memory: str
    device_ids: tuple[int, ...]
    owners: tuple[int, ...]
    endpoints: dict[int, Endpoint]
    addresses: dict[int, FixedMemoryAddress]
    shape: tuple[int, int]
    dtype: str
    nbytes: int
    completion: RunHandle


class ResidentOutput(_Output, total=False):
    backing_bytes: int
    publication: "Publication"


def _residency(worker, devices, owners, endpoints, *, latent, completion) -> ResidentOutput:
    return ResidentOutput(
        worker=worker,
        memory="sram",
        device_ids=devices,
        owners=tuple(owners),
        endpoints=dict(zip(owners, endpoints, strict=True)),
        addresses={o: e.address for o, e in zip(owners, endpoints, strict=True)},
        shape=(4 if latent else 2, 64),
        dtype="bf16" if latent else "fp32",
        nbytes=endpoints[0].nbytes,
        completion=completion,
    )


def _writer_mask(roles, ranks, main):
    return sum((1 << i) for i, r in enumerate(ranks) if main and roles[r].pool != MISSING)


@dataclass(frozen=True, eq=False)
class Publication:
    """One ordered output of the confirmed standalone producer."""

    producer: object
    field: str
    completion: RunHandle
    generation: CacheGeneration
    owners: tuple
    endpoints: tuple

    def require(self, worker, field, source):
        self.generation.require(worker, 1)
        producer = self.producer
        if (
            producer.worker is not worker
            or producer._output_run is None
            or producer._output_run[0] is not self.completion
            or producer.metadata.get("completion") is not self.completion
            or producer._output_run[1][field] is not self.generation
            or self.field != field
            or source.get("completion") is not self.completion
            or not self.completion.finalized
            or tuple(source["device_ids"]) != producer.device_ids
            or tuple(source["owners"]) != self.owners
            or set(source.get("addresses", ())) != set(self.owners)
        ):
            raise ValueError("C2 publication differs from its producer, completion or ordered owners")
        for rank, (owner, e) in enumerate(zip(self.owners, self.endpoints, strict=True)):
            if (
                source["endpoints"][owner] is not e
                or source["addresses"][owner] is not e.address
                or producer.fields[rank, field] is not e
                or self.generation.regions[rank] != region(field, e.address, 512)
            ):
                raise ValueError("C2 publication changed its ordered SRAM endpoints")


@dataclass
class Binding:
    batch: SramBinding
    device_ids: tuple
    placement: tuple
    roles: tuple
    frames: tuple
    fields: dict
    options: dict
    arguments: object
    writer_masks: tuple
    indirect: tuple
    source_bindings: tuple
    cache: object
    pool_updates: tuple
    writes: tuple
    image: CacheGeneration = field(init=False)
    norm_publications: tuple = ()
    metadata: dict = field(default_factory=dict)
    original: tuple = field(init=False, repr=False)

    @property
    def worker(self):
        return self.batch.worker

    def _signature(self):
        return (
            self.worker,
            self.batch,
            self.device_ids,
            self.placement,
            self.roles,
            self.frames,
            tuple(self.fields.items()),
            tuple(self.options.items()),
            argument_signature(self.arguments),
            tuple((c, argument_signature(t)) for c, t in self.indirect),
            self.writer_masks,
            self.source_bindings,
            self.norm_publications,
            id(self.cache),
            self._pool_signature(),
            self.image,
            self.pool_updates,
            self.writes,
        )

    def _pool_signature(self):
        if self.cache is None:
            return ()
        pool = self.cache["pool"]
        return (
            id(pool),
            tuple(pool["owners"]),
            tuple(pool["owner_placement"].items()),
            tuple(pool["addresses"].items()),
            tuple(pool["tensors"].items()),
            tuple(pool["home_tensors"]),
            tuple(pool["shape"]),
            pool["dtype"],
            pool["nbytes"],
            pool["global_offset"],
        )

    def validate(self):
        if self.arguments.scalar_count() != SCALARS + 10 * self.options["batches"]:
            raise ValueError("invalid C2 Root argument layout")
        mask = _writer_mask(self.roles, range(len(self.roles)), self.options["main"])
        actual = self.arguments.scalar(5) | (self.arguments.scalar(6) << 64)
        if actual != mask:
            raise ValueError("invalid C2 writer mask")
        if self._signature() != self.original:
            raise ValueError("compressor changed its prepared operands")
        self.image.require(self.worker, 0)
        for publication in self.norm_publications:
            publication.require(self.worker)
        if self.cache is not None:
            expected = main_updates(
                self.worker,
                self.cache,
                self.device_ids,
                self.options["start"] // 2,
                4 * self.options["batches"],
                batch=self.batch,
            )
            if expected != self.pool_updates:
                raise ValueError("compressor pool publication changed after preparation")

    def resident_outputs(self, completion):
        if completion is None or completion is not self.metadata.get("completion"):
            raise ValueError("C2 requires its actual producing completion")
        return dict(latent_k64=self.output("latent", completion), c2_state=self.output("state", completion))

    def output(self, field, completion, *, owners=None):
        eps = tuple(self.fields[i, field] for i in range(8))
        latent = field == "latent"
        owners = self.options["owners"] if owners is None else owners
        value = _residency(self.worker, self.device_ids, owners, eps, latent=latent, completion=completion)
        if latent:
            value["backing_bytes"] = eps[0].nbytes
        return value


def _workspace(binding, rank):
    frame = binding.frames[rank]
    end = binding.fields[rank, "wk"].address.base - frame.address.base
    return frame.slice(0, end).tensor()


def arguments(binding, operands, targets, group):
    prefixes = {r: role.latent for r, role in enumerate(binding.roles) if targets and role.latent != MISSING}
    writers = {r for r, role in enumerate(binding.roles) if binding.options["main"] and role.pool != MISSING}
    args = TaskArgs()
    batches = binding.options["batches"]
    for rank in range(BLOCKS):
        args.add_tensor(_workspace(binding, rank), TensorArgType.INOUT)
        args.add_tensor(operands[0, rank], TensorArgType.INPUT)
        weight = binding.fields[rank, "wk"]
        size = 131072 + 2048 * ((rank, "gamma") in binding.fields)
        args.add_tensor(weight.address.tensor((size,), DataType.UINT8), TensorArgType.INPUT)
    if batches == 2:
        for rank in range(BLOCKS):
            args.add_tensor(operands[1, rank], TensorArgType.INPUT)
    if binding.cache is not None:
        (home,) = binding.cache["pool"]["home_tensors"]
        args.add_tensor(home, TensorArgType.INOUT)

    prefix_mask = sum(1 << rank for rank in prefixes)
    writer_mask = sum(1 << rank for rank in writers)
    cores = tuple(core for _, core in binding.placement)
    for scalar in (
        group,
        binding.options["start"],
        batches,
        prefix_mask & ((1 << 64) - 1),
        prefix_mask >> 64,
        writer_mask & ((1 << 64) - 1),
        writer_mask >> 64,
        *physical_core_words(cores),
    ):
        args.add_scalar(scalar)
    for source in binding.source_bindings:
        # HC may send from a core outside the projection cohort.
        source_cores = tuple(ep.core for ep, _ in source) if source else cores
        for word in physical_core_words(source_cores, distinct=False):
            args.add_scalar(word)
    return args


def _bind_rank(fields, inputs, rotation, slots, r, plan, gathers, write, *, paired):
    role = plan.role
    selected = [0, 0]
    if role.pool != MISSING:
        write(fields[r, "gamma"], np.asarray(inputs["gamma"], "<f4").reshape(512).tobytes())
        if (r, "carry") in fields:
            write(fields[r, "carry"], np.asarray(inputs["state"], "<f4").reshape(2, 512).tobytes())
        if rotation is not None:
            write(fields[r, "rotation"], rotation[role.pool :: 4].tobytes())
            for b, pos in enumerate(slots[role.pool :: 4]):
                selected[b] = int(pos)
    write(fields[r, "header"], plan.header(selected, gathers, paired=paired))
    for name in ("wk", "wg"):
        write(fields[r, name], encode_bf16(np.asarray(inputs[name])[:, r * 64 : (r + 1) * 64].T))


def _activation(binding, source, n, r, gathers, view, write):
    parts = binding.source_bindings[n]
    if not parts:
        e = binding.fields[r, f"x{n}"]
        return write(e, encode_bf16(np.asarray(source)[:, r * 64 : (r + 1) * 64]), activation=True)
    e, stride = parts[r]
    if isinstance(source, dict):
        x = view(e, activation=True)
        binding.batch.input(x)
    else:
        x = source[r]
    return x


def _populate(binding, plans, inputs, sources, targets, rotation, slots):
    batch, fields = binding.batch, binding.fields
    writes, static = [], []
    operands = {}

    byte_inputs = resident_compression_bytes(sources, targets)

    def view(e, *, activation=False):
        tensor = e.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16) if activation and not byte_inputs else e.tensor()
        return batch.view(tensor, child=e.child, core=e.core, address=e.address)

    def write(e, data, *, activation=False):
        target = view(e, activation=activation)
        batch.input(target, data=data)
        static.append(region("C2 static", e.address, e.nbytes))
        return target

    for r, ((plan, gathers), frame) in enumerate(zip(plans, binding.frames, strict=True)):
        for name, (at, size) in plan.fields.items():
            fields[r, name] = frame.slice(at, size)
        role = plan.role
        if role.state != MISSING:
            fields[role.state, "state"] = frame.slice(role.state_offset(binding.options["start"] & 1), 512)
        if targets and role.latent != MISSING:
            v = targets[role.latent]
            fields[role.latent, "latent"] = Endpoint(v.address, v.nbytes, v.child, v.core, v.device)
            if len(sources) == 2:
                second = targets[8 + role.latent]
                fields[role.latent, "following"] = Endpoint(
                    second.address, second.nbytes, second.child, second.core, second.device
                )

        batch.workspace(view(fields[r, "exchange"]), data=0)
        for name in ("kg", "next_carry", "rotated", "normalized", "scratch", "latent"):
            if name not in plan.fields:
                continue
            e = fields[r, name]
            if name == "latent":
                e = e.slice(0, 512)
            writes.append(region(name, e.address, e.nbytes))
            batch.output(view(e))
        _bind_rank(fields, inputs, rotation, slots, r, plan, gathers, write, paired=bool(targets) and len(sources) == 2)
        for n, source in enumerate(sources):
            x = _activation(binding, source, n, r, gathers, view, write)
            if n and not targets:
                binding.batch.indirect_input(x)
            operands[n, r] = x.tensor
    binding.writes = tuple(writes)
    binding.image = CacheGeneration(binding.worker, static, batch=batch)
    batch.callback(binding.image.close)
    return operands


def _validate_projection(inputs, sources, devices, batch, targets):
    start = inputs["start"]
    if inputs.get("ratio", 2) != 2:
        raise ValueError("C2 projection requires ratio=2")
    if type(start) is not int or not 0 <= start <= 131072 - 8 * len(sources):
        raise ValueError("invalid C2 cache range")
    if targets:
        sites = _prefixes(batch, targets, devices, 4, len(sources))
        if batch.worker.level == 3 and sites != tuple((0, r) for r in range(8)):
            raise ValueError("C2 K64 prefixes must use child zero Cores 0 through 7")
        if inputs.get("main_cache") is None or any(isinstance(source, dict) for source in sources):
            raise ValueError("C2 requires a main cache and Host or same-graph HC activations")
    if np.asarray(inputs["gamma"]).shape != (512,) or (start & 1 and np.asarray(inputs["state"]).shape != (2, 512)):
        raise ValueError("C2 projection requires gamma[512] and carry[2,512]")
    for name in ("wk", "wg"):
        if np.asarray(inputs[name]).shape != (512, 5120):
            raise ValueError("C2 projection requires [512,5120] weights")
    return start


def activations(inputs):
    sources = [inputs["norm"] if "norm" in inputs else inputs["x"]]
    if "following" in inputs:
        sources.append(inputs["following"])
    return sources


def prepare_in_graph(
    batch,
    inputs,
    *,
    device_ids=None,
    placement=None,
    members=None,
    arena_offset=None,
    targets=(),
    group_id=3,
    binding_type=Binding,
):
    """Plan every field before the outer owner initializes the shared SRAM batch."""
    if (arena_offset is None) != bool(targets):
        raise ValueError("composed C2 requires the actual eight K input receivers per batch")
    worker = batch.worker
    members = tuple(range(80)) if members is None else tuple(members)
    devices, memories, sites = deployment_sites(worker, device_ids, placement, members)
    sources = activations(inputs)
    bindings = tuple(activation(source, worker, batch) for source in sources)
    publications = tuple(src["publication"] for src in sources if isinstance(src, dict))
    if publications:
        held = ExitStack()
        batch.callback(held.close)
        for publication in dict.fromkeys(publications):
            if not publication.completion.finalized:
                raise ValueError("HC norm completion not finalized")
            publication.require(worker)
    start = _validate_projection(inputs, sources, devices, batch, targets)
    cache = inputs.get("main_cache")
    rotation = None
    pool_updates = slots = ()
    if cache is not None:
        pool = cache["pool"]
        if pool.get("memory") != "global":
            raise ValueError("C2 main pool must bind native external GM")
        rows = 4 * len(sources)
        rotation = np.asarray(inputs["main_rotation"], "<f4")
        if rotation.shape != (rows, 32, 2):
            raise ValueError("main_rotation shape")
        pool_updates = main_updates(worker, cache, devices, start // 2, rows, batch=batch)
        slots = cache_slots(cache["table"], pool["shape"][0], start // 2, rows)
    roles = _roles(sites, targets[:8], odd=start & 1, batches=len(sources))
    plans = [
        _plan_role(role, sites[i], i, bindings, odd=start & 1, main=cache is not None, targets=targets)
        for i, role in enumerate(roles)
    ]
    if targets and any(gathers for _, gathers in plans):
        raise ValueError("composed C2 requires each pending HC activation on its physical projection Core")
    frames = _frames(
        worker,
        memories,
        devices,
        sites,
        [p.size for p, _ in plans],
        batch,
        arena_offset,
        bindings,
    )
    options = dict(batches=len(sources), owners=members[:8], start=start, main=cache is not None)
    binding = binding_type(
        batch,
        devices,
        sites,
        roles,
        frames,
        {},
        options,
        (),
        (),
        (),
        bindings,
        cache,
        pool_updates,
        (),
        norm_publications=publications,
    )
    operands = _populate(binding, plans, inputs, sources, targets, rotation, slots)
    binding.arguments = arguments(binding, operands, targets, group_id)
    binding.original = binding._signature()
    binding.validate()
    return binding


# ── Execution ─────────────────────────


@dataclass
class Deployment(Binding):
    """Standalone K61 retains its output images until the producing run retires."""

    _output_run: tuple | None = field(init=False, default=None, repr=False)
    _confirmed: RunHandle | None = field(init=False, default=None, repr=False)
    _active: list = field(init=False, default_factory=list, repr=False)

    def __post_init__(self):
        self.batch.callback(self._release)

    def validate(self):
        require_disjoint(self.writes)
        super().validate()

    def launch(self, entry, *, config=None, consumers=()):
        # Replay reuses both output regions after the producer and supplied readers finish.
        if self._output_run is not None:
            self.wait(self._output_run[0])
        for consumer in consumers:
            consumer.wait()
        if self._output_run is not None and any(image.readers for image in self._output_run[1].values()):
            raise ValueError("C2 output still has readers")
        self.validate()
        require_available(self.worker)
        image = self.metadata["generation"]
        revision = self.metadata["revision"]
        if image is not None:
            if self.cache["pool"]["generation"] is not image:
                raise ValueError("compressor pool publication changed after preparation")
            image.check(self.worker, revision, self.pool_updates)
        outputs = {
            name: CacheGeneration(
                self.worker,
                (region(name, self.fields[rank, name].address, 512) for rank in range(8)),
                batch=self.batch,
            )
            for name in ("latent", "state")
        }
        if self._output_run is not None:
            for previous in self._output_run[1].values():
                if previous.pending:
                    raise ValueError("C2 generation still has a writer")
                previous.close()
        config = config or CallConfig()

        def begin():
            require_disjoint((*self.image.regions, *self.writes))
            for result in outputs.values():
                result.begin(self.worker, 0, result.regions, initial_output=True)
                self._active.append((result, 0))
            if image is not None:
                image.begin(self.worker, revision, self.pool_updates)
                self._active.append((image, revision))

        self._output_run = None
        try:
            run = self.batch.launch(entry, self.arguments, config, before_submit=begin)
        except BaseException as error:
            record_failure(self.batch, error)
            self._cleanup_failure()
            raise
        self.metadata["completion"] = run
        self._output_run = run, outputs
        return run

    def wait(self, completion, *, timeout=None):
        if (
            self._output_run is None
            or not isinstance(completion, RunHandle)
            or completion is not self._output_run[0]
            or completion is not self.metadata.get("completion")
        ):
            raise ValueError("C2 requires its actual producing completion")
        if self._confirmed is completion:
            return
        try:
            self.batch.wait(completion, timeout=timeout)
        except BaseException as error:
            record_failure(self.batch, error)
            if completion.finalized or isinstance(error, RunReclamationUnconfirmed):
                self._cleanup_failure()
            raise
        if not completion.finalized:
            raise ValueError("C2 completion has not finalized")
        self._retire(None)

    # ── Results ───────────────────────────

    def output_bindings(self):
        self._require_outputs(self.metadata.get("completion"))
        return {
            name: [(self.fields[i, field].address, 512) for i in range(8)]
            for name, field in (("c2_state", "state"), ("latent_k64", "latent"))
        }

    def output(self, field, completion):
        self._require_outputs(completion)
        return self._publication(field, completion, self.options["owners"])

    def resident_outputs(self, completion, *, latent_owners=None):
        self._require_outputs(completion)
        owners = self.options["owners"]
        labels = owners
        if latent_owners is not None:
            if not isinstance(latent_owners, (tuple, list, range)):
                raise ValueError("C2 publication requires ordered logical owners")
            labels = tuple(latent_owners)
            if len(labels) != 8 or len(set(labels)) != 8 or any(type(o) is not int or not 0 <= o < 120 for o in labels):
                raise ValueError("C2 publication requires eight ordered logical owners")
        return dict(
            latent_k64=self._publication("latent", completion, labels),
            c2_state=self._publication("state", completion, owners),
        )

    def _require_outputs(self, completion):
        self.wait(completion)
        super().validate()
        for image in self._output_run[1].values():
            image.require(self.worker, 1)

    def _publication(self, name, completion, owners):
        value = super().output(name, completion, owners=owners)
        value["publication"] = Publication(
            self, name, completion, self._output_run[1][name], owners, tuple(value["endpoints"].values())
        )
        return value

    def _retire(self, error):
        failure = error
        while self._active:
            current, revision = self._active.pop()
            try:
                current.complete(self.worker, revision=revision, error=failure)
            except BaseException as exc:
                if current.pending:
                    current.close()
                if failure is None:
                    failure = exc
                else:
                    logging.getLogger(__name__).exception("Secondary C2 retirement failure")
        if error is None and failure is not None:
            self._output_run = None
            raise failure
        if failure is None:
            self._confirmed = self._output_run[0]
            if self.cache is not None:
                self.metadata["revision"] = self.metadata["generation"].revision

    def _cleanup_failure(self):
        try:
            self.batch.close()
        except BaseException as error:
            record_failure(self.batch, error)
            logging.getLogger(__name__).exception("C2 cleanup requires Worker teardown")

    def _release(self):
        """A replacement can follow a direct RunHandle.wait without an output observation."""
        if self._active:
            if self._output_run is None:
                self._retire(RuntimeError("C2 submission did not return a handle"))
                return
            try:
                self._output_run[0].wait()
            except BaseException as error:
                self._retire(error)
            else:
                self._retire(None)
        if self._output_run is not None:
            for generation in self._output_run[1].values():
                generation.close()


# ── Private Implementation ────────────


def _sites(inputs):
    options = inputs["options"]
    start = options["index_start"]
    if options["index_ratio"] != 2 or start not in (1, 1023, 131064):
        raise ValueError("unsupported full C2 deployment")
    cores = tuple(30 * (rank % 4) + rank // 4 for rank in range(80))
    return cores, (2, 3, 4, 5 if start & 1 else 0)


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
    if offset is None:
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
    if offset is not None:
        for frame in frames:
            reserve_fixed_output(batch, memories[0].get_base_addr(coreid=frame.core), offset, frame.nbytes)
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
