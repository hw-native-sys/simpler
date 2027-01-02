# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

import hashlib
import struct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from weakref import WeakSet

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    ChipCallable,
    CoreCallable,
    DataType,
    RunPreparationRefused,
    TaskArgs,
    TaskHandle,
    TensorArgType,
    get_element_size,
)
from simpler.task_interface import DataType as T
from simpler.worker import RunHandle, RunReclamationUnconfirmed
from simpler.wse import SramBinding, SramOperand
from simpler.wse.sram_init import _require_confirmed_owner

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication import indexer_exchange
from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import allocate_frames, resident_dependencies
from ..indexer_qw import program as indexer_qw

CORES = 120
DEVICE_CORES = 120
LOGICAL_OWNERS_PER_REGION = 30
REGION_CORES = 30
PHYSICAL_CORES = 120
__all__ = ["prepare", "build", "children", "index_key_arguments", "k_children", "k_plan"]

# ── Program Build ─────────────────────


def require_available(worker):
    """An unresolved registration or unfinished device cleanup blocks reuse of this Worker."""
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed cache reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed cache registration requires Worker teardown")
    _require_confirmed_owner(worker)


def retire_registration(worker, handle):
    try:
        worker.unregister(handle)
    except BaseException as error:
        lost = getattr(worker, "_dsv41_lost_registration", [])
        lost.append((handle, type(error).__name__, str(error)))
        worker._dsv41_lost_registration = lost
        raise


def record_failure(batch, error):
    if isinstance(error, RunReclamationUnconfirmed) or getattr(batch, "_state", None) == "quarantined":
        batch.worker._dsv41_pending = (batch, error)


def resident_compression_bytes(sources, targets):
    """Across runs HC exposes a 1024-byte slice of its UINT8 frame."""
    pending = any(isinstance(src, tuple) and src and isinstance(src[0], SramOperand) for src in sources)
    return not targets and not pending and any(isinstance(src, dict) for src in sources)


def k_children(*, build_dir, fused_k=True, compiled=None):
    """Build the cache-writing K132 leaf with the caller's quantization mode."""
    compiler = Compiler("wsesim", k_postprocess="single_pe_sram", fused_k=fused_k)
    signature = [D.INOUT, D.IN, D.IN] + [D.OUT] * 9 + [D.SCALAR] * 8
    core = _kernel(compiler, "t132_k_pipeline.cpp", signature, build_dir, None)
    if compiled is not None:
        compiled[132, fused_k] = core
    return [(132, core)]


def _pipeline_signature(cache):
    outputs = [D.OUT] * 9 if cache else [D.INOUT]
    return [D.INOUT, D.IN, D.IN, *outputs] + [D.SCALAR] * 6


def children(
    platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram", fused_k=False, cache=False
):
    compiler = Compiler(platform, k_postprocess=k_postprocess, fused_k=fused_k)
    pipeline = _kernel(compiler, "t132_k_pipeline.cpp", _pipeline_signature(cache), build_dir, pto_isa_root)
    return [(132, pipeline)]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    root = Path(build_dir)
    compiler = Compiler(platform, k_postprocess=k_postprocess)
    post = _kernel(compiler, "t0_k_post.cpp", [D.IN] * 5 + [D.OUT] * 5 + [D.SCALAR], root / "post", pto_isa_root)
    pipeline = _kernel(
        compiler,
        "t132_k_pipeline.cpp",
        _pipeline_signature(False),
        root / "pipeline",
        pto_isa_root,
        alternate=_pipeline_signature(True),
    )
    exchange = indexer_exchange.build_core(platform, build_dir=root / "exchange", pto_isa_root=pto_isa_root)
    return Program(
        platform,
        root,
        Path(__file__).parent / "kernels/orchestration/orchestration.cpp",
        dict(post=post, pipeline=pipeline, exchange=exchange, producer=exchange),
    )


@dataclass(frozen=True)
class Program:
    platform: str
    build_dir: Path
    source: Path
    cores: dict

    def register(self, binding):
        require_available(binding.worker)
        binding.validate()
        root = binding.root
        directions = {TensorArgType.INOUT: D.INOUT, TensorArgType.INPUT: D.IN, TensorArgType.OUTPUT_EXISTING: D.OUT}
        signature = [directions[root.tag(i)] for i in range(root.tensor_count())] + [D.SCALAR] * root.scalar_count()
        children = [(n, self.cores["exchange"]) for n in sorted(binding.children)]
        role = "pipeline" if binding.pipeline else "post"
        core = self.cores[role]
        if binding.pipeline:
            core = core[int(bool(binding.targets and binding.writeback is None))]
        children.append((binding.kernels[role], core))
        binary = KernelCompiler(self.platform).compile_orchestration(
            "host_build_graph", str(self.source), build_dir=str(self.build_dir)
        )
        chip = ChipCallable.build(
            platform=self.platform,
            signature=signature,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=binary,
            children=children,
        )
        return Registration(binding, binding.worker.register(chip))


class Registration:
    def __init__(self, binding, handle):
        self.binding = binding
        self.handle = handle
        self.run = None
        self.retired = False
        binding._registrations.callback(self._retire_unused)

    def _retire_unused(self):
        if self.run is None and not self.retired:
            self.retired = True
            retire_registration(self.binding.worker, self.handle)

    def launch(self, binding, config, before_submit):
        if self.retired or binding is not self.binding or binding.root_signature != argument_signature(binding.root):
            raise ValueError("changed K registration")
        self.run = binding.batch.launch(self.handle, binding.root, config, before_submit=before_submit)
        return self.run

    def wait(self, run, timeout=None):
        if run is not self.run:
            raise ValueError("wrong K completion")
        self.binding.batch.wait(run, timeout=timeout)

    def retire(self, run):
        if self.retired or run is None or run is not self.run or not run.finalized:
            raise ValueError("K requires its matching completion before retirement")
        self.retired = True
        retire_registration(self.binding.worker, self.handle)


# ── Resource Planning ─────────────────


def k_plan(inputs):
    """Return the eight padded K projection shards in physical rank order."""

    options = inputs["options"]
    mode = indexer_qw.index_quant_mode(options)
    if mode != 2 and (options["index_ratio"] != 1 or options.get("fused_k", False)):
        raise ValueError("fused K requires direct post-RoPE quantization")
    projection = inputs["attention"].get("index_projection", inputs["index"]["history"][2:5])
    fields = index_key_arguments(
        projection, indexer_qw.index_transform_operand(options), rows=8 // options["index_ratio"], quant_mode=mode
    )
    if fields["wk"].shape != (128, 512) or fields["gamma"].shape != (128,):
        raise ValueError("K requires a [128,512] projection and gamma[128]")
    weights = {rank: np.ascontiguousarray(fields["wk"][:, 64 * rank : 64 * (rank + 1)]).tobytes() for rank in range(8)}
    # Only the gather owner normalizes the reduced projection.
    weights[0] += fields["gamma"].tobytes()
    if options["index_ratio"] == 1:
        # A request matrix is shared with Indexer Post on the owner. Fixed transforms belong to K weights.
        if mode == 0 and "li_hadamard_transpose" not in options:
            weights[0] += np.ascontiguousarray(fields["ht"]).tobytes()
        return weights, {rank: 83360 if rank else 101792 + 2048 * (mode == 0) for rank in range(8)}
    return weights, {rank: 74896 if rank else 83840 for rank in range(8)}


# ── Request Preparation ───────────────


def _columns(inputs):
    options, attention = inputs["options"], inputs["attention"]
    ratio = options["index_ratio"]
    rows, start = 8 // ratio, options["index_start"] // ratio
    odd = options["index_start"] & 1
    sp, cp, wk, gamma, angles, codes, scales = inputs["index"]["history"]
    if len(codes):
        indexer_qw.require_index_cache_basis(options.get("index_history_basis"), options)
    angles = np.asarray(attention.get("index_projection", (wk, gamma, angles))[2], "<f4").reshape(-1, 32, 2)[:rows]
    i, m, o = TensorArgType.INPUT, TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING

    def column(name, owners, shape, dtype, tag, payload=None):
        owners = tuple(owners)
        yield name, owners, shape, dtype, tag, payload

    if rows == 4:
        pools = (2, 3, 4, 5 if odd else 0)
        cores = tuple(30 * (r % 4) + r // 4 for r in range(8))
        # Physical core order changes the fourth pool role to the first root at 128K.
        yield from column(
            "C2.rotation", sorted(pools), (64,), T.FLOAT32, i, {c: angles[r].tobytes() for r, c in enumerate(pools)}
        )
        if odd:
            if np.shape(inputs["index"]["operands"][6]) != (2, 512):
                raise ValueError("odd C2 start requires a [2,512] carry")
            yield from column(
                "C2.carry", (2,), (2, 512), T.FLOAT32, i, np.asarray(inputs["index"]["operands"][6], "<f4").tobytes()
            )
        yield from column("C2.kg", sorted(cores[:8]), (2, 8, 512), T.FLOAT32, m)
    else:
        yield from column("C1.rotation", range(8), (64,), T.FLOAT32, i, {c: angles[c].tobytes() for c in range(8)})
    for name, component in (("sin", 1), ("cos", 0)):
        yield from column(
            f"C{ratio}." + name, (0,), (rows, 64), T.FLOAT32, i, np.repeat(angles[:, :, component], 2, axis=1).tobytes()
        )
    if rows == 4:
        yield from column("C2.records", (0,), (4, 68), T.UINT8, o)
    # K projects the complete padded input, including all trailing zero rows.
    yield from column("K.X", range(8), (16384,), T.UINT8, m, bytes(16384))
    pool = np.ascontiguousarray(attention["pool"])
    if pool.dtype != np.uint8 or pool.ndim != 2 or pool.shape[1] != 320 or len(pool) % 128:
        raise ValueError("invalid main pool")
    capacity = 128 * ((start + rows + 127) // 128)
    sp, cp, mp = _page_words(sp, capacity), _page_words(cp, capacity), _page_words(attention["table"], len(pool))
    if len(sp) != capacity // 128 or len(cp) != len(sp) or len(mp) != len(pool) // 128:
        raise ValueError("invalid cache page count")
    if len(codes) != start or codes.shape != (len(codes), 64) or scales.shape != (len(codes), 4):
        raise ValueError("K history requires 64 code bytes and 4 scale bytes per row")
    # History uses independent split and combined maps. Unwritten bytes retain the sentinel.
    sk = np.full((capacity, 64), 0xA5, "u1")
    ss = np.full((capacity, 4), 0xA5, "u1")
    packed = np.full((capacity // 8, 544), 0xA5, "u1")
    split = cache_slots(sp, capacity, 0, len(codes))
    combined = cache_slots(cp, capacity, 0, len(codes))
    sk[split], ss[split] = codes, scales
    packed[:, :512].reshape(-1, 8, 64)[combined // 8, combined % 8] = codes
    packed[:, 512:].reshape(-1, 8, 4)[combined // 8, combined % 8] = scales
    cache_slots(mp, len(pool), start, rows)
    for name, data in (("split_k", sk), ("split_s", ss), ("combined_k", packed)):
        yield from column("Cache." + name, range(8), data.shape, T.UINT8, m, data.tobytes())
    # K138 reads the same split page words at byte offsets 4*i. Combined pages remain private to K.
    yield from column("Cache.split_pages", range(8), (sp.nbytes,), T.UINT8, i, sp.tobytes())
    yield from column("Cache.combined_pages", range(8), cp.shape, T.UINT32, i, cp.tobytes())
    yield from column("Cache.main_pages", range(rows), mp.shape, T.UINT32, i, mp.tobytes())


def cache_fields(inputs):
    """Encode per-core request fields for a multi-layer owner before allocating columns."""
    return {
        name: {c: payload[c] if isinstance(payload, dict) else payload for c in cores}
        for name, cores, _, _, _, payload in _columns(inputs)
    }


def compressor_rows(address, slots, table, options):
    """Map the current eight tokens to the physical GM rows produced by C1 or C2."""
    ratio = options["index_ratio"]
    rows = cache_slots(np.asarray(table), slots, options["index_start"] // ratio, 8 // ratio)
    return tuple(region("compressor row", address + int(slot) * 320, 320) for slot in rows)


def bind_cache_fields(batch, inputs):
    """Bind one Full cache in entry order and reserve the exact writable intervals."""
    options, attention = inputs["options"], inputs["attention"]
    ratio = options["index_ratio"]
    count, start = 8 // ratio, options["index_start"] // ratio
    pool = np.ascontiguousarray(attention["pool"])
    sp, cp = (np.asarray(t, "<u4") for t in inputs["index"]["history"][:2])
    capacity = len(sp) * 128
    mp = np.asarray(attention["table"], "<u4")
    worker = batch.worker
    require_available(worker)
    device = device_id(worker)
    args = TaskArgs()
    roots = {}
    result = dict(args=args, roots=roots)
    delay = options.get("publish_delay_iters", 0)
    if type(delay) is not int or not 0 <= delay <= 16_777_216:
        raise ValueError("invalid K publication delay")
    if delay:
        # Rank 7 has no state or pool. Its K header follows the aligned C2 segment.
        offset = 91328 if ratio == 1 else (188480 + 127) & ~127
        initial = bytearray(offset + (83360 if ratio == 1 else 74896))
        initial[offset : offset + 4] = delay.to_bytes(4, "little")
        result["init"] = {7: bytes(initial)}
    i, o = TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING

    replicas = []
    for name, owners, shape, dtype, tag, payload in _columns(inputs):
        size = int(np.prod(shape)) * int(get_element_size(dtype))
        addresses, _ = allocate_frames(batch, owners, size)
        endpoints, tensors = [], []
        for core, address in zip(owners, addresses, strict=True):
            endpoint = Endpoint(address, size, 0, core, device)
            # Only the C1 row on core six lends its map to the FA reader.
            if name == "Cache.main_pages" and core == 6:
                tensor = endpoint.tensor(shapes=(size,), dtype=T.UINT8)
            else:
                tensor = endpoint.tensor(shapes=shape, dtype=dtype)
            view = batch.view(tensor, child=0, core=core, address=address)
            if tag == o:
                batch.output(view)
            else:
                data = payload[core] if isinstance(payload, dict) else payload
                (batch.input if tag == i else batch.workspace)(view, data=data)
            args.add_tensor(tensor, tag)
            endpoints.append(endpoint)
            tensors.append(tensor)
        roots[name] = tuple(tensors)
        result[name.split(".")[1]] = tuple(endpoints)
        if name.startswith("Cache."):
            replicas.extend(region(name, e.address, e.nbytes) for e in endpoints)
    if ratio == 2:
        result["records"] = result["records"][0]
    result["latent"] = tuple(e.slice(0, count * 128) for e in result["X"])
    result.update(split_table=sp, combined_table=cp, table=mp)
    # Split and packed histories have independent page permutations.
    rows = _writeback_rows(result, sp, cp, capacity, start, count)
    result["targets"] = tuple(rows)
    writes = tuple(region("K row", e.address, e.nbytes) for row in rows for e in row)
    offset = attention.get("pool_offset", options.get("compressed_pool_offset", 2147483648))
    memory = worker.device_memory()
    gm = global_region("Full main pool", (memory,), (device,), offset, pool.nbytes)
    address = memory.get_base_addr(memory="global") + offset
    result["pool"] = address.tensor(pool.shape, T.UINT8)
    updates = compressor_rows(address, len(pool), mp, options)
    owner = CacheUpdates(batch, gm, address, pool.tobytes(), updates, tuple(replicas), writes)
    result.update(
        pool_generation=owner.images[0],
        publish=owner.publish,
        begin_updates=owner.begin_updates,
        submitted=owner.submitted,
        finish_updates=owner.finish_updates,
    )
    return result


def _regions(endpoints):
    return tuple(region("K transfer", ep.address, ep.nbytes) for ep in endpoints)


def validate_latent_source(source, rows):
    if source.get("dtype") != "bf16" or source.get("cols") != 512 or source.get("rows") != rows:
        raise ValueError("K latent source must be normalized BF16 [rows,512]")
    operand = source.get("operand")
    if operand is not None:
        if (
            not isinstance(operand, SramOperand)
            or operand.address is None
            or not operand.contiguous
            or tuple(operand.tensor.shapes) != (rows, 512)
            or DataType(operand.tensor.dtype) != DataType.BFLOAT16
            or source.get("endpoint")
            != Endpoint(operand.address, operand.nbytes, operand.child, operand.core, operand.device)
            or "ready_after_task" in source
            or "row_records" in source
            or source.get("row_stride", 1024) != 1024
        ):
            raise ValueError("K requires the actual initialized BF16 latent operand")
    records = source.get("row_records")
    if records is None:
        endpoint = source.get("endpoint")
        stride = source.get("row_stride", 1024)
        if not isinstance(endpoint, Endpoint) or type(stride) is not int or stride < 1024 or stride % 2:
            raise ValueError("K latent source requires an actual aligned resident Endpoint")
        records = [
            dict(
                owner=source.get("owner"),
                endpoint=endpoint.slice(row * stride, 1024),
                ready_after_task=source.get("ready_after_task"),
            )
            for row in range(rows)
        ]
    if len(records) != rows:
        raise ValueError("one K latent source record per row required")
    result = []
    for record in records:
        endpoint = record.get("endpoint")
        owner = record.get("owner")
        ready = record.get("ready_after_task")
        if (
            type(owner) is not int
            or not 0 <= owner < 120
            or not isinstance(endpoint, Endpoint)
            or endpoint.nbytes != 1024
            or endpoint.address.base % 2
            or not (
                operand is not None or isinstance(ready, (TaskHandle, RunHandle)) or type(ready) is int and ready >= 0
            )
        ):
            raise ValueError("invalid K latent owner/Endpoint/readiness")
        result.append(dict(owner=owner, endpoint=endpoint, ready_after_task=ready))
    return result


def validate_latent_k64(worker, source, count, devices):
    """Validate each live K64 slice against the producer's full SRAM allocation."""
    if not isinstance(source, dict) or source.get("worker") is not worker or source.get("memory") != "sram":
        raise ValueError("K64 requires resident shards from this Worker")
    owners = tuple(source.get("owners", ()))
    shape = tuple(source.get("shape", ()))
    if (
        len(owners) != 8
        or len(set(owners)) != 8
        or any(type(o) is not int or not 0 <= o < count for o in owners)
        or set(source.get("endpoints", ())) != set(owners)
        or tuple(source.get("device_ids", ())) != devices
    ):
        raise ValueError("K requires eight distinct resident K64 owners")
    if len(shape) != 2 or shape[1] != 64 or not 1 <= shape[0] <= 8 or source.get("dtype") != "bf16":
        raise ValueError("K64 input must expose BF16 [rows,64] on each shard owner")
    publication = source.get("publication")
    from ..c2_compressor.program import Publication  # noqa: PLC0415

    if not isinstance(publication, Publication):
        raise ValueError("K64 requires its C2 publication")
    publication.require(worker, "latent", source)
    for owner, live in zip(owners, publication.generation.regions, strict=True):
        endpoint = source["endpoints"][owner]
        if (
            not isinstance(endpoint, Endpoint)
            or endpoint.nbytes != source.get("backing_bytes")
            or endpoint.nbytes != source.get("nbytes")
            or endpoint.nbytes < shape[0] * 128
            or live.size != shape[0] * 128
            or endpoint.address.base % 2
            or endpoint.address.base != source["addresses"][owner].base
        ):
            raise ValueError("K64 live row range exceeds the resident allocation")
    return publication.generation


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
    "gamma",
    "sine",
    "cosine",
    "ht",
    "rope",
    "output",
    "records",
)


@dataclass
class Pipeline:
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
    image: object
    generation: object
    writes: tuple
    cache: object
    start: int
    targets: tuple
    prefix: tuple
    latent_image: object
    revision: int = field(init=False)
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.worker,
            argument_signature(self.arguments),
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
            require_disjoint((*self.image.regions, *self.writes))
        if self.latent_image is not None:
            self.latent_image.require(self.worker, 1)
        if self.generation is not None:
            if index_generation(self.worker, self.cache) is not self.generation:
                raise ValueError("K writeback lost its original cache")
            self.generation.check(self.worker, self.revision, _regions(self.writeback.targets))
        for plan in (self.producer, self.delivery):
            if plan is not None:
                require_disjoint(_regions(plan.targets))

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
        return (tuple(physical_core_id(rank, placement) for rank in range(8)), (), (), ())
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
        return (tuple(range(8)), (), (), ())
    candidates = set(range(LOGICAL_OWNERS_PER_REGION))
    candidates.update(ep.core for group in sources for ep, _ in group if ep.child == 0)
    candidates.update(ep.core for ep in targets.values() if ep.child == 0)
    # Each mask covers one subset of assigned slices. A Core enters the sweep only once.
    costs = {0: (0, 0, 0, (DEVICE_CORES,) * 8)}
    for core in sorted(candidates):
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
    # Opaque communication workspace; C++ Orchestration lays out gather/broadcast buffers and tables.
    comm_data = 8 * payload if member == owner else 4 * payload
    sizes = [
        ("x", X_BYTES),
        ("header", 64),
        ("partial", 65536),
        ("lanes", 832),
        ("comm", comm_data),
    ]
    if member == owner:
        sizes.extend((("sine", rows * 256), ("cosine", rows * 256)))
        sizes.append(("rope", rows * 256))
        if inputs.get("quant_mode") != 2:
            sizes.append(("output", rows * 256))
        sizes.append(("records", rows * 68))
    elif (inputs.get("index_cache") or {}).get("split_k", {}).get("pending"):
        sizes.append(("records", rows * 68))
    sizes.append(("wk", 16384))
    if member == owner:
        sizes.append(("gamma", 256))
        if inputs.get("quant_mode") != 2:
            sizes.append(("ht", 32768))
    return tuple(sizes)


def _header(fields, rank, pages, start, rows):
    base = fields[rank, "header"].address.base
    offsets = [
        fields[rank, name].address.base - base if (rank, name) in fields and name not in ("wk", "gamma", "ht") else 0
        for name in FRAME_FIELDS
    ]
    offsets[4] = 1 + int(pages is not None)
    words = []
    for name in ("split_table", "combined_table"):
        if pages is None:
            words.extend((0, 0))
        else:
            table = pages[name]
            words.extend((int(table[start // 128]), int(table[(start + rows - 1) // 128])))
    return struct.pack("<16I", *offsets, *words, start % 128)


def _arg_list(frames, fields, cores, members, owner, rows, mode, inputs, pages, start, direct, delivery):  # noqa: PLR0913
    placement = physical_core_words(cores)
    args = TaskArgs()
    if not frames:
        for i, name in enumerate(POST_NAMES):
            args.add_tensor(fields[0, name].tensor(), TensorArgType.INPUT if i < 5 else TensorArgType.OUTPUT_EXISTING)
        scalars = (mode, *placement)
    else:
        for r, frame in enumerate(frames):
            args.add_tensor(frame.tensor(), TensorArgType.INOUT)
            args.add_tensor(
                fields[r, "x"].tensor(shapes=(128, 64), dtype=DataType.BFLOAT16),
                TensorArgType.INOUT
                if (delivery and r not in direct) or "prefix_rows" in inputs
                else TensorArgType.INPUT,
            )
            wk = fields[r, "wk"]
            size = 16384 + (256 + (32768 if mode != 2 else 0) if members[r] == owner else 0)
            args.add_tensor(wk.address.tensor((size,), DataType.UINT8), TensorArgType.INPUT)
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
            *placement,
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
        if worker._config.get("device_id", 0) != device or memory.get_base_addr(coreid=0).identity != root.identity:
            raise ValueError("K endpoint does not belong to the selected Device")
    protected = [*live_endpoints, *(r["endpoint"] for r in source_records or ()), *(external or {}).values()]
    if shards is not None:
        protected.extend(shards["endpoints"].values())
    for value in (cache or {}).values():
        if isinstance(value, dict):
            protected.extend(value.get("endpoints", {}).values())
    for ep in protected:
        if not isinstance(ep, Endpoint) or ep.device_id != devices[ep.child]:
            raise ValueError("K endpoint physical Device differs from the selected Device")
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
        receiving = tuple(k for r, k in enumerate(cores) if pipeline and r not in direct)
        x_alloc, _ = allocate_frames(batch, receiving, X_BYTES)
        local = dict(zip(receiving, x_alloc, strict=True))
        sizes = [length - plan.get("x", (0, 0))[1] for plan, length in plans]
        allocated, _ = allocate_frames(batch, cores, sizes)
    for rank, (plan, end) in enumerate(plans):
        core = cores[rank]
        x_bytes = plan.get("x", (0, 0))[1]
        if workspace_offset is None:
            base = allocated[rank]
            x = local.get(core)
        else:
            x = memories[0].get_base_addr(coreid=core) + workspace_offset
            base = x + x_bytes
            if rank in direct and direct[rank].address.base == base.base:
                base = base + X_BYTES
        if rank in direct:
            fields[rank, "x"] = direct[rank]
        if pipeline:
            frames.append(Endpoint(base, plan["wk"][0] - x_bytes, 0, core, devices[0]))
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


def _initialize_fields(batch, inputs, fields, members, owner, rows, pages, direct):  # noqa: PLR0912
    writes, prefix, immutable = [], [], []
    pending = "prefix_rows" in inputs
    supplied = any(inputs.get(key) is not None for key in ("input_bindings", "latent_source", "latent_k64"))
    start = inputs.get("start", 0)

    def view(e):
        return indexer_exchange.operand(batch, e)

    def stable(ep):
        immutable.append(region("K initial contents", ep.address, ep.nbytes))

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
            immutable.append(region("K collective state", e.address, e.nbytes))
            batch.workspace(view(e), data=0)
        else:
            writes.append(region(name, e.address, e.nbytes))
            batch.output(view(e))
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


def _delivery(batch, devices, fields, members, rows, inputs, records, direct, producer):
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
    if not moves:
        return None
    destinations = tuple(fields[i, "x"].slice(0, rows * 128) for i in range(8))
    for i, ep in enumerate(destinations):
        if i not in direct:
            batch.workspace(indexer_exchange.operand(batch, ep))
    return indexer_exchange.prepare(
        batch,
        moves,
        device_ids=devices,
        kernel=inputs.get("gather_kernel_id", 1),
        group=2,
        dtype=DataType.BFLOAT16,
        sources=(producer.transfers[0][1],) if producer else None,
        destinations=destinations,
    )


def _prepare_cache(batch, devices, cache, targets, records, kernel, frame):
    """Read each code or scale slice once per replica and write both cache layouts."""
    generation = index_generation(batch.worker, cache)
    moves = []
    for r, dest in enumerate(targets):
        for first in range(0, len(dest), 4):
            split, scale, packed, packed_scale = dest[first : first + 4]
            moves.extend(
                ((records.slice(68 * r, 64), split, packed), (records.slice(68 * r + 64, 4), scale, packed_scale))
            )
    plan = indexer_exchange.prepare(batch, moves, device_ids=devices, kernel=kernel, group=5, sources=(frame,))
    generation.check(batch.worker, generation.revision, _regions(plan.targets))
    return generation, plan


def _read_image(batch, immutable, borrowed, latent, records, producer):
    if producer is not None:
        borrowed = tuple(src for src, _ in producer.transfers)
    elif records:
        live = tuple(record["endpoint"] for record in records)
        if latent.get("operand") is None:
            borrowed = live
    for ep in borrowed:
        view = indexer_exchange.operand(batch, ep)
        batch.input(view)
        batch.indirect_input(view)
    image = CacheGeneration(batch.worker, immutable, batch=batch)
    batch.callback(image.close)
    return image


def reserve_fixed_output(batch, window, offset, size, *, allocation=None):
    worker = batch.worker
    with worker._fixed_memory_lock:
        intervals = worker._fixed_intervals(window, exclude=allocation)
        if any(offset < end and start < offset + size for start, end in intervals):
            raise ValueError("fixed output overlaps reserved SRAM")
        base = window.base + offset
        check_retained_write(worker, base, size)
        leases = worker._fixed_write_leases
        if batch not in leases:
            batch.callback(_release_output, batch)
            leases[batch] = set()
        leases[batch].add((base, base + size))


def _release_output(batch):
    with batch.worker._fixed_memory_lock:
        batch.worker._fixed_write_leases.pop(batch, None)


def _reserve_workspace(batch, ranges, memory, cores, workspace_offset):
    # Fixed fields bypass alloc_local. Both layouts need protection against
    # aliasing uploads through the actual addresses until replay is retired.
    worker = batch.worker
    with worker._fixed_memory_lock:
        workspace = CacheGeneration(worker, ranges)
        if workspace_offset is not None:
            for core in cores:
                window = memory.get_base_addr(coreid=core)
                for start, end in worker._fixed_intervals(window):
                    if workspace.overlaps(window.base + start, window.base + end):
                        raise ValueError("workspace overlaps reserved SRAM")
        workspace.reserve(batch)


def prepare_pipeline(
    batch,
    inputs,
    *,
    memories=None,
    device_ids=(0,),
    workspace_offset=None,
    live_endpoints=(),
    placement=None,
    producer=None,
    dependencies=(),
    binding_type=Pipeline,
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

    memories = tuple(memories or (worker.device_memory(),))
    if len(memories) != 1 or len(devices) != 1:
        raise ValueError("K direct binding requires one actual Device")
    protected = _protected(worker, memories, devices, live_endpoints, records, external, shards, cache)
    remap = placement_override(placement)
    cores = placement_rows(inputs, placement=remap)[0] if pipeline else (physical_core_id(0, remap),)
    if workspace_offset is not None and (
        type(workspace_offset) is not int or workspace_offset < 0 or workspace_offset % 64
    ):
        raise ValueError("K workspace_offset must be nonnegative and 64-byte aligned")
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
        region(name, e.address, e.nbytes) for (rank, name), e in fields.items() if name != "x" or rank not in direct
    )
    _reserve_workspace(batch, ranges, memories[0], cores, workspace_offset)
    writes, prefix, immutable = _initialize_fields(batch, inputs, fields, members, owner, rows, pages, direct)
    delivery = _delivery(batch, devices, fields, members, rows, inputs, records, direct, producer) if pipeline else None
    generation = writeback = None
    traffic = {}
    if cache is not None:
        output = fields[members.index(owner), "records"]
        if pages is None:
            generation, writeback = _prepare_cache(
                batch, devices, cache, targets, output, inputs.get("gather_kernel_id", 1), frames[members.index(owner)]
            )
    image = _read_image(batch, immutable, borrowed, latent, records, producer)
    args = _arg_list(frames, fields, cores, members, owner, rows, mode, inputs, pages, start, direct, delivery)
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


def _prepare_producer(batch, producer, devices):
    if not producer:
        return None
    # Reserve each landing area before exchange scratch is allocated.
    memory = batch.worker.device_memory()
    for edge in producer:
        target = edge.target
        window = memory.get_base_addr(coreid=target.core)
        # Exchange validates the original target address. Its own allocation
        # is legal, but any independent lease on those bytes still wins.
        reserve_fixed_output(
            batch, window, target.address.base - window.base, target.nbytes, allocation=target.address.identity
        )
    return indexer_exchange.prepare(
        batch,
        ((e.source, e.target) for e in producer),
        device_ids=devices,
        kernel=120,
        group=1,
        dtype=DataType.BFLOAT16,
    )


def prepare(
    worker,
    inputs,
    *,
    memories=None,
    device_ids=None,
    workspace_offset: int | None = 0x20000,
    live_endpoints=(),
    placement=None,
    producer=(),
):
    """Prepare a standalone program. External completions precede the exclusive SRAM batch."""
    require_available(worker)
    devices = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    if "prefix_rows" in inputs:
        raise ValueError("pending K prefixes require a producer in the same native graph")
    latent_generation = None
    if inputs.get("latent_k64") is not None:
        latent_generation = validate_latent_k64(
            worker, inputs["latent_k64"], inputs.get("resident_cores", 120), devices
        )
    dependencies = resident_dependencies({"latent_k64": inputs.get("latent_k64")})
    if inputs.get("latent_source") is not None:
        records = validate_latent_source(inputs["latent_source"], len(inputs["x"]))
        for handle in dict.fromkeys(
            r["ready_after_task"] for r in records if isinstance(r["ready_after_task"], RunHandle)
        ):
            handle.wait()
        if producer:
            if len(producer) != 1 or any(
                record["endpoint"] != producer[0].target.slice(i * 1024, 1024) for i, record in enumerate(records)
            ):
                raise ValueError("K producer does not write the requested latent rows")
    elif producer:
        raise ValueError("K producer requires a matching latent source")
    # The standalone root owns delivery and writeback stages in the same submission.
    with ExitStack() as handoff:
        if latent_generation is not None:
            latent_generation.retain(worker, handoff)
        batch = handoff.enter_context(SramBinding(worker))
        fixture = _prepare_producer(batch, producer, devices)
        binding = prepare_pipeline(
            batch,
            inputs,
            memories=memories,
            device_ids=devices,
            workspace_offset=workspace_offset,
            live_endpoints=live_endpoints,
            placement=placement,
            producer=fixture,
            dependencies=dependencies,
            binding_type=Binding,
        )
        kernels = dict(pipeline=inputs.get("kernel_id", 4)) if binding.pipeline else dict(post=0)
        root = TaskArgs()
        flags = 4 if binding.pipeline else 16
        for bit, stage in ((1, fixture), (2, binding.delivery), (4, binding), (8, binding.writeback)):
            if stage is not None and stage is not binding:
                kernels["exchange"] = stage.kernel
                flags |= bit
        scalars = [flags]
        for stage in (fixture, binding, binding.delivery, binding.writeback):
            if stage is None:
                continue
            args = stage.arguments if stage is binding else stage.arguments[0]
            for slot in range(args.tensor_count()):
                root.add_tensor(args.tensor(slot), args.tag(slot))
            for slot in range(args.scalar_count()):
                scalars.append(args.scalar(slot))
        for word in scalars:
            root.add_scalar(word)
        # A program may be registered after planning and never submitted.
        batch.callback(binding._registrations.close)
        batch.callback(binding._release_writeback)
        binding.root = root
        binding.root_signature = argument_signature(root)
        binding.kernels = kernels
        binding.children = {
            stage.kernel for stage in (fixture, binding.delivery, binding.writeback) if stage is not None
        }
    return binding


# ── Execution ─────────────────────────


class Binding(Pipeline):
    """Hold a pending cache update through the matching successful fence."""

    _run = None
    _revision = None

    def __post_init__(self):
        super().__post_init__()
        self._registrations = ExitStack()

    def validate(self, *, frame_owner=None):
        super().validate(frame_owner=frame_owner)
        if self.root_signature != argument_signature(self.root):
            raise ValueError("changed K registration arguments")

    def launch(self, entry, config=None):
        require_available(self.worker)
        self.validate()
        if self._run is not None:
            raise RuntimeError("K requires its last confirmed fence before replay")

        def begin():
            if self.generation is not None:
                revision = self.revision
                self.generation.begin(self.worker, revision, _regions(self.writeback.targets))
                self._revision = revision

        try:
            self._run = entry.launch(self, config, before_submit=begin)
            self._entry = entry
        except BaseException as error:
            record_failure(self.batch, error)
            if self._revision is not None:
                if isinstance(error, RunPreparationRefused):
                    self.generation.complete(self.worker, revision=self._revision, error=error)
                    self._revision = None
                else:
                    self.generation.close()
            raise
        return self._run

    def finish(self, run, timeout=None):
        if run is None or run is not self._run:
            raise ValueError("K requires the original issued RunHandle")
        try:
            self._entry.wait(run, timeout=timeout)
        except BaseException as error:
            record_failure(self.batch, error)
            if run.finalized and self.batch._reclaimed:
                self._complete_writeback(error)
            raise
        self._complete_writeback()
        self._run = None

    def _release_writeback(self):
        # A direct batch wait permits close or replacement without finish().
        # The batch has confirmed reclamation and the Run outcome is cached.
        if self._run is not None and self._revision is not None:
            try:
                self._run.wait()
            except BaseException as error:
                self._complete_writeback(error)
            else:
                self._complete_writeback()

    def _complete_writeback(self, error=None):
        with self.worker._fixed_memory_lock:
            if self._revision is not None:
                self.generation.complete(self.worker, revision=self._revision, error=error)
                self.revision = self.generation.revision
                self._revision = None


# ── Private Implementation ────────────


class Compiler(KernelCompiler):
    def __init__(self, platform, *, k_postprocess="single_pe_sram", fused_k=False):
        super().__init__(platform)
        if k_postprocess not in ("single_pe_sram", "four_pe"):
            raise ValueError("K postprocess must be single_pe_sram or four_pe")
        self.k_postprocess = k_postprocess
        self.fused_k = fused_k

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
            *(["-DDSV41_C2_FUSED_K"] if self.fused_k else []),
            *(["-DDSV41_K_SINGLE_PE_SRAM"] if self.k_postprocess == "single_pe_sram" else []),
        ]


def _kernel(compiler, name, signature, build_dir, pto_isa_root, *, alternate=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels" / "incore" / name
    binary = compiler.compile_incore(
        str(source),
        core_type="",
        build_dir=str(build_dir),
        pto_isa_root=pto_isa_root,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
    )
    core = CoreCallable.build(signature=signature, binary=binary)
    if alternate is None:
        return core
    return core, CoreCallable.build(signature=alternate, binary=binary)


def _page_words(values, slots):
    words = np.asarray(values)
    if words.dtype.kind not in "iu" or words.ndim != 1 or np.any(words < 0) or np.any(words >= slots // 128):
        raise ValueError("invalid Cache page map")
    if len(np.unique(words)) != len(words):
        raise ValueError("duplicate physical cache page")
    return words.astype("<u4")


def _writeback_rows(result, sp, cp, capacity, start, count):
    # Each combined block stores eight code rows followed by eight scale rows.
    rows = []
    for a, b in zip(cache_slots(sp, capacity, start, count), cache_slots(cp, capacity, start, count), strict=True):
        block, pos = divmod(int(b), 8)
        rows.append(
            tuple(
                result[name][r].slice(offset, width)
                for r in range(8)
                for name, offset, width in (
                    ("split_k", int(a) * 64, 64),
                    ("split_s", int(a) * 4, 4),
                    ("combined_k", block * 544 + pos * 64, 64),
                    ("combined_k", block * 544 + 512 + pos * 4, 4),
                )
            )
        )
    return rows


def physical_core_id(owner, core_ids=None):
    if type(owner) is not int or not 0 <= owner < CORES:
        raise ValueError(f"logical owner outside [0, {CORES - 1}]")
    if core_ids is not None:
        return core_ids[owner]
    region, local = divmod(owner, LOGICAL_OWNERS_PER_REGION)
    return REGION_CORES * region + local


def device_id(worker, selected=None):
    """Validate the single Device selected by the L2 Worker."""
    if worker.level != 2:
        raise ValueError("DSv4.1 deployment requires an L2 Worker")
    if isinstance(selected, (tuple, list)):
        if len(selected) != 1:
            raise ValueError("DSv4.1 accepts exactly one Device")
        selected = selected[0]
    actual = worker._config.get("device_id", 0)
    if selected is not None and int(selected) != actual:
        raise ValueError("DSv4.1 placement must use the L2 Worker's executing Device")
    return actual


def placement_override(core_ids):
    """Validate optional physical Core IDs in logical owner order."""
    if core_ids is None:
        return None
    cores = tuple(core_ids)
    if (
        len(cores) != CORES
        or any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in cores)
        or len(set(cores)) != CORES
    ):
        raise ValueError(f"placement requires {CORES} distinct physical Core IDs in [0, {DEVICE_CORES - 1}]")
    return cores


def encode_bf16(values):
    values = np.asarray(values)
    if values.dtype.kind == "u" and values.dtype.itemsize == 2:
        return values.astype("<u2", copy=False).tobytes()
    return bf16_bytes(values)


def bf16_bytes(values):
    """Pack logical floats as little-endian, nearest-even BF16, preserving Inf/NaN."""
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    special = (bits & 0x7F800000) == 0x7F800000
    return np.where(special, bits >> 16, rounded).astype("<u2").tobytes()


def physical_core_words(cores, *, capacity=None, distinct=True):
    """Pack eight physical Core IDs into each scalar for direct Chip calls."""
    values = tuple(cores)
    if capacity is not None and len(values) > capacity:
        raise ValueError("physical Core list exceeds its logical capacity")
    if any(type(core) is not int or not 0 <= core < PHYSICAL_CORES for core in values):
        raise ValueError(f"physical Core IDs must be distinct values in [0, {PHYSICAL_CORES - 1}]")
    if distinct and len(set(values)) != len(values):
        raise ValueError("physical Core IDs must be distinct")
    if capacity is None:
        capacity = len(values)
    data = bytes(values) + bytes(capacity - len(values))
    return tuple(int.from_bytes(data[start : start + 8], "little") for start in range(0, capacity, 8))


@dataclass(frozen=True)
class Region:
    """One contiguous physical range, with every valid home address in this Worker."""

    name: str
    starts: tuple
    size: int

    def __post_init__(self):
        if (
            not self.name
            or not self.starts
            or self.size <= 0
            or any(first < 0 or first > (1 << 64) - self.size for first in self.starts)
        ):
            raise ValueError("fixed region needs a bounded positive extent")


def region(name, address, size):
    if size > address.nbytes:
        raise ValueError(f"{name} exceeds its original fixed backing")
    return Region(name, (address.base,), size)


def global_region(name, memories, devices, offset, size):
    """Normalize a domain-relative offset against the participating home mappings."""
    if len(memories) != 1 or len(devices) != 1:
        raise ValueError("DSv4.1 fixed GM regions require one Device")
    starts = []
    for memory, device in zip(memories, devices, strict=True):
        if memory._worker._config.get("device_id", 0) != device:
            raise ValueError("pool physical Device differs from the selected Device")
        home = memory.get_base_addr(memory="global")
        if type(offset) is not int or offset < 0 or offset > home.nbytes - size:
            raise ValueError(f"{name} exceeds a selected home GM window")
        starts.append(home.base + offset)
    return Region(name, tuple(dict.fromkeys(starts)), size)


def argument_signature(args):
    """Freeze the actual task operands and scalar order at plan construction."""
    return (
        tuple((args.tag(i), args.transfer(i), args.tensor(i)) for i in range(args.tensor_count())),
        tuple(args.scalar(i) for i in range(args.scalar_count())),
    )


def require_disjoint(regions):
    spans = sorted((addr, addr + r.size, r.name) for r in regions for addr in r.starts)
    for (_, end, left), (start, _, right) in zip(spans, spans[1:]):
        if start < end:
            raise ValueError(f"{left} overlaps {right}")


class CacheGeneration:
    """The owner keeps a generation with the actual cache and hands it to each reader."""

    def __init__(self, worker, regions, *, batch=None):
        self.worker = worker
        self.regions = tuple(regions)
        require_disjoint(self.regions)
        self.batch = batch
        self.pending = False
        self.revision = 0
        self.readers = 0
        self.authorized = None
        self.closed = False
        self.retiring = False
        self.producer = None

    def require(self, worker, revision, *, batch=None):
        if worker is not self.worker or revision != self.revision or self.pending or self.closed:
            raise ValueError("unavailable cache generation")
        if batch is not None and self.batch is not None and self.batch is not batch:
            raise ValueError("cache belongs to a different batch")

    def overlaps(self, start, end):
        return any(start < a + r.size and a < end for r in self.regions for a in r.starts)

    def reserve(self, batch):
        """Reserve the entire publication before any deferred SRAM or GM copy."""
        worker = self.worker
        with worker._fixed_memory_lock:
            if batch.worker is not worker or self in _generations(worker):
                raise ValueError("cache reservation requires its original batch")
            require_available(worker)
            self.require(worker, 0, batch=batch)
            spans = _spans(self.regions)
            for start, end in spans:
                check_retained_write(worker, start, end - start)
            batch.callback(self.close)
            worker._fixed_write_leases[self] = spans
            self.batch = batch
            _generations(worker).add(self)
        return self

    def retain(self, worker, stack):
        with worker._fixed_memory_lock:
            self.require(worker, self.revision)
            require_available(worker)
            # An idle image may still be readable after a staging failure. Do not
            # lend it to a new reader while the replacement owns any of its bytes.
            # A composite entry can read its own prepared fields. A live
            # upload or device update still excludes readers in that batch.
            if any(self.overlaps(*span) for span in _pending_writes(worker, self, reader=True)):
                raise ValueError("cache generation has a pending writer")
            if any(
                other is not self
                and other.batch is not None
                and other.batch is not self.batch
                and any(self.overlaps(*span) for span in _spans(other.regions))
                for other in _generations(worker)
            ):
                raise ValueError("cache generation overlaps a prepared writer")
            stack.callback(self._release)
            self.readers += 1
            _generations(worker).add(self)

    def _release(self):
        with self.worker._fixed_memory_lock:
            self.readers -= 1
            if not self.readers and self.retiring:
                self.close()

    def close(self):
        with self.worker._fixed_memory_lock:
            # A completed producer can retire while a consumer still borrows its bytes.
            self.retiring = True
            if not self.closed and not self.readers and not self.pending:
                self.closed = True
                _generations(self.worker).discard(self)
                self.worker._fixed_write_leases.pop(self, None)
                self.worker._release_fixed_inputs(self)

    def check(self, worker, revision, writes):
        self.require(worker, revision)
        if self.readers:
            raise ValueError("cache generation has active readers")
        writes = tuple(writes)
        require_disjoint(writes)
        if self.authorized is not None and self.authorized != writes:
            raise ValueError("changed cache replay targets")
        for target in writes:
            if not any(
                len(region.starts) == len(target.starts)
                and len({a - b for a, b in zip(target.starts, region.starts, strict=True)}) == 1
                and 0 <= target.starts[0] - region.starts[0] <= region.size - target.size
                for region in self.regions
            ):
                raise ValueError("inconsistent cache home mapping")
            for address in target.starts:
                check_retained_write(worker, address, target.size, producer=self.producer, owner=self)
                if not any(
                    start <= address and address + target.size <= start + r.size
                    for r in self.regions
                    for start in r.starts
                ):
                    raise ValueError("write outside cache generation")

    def begin(self, worker, revision, writes, *, initial_output=False):
        with worker._fixed_memory_lock:
            writes = tuple(writes)
            self.check(worker, revision, writes)
            require_available(worker)
            spans = _spans(writes)
            for start, end in spans:
                _invalidate(worker, start, end, self)
            # A device update borrows the rows until its fence. Root replicas
            # keep the longer reservation made by the owning batch.
            if initial_output:
                # A borrowed C2 output can outlive its producer's enclosing frame.
                # Keep just the live prefixes until the last reader releases them.
                self._reserved = spans
                worker._fixed_write_leases[self] = spans
            else:
                self._reserved = worker._fixed_write_leases.get(self, ())
                worker._fixed_write_leases[self] = self._reserved + spans
                self.authorized = writes
            self.pending = True
            _generations(worker).add(self)

    def complete(self, worker, *, revision, error=None):
        with self.worker._fixed_memory_lock:
            if not self.pending or worker is not self.worker or revision != self.revision:
                raise ValueError("unexpected cache completion")
            self.pending = False
            if self._reserved:
                worker._fixed_write_leases[self] = self._reserved
            else:
                worker._fixed_write_leases.pop(self, None)
            if error is None:
                self.revision += 1
            if error is not None or self.retiring:
                self.close()


def _generations(worker):
    # The cache handle (or a batch callback) owns the lifetime, never the Worker.
    if "_cache_generations" not in vars(worker):
        worker._cache_generations = WeakSet()
    return worker._cache_generations


def _spans(regions):
    return tuple((start, start + r.size) for r in regions for start in r.starts)


def _pending_writes(worker, owner, *, reader=False):
    for writer, spans in worker._fixed_write_leases.items():
        # A batch owns its fixed output storage. Its own published C2
        # fields can use that storage, while other batches remain excluded.
        if writer is owner or (owner is not None and writer is owner.batch):
            continue
        if (
            reader
            and owner.batch is not None
            and isinstance(writer, CacheGeneration)
            and writer.batch is owner.batch
            and not writer.pending
        ):
            continue
        yield from spans


def _check_inputs(worker, start, end):
    # Cache-owned leases keep the allocator out. They are replaceable only
    # via the generation checks below. Independent inputs always win.
    ranges = worker._bound_input_ranges
    for owner, leases in vars(worker).get("_fixed_input_leases", {}).items():
        if not isinstance(owner, CacheGeneration):
            ranges = ranges.union(leases)
    if not ranges:
        return
    windows = {window.identity: window.base for window in worker._fixed_windows.values()}
    for identity, offset, size in ranges:
        if identity in windows:
            base = windows[identity] + offset
            if start < base + size and base < end:
                raise ValueError("cache overlaps borrowed SRAM or GM input")


def check_retained_write(worker, start, size, *, producer=None, owner=None):
    """Check actual bytes, including borrowed root windows and cross-operator aliases."""
    end = start + size
    with worker._fixed_memory_lock:
        _check_inputs(worker, start, end)
        held = vars(worker).get("_c2_resident")
        if producer is not None:
            if held is not producer or not any(low <= start and end <= high for low, high in held.spans):
                raise ValueError("invalid C2 producer upload")
        elif held is not None and any(start < high and low < end for low, high in held.spans):
            raise ValueError("write overlaps retained C2 storage")
        if any(start < b and a < end for a, b in _pending_writes(worker, owner)):
            raise ValueError("cache overlaps pending publication")
        for generation in _generations(worker):
            if generation is not owner and generation.overlaps(start, end):
                if generation.readers:
                    raise ValueError("overlap with cache generation with active readers")
                if generation.pending or generation.batch is not None:
                    raise ValueError("cache overlaps retained reader or pending publication")


def _invalidate(worker, start, end, owner):
    for image in tuple(_generations(worker)):
        if image is not owner and image.overlaps(start, end):
            image.close()


def _reserve_replicas(worker, copies, owner):
    """Pin every direct replica against deferred writes, including suballocations."""
    for address, payload, _ in copies:
        if address.identity not in worker._fixed_allocations:
            start, end = address.base, address.base + len(payload)
            for allocation, _, _, size in worker._fixed_allocations.values():
                if start < allocation.base + size and allocation.base < end:
                    raise ValueError("cache overlaps allocated SRAM")
        tensor = address.tensor((len(payload),), DataType.UINT8)
        worker._bind_fixed_input(0, tensor, (len(payload),), DataType.UINT8, (1,), owner=owner)


@contextmanager
def cache_uploads(worker, regions, *, producer=None, owner=None):
    """Reserve the entire group under one lock. Never hold the lock across a copy."""
    require_disjoint(regions)
    spans = frozenset(_spans(regions))
    with worker._fixed_memory_lock:
        require_available(worker)
        if owner is not None:
            owner.require(worker, owner.revision)
            if (
                owner not in _generations(worker)
                or owner.batch is None
                or owner.readers
                or not spans.issubset(worker._fixed_write_leases.get(owner, ()))
            ):
                raise ValueError("invalid cache upload owner")
        for start, end in spans:
            check_retained_write(worker, start, end - start, producer=producer, owner=owner)

        _require_confirmed_owner(worker, writes=spans)

        def copy(address, payload):
            if (address.base, address.base + len(payload)) not in spans:
                raise ValueError("copy outside reserved cache targets")
            _copy(worker, address, payload, owner=owner)

        worker._fixed_write_leases[copy] = spans
    try:
        yield copy
        if owner is not None:
            # The batch still owns the contents. Only the uploaded GM ranges
            # become bindable as inputs before the device row update.
            with worker._fixed_memory_lock:
                held = worker._fixed_write_leases.pop(owner, ())
                remaining = tuple(span for span in held if span not in spans)
                if remaining:
                    worker._fixed_write_leases[owner] = remaining
    finally:
        with worker._fixed_memory_lock:
            worker._fixed_write_leases.pop(copy, None)
            spans = ()


def upload(worker, address, payload, *, permit=None, producer=None, owner=None):
    target = region("cache upload", address, len(payload))
    if producer is not None and (address.base, address.base + len(payload)) not in producer.spans:
        raise ValueError("invalid C2 producer upload")
    if permit is not None:
        permit.expect((target,))
    with cache_uploads(worker, (target,), producer=producer, owner=owner) as copy:
        copy(address, payload)


def _copy(worker, address, payload, *, owner=None):
    """Stage and copy one destination inside an active cache_uploads group."""
    host = worker.create_buffer(len(payload))
    try:
        host.host_view()[:] = payload
        with worker._fixed_memory_lock:
            require_available(worker)
            start, end = address.base, address.base + len(payload)
            if owner is not None:
                owner.require(worker, 0)
            _check_inputs(worker, start, end)
            # Even a failed copy can have changed bytes. Staging alone cannot.
            _invalidate(worker, start, end, owner)
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


class CacheUpdates:
    """Main rows and all K replicas advance together after the final consumer's fence."""

    def __init__(self, batch, gm, address, data, rows, replicas, targets):
        self.worker = batch.worker
        require_disjoint((gm, *replicas))
        self.payload = address, data
        self.rows = rows, targets
        self.images = (CacheGeneration(self.worker, (gm,)), CacheGeneration(self.worker, replicas))
        self.run = None
        self.phase = "planned"
        self.closed = False
        batch.callback(self.close)
        self._check()
        with self.worker._fixed_memory_lock:
            for image in self.images:
                image.reserve(batch)

    def _check(self):
        for image, writes in zip(self.images, self.rows, strict=True):
            image.check(self.worker, image.revision, writes)

    def close(self):
        self.closed = True
        if self.phase not in ("updating", "submitted", "quarantined"):
            for image in self.images:
                image.close()

    def publish(self, *, producer=None):
        if self.phase != "planned" or self.closed:
            raise ValueError("cache initialization requires its original batch")
        self.phase = "initializing"
        upload(self.worker, *self.payload, producer=producer, owner=self.images[0])
        self.images[0].producer = producer
        self.payload = None
        self.phase = "ready"

    def begin_updates(self):
        if self.closed or self.phase not in ("ready", "complete"):
            raise ValueError("cache requires an initialized and idle batch")
        with self.worker._fixed_memory_lock:
            self._check()
            self.phase = "updating"
            for image, writes in zip(self.images, self.rows, strict=True):
                image.begin(self.worker, image.revision, writes)

    def submitted(self, run):
        if self.phase != "updating" or not isinstance(run, RunHandle) or run is self.run or run.finalized:
            raise ValueError("cache requires the current submission")
        self.run = run
        self.phase = "submitted"

    def finish_updates(self, run, error=None, *, confirmed=True):
        if not confirmed or isinstance(error, RunReclamationUnconfirmed):
            self.worker._dsv41_pending = (self, run)
            self.phase = "quarantined"
            return
        if self.phase not in ("updating", "submitted") or (self.phase == "submitted" and run is not self.run):
            raise ValueError("cache submission mismatch")
        if error is None and (self.phase != "submitted" or not run.finalized):
            raise ValueError("cache publication requires the matching final wait")
        self.phase = "aborted"
        for image in self.images:
            image.complete(self.worker, revision=image.revision, error=error)
        if error is None:
            self.phase = "complete"
        if self.closed:
            self.close()


PAGE_ROWS = 128
INDEX_LAYOUTS = {
    "split_k": (("position", "byte"), 64),
    "split_s": (("position", "byte"), 4),
    "combined_k": (("group", "byte"), 544),
}


def _page_table(table, slots):
    table = np.asarray(table)
    if (
        table.ndim != 1
        or not table.size
        or table.dtype.kind not in "iu"
        or np.any(table < 0)
        or np.any(table >= (slots + PAGE_ROWS - 1) // PAGE_ROWS)
    ):
        raise ValueError("invalid cache page table for the target capacity")
    return table.astype("<u4", copy=True)


def cache_slots(table, slots, start, rows):
    """Validate the logical range and return the mapped physical slots."""
    if type(start) is not int or rows < 0 or not 0 <= start <= 131072 - rows:
        raise ValueError("cache range must fit in the 128K context")
    pos = np.arange(start, start + rows, dtype="int64")
    pages = pos // PAGE_ROWS
    if len(pages) and pages[-1] >= len(table):
        raise ValueError("cache page table is too short for this batch")
    mapped = PAGE_ROWS * table[pages].astype("int64") + pos % PAGE_ROWS
    if np.any(mapped < 0) or np.any(mapped >= slots):
        raise ValueError("cache batch exceeds the target capacity")
    return mapped


@dataclass(frozen=True)
class ReplicaImage:
    """The successful publisher owns the ordered image, including any subsequent K writes."""

    worker: object
    devices: tuple
    endpoints: tuple
    shape: tuple
    dtype: str
    content: bytes
    batch: object
    generation: CacheGeneration | None
    name: str

    def verify(self, worker, devices, binding, *, words=None, batch=None):
        if self.worker is not worker or self.devices != tuple(devices):
            raise ValueError("cache replica belongs to another Worker or mapping")
        if self.generation is None or (self.batch is not None and self.batch is not batch):
            raise ValueError("cache initialization belongs to a different batch")
        self.generation.require(worker, self.generation.revision, batch=batch)
        ranks = tuple(rank for rank, _ in self.endpoints)
        if (
            binding["worker"] is not worker
            or tuple(binding["device_ids"]) != self.devices
            or tuple(binding["owners"]) != ranks
            or any(
                set(binding[name]) != set(ranks) for name in ("owner_placement", "endpoints", "tensors", "addresses")
            )
        ):
            raise ValueError("cache replica ownership changed")
        if tuple(binding["shape"]) != self.shape or binding["dtype"] != self.dtype:
            raise ValueError("cache replica representation changed")
        if words is not None and (self.dtype != "u32" or self.content != np.asarray(words, "<u4").tobytes()):
            raise ValueError("cache page table differs from the initialized replica")
        dtype = DataType.UINT32 if self.dtype == "u32" else DataType.UINT8
        for rank, original in self.endpoints:
            endpoint = binding["endpoints"][rank]
            if (
                endpoint is not original
                or (endpoint.child, endpoint.core, endpoint.device_id, endpoint.nbytes)
                != (original.child, original.core, original.device_id, original.nbytes)
                or endpoint.address.identity != original.address.identity
                or endpoint.address.base != original.address.base
                or binding["owner_placement"][rank] != (endpoint.child, endpoint.core)
                or binding["addresses"][rank].identity != endpoint.address.identity
                or binding["addresses"][rank].base != endpoint.address.base
                or binding["tensors"][rank] != original.tensor(shapes=self.shape, dtype=dtype)
            ):
                raise ValueError("cache replica lost its producer allocation")


def initialize_cache(worker, copies, *, batch, permit, pool=None):
    """Validate every owner before recording any writes, including delayed GM."""
    ranges = [region("cache", address, len(data)) for address, data, _ in copies]
    all_targets = ranges if pool is None else [pool[0], *ranges]
    generation = CacheGeneration(worker, all_targets, batch=batch)
    if permit is not None:
        permit.expect(all_targets)
    if batch is not None:
        generation.reserve(batch)
        for _, data, view in copies:
            batch.input(view, data=data)
        return generation
    try:
        with worker._fixed_memory_lock:
            require_available(worker)
            _reserve_replicas(worker, copies, generation)
        with cache_uploads(worker, all_targets) as copy:
            if pool is not None:
                copy(pool[1], pool[2])
            for address, data, _ in copies:
                copy(address, data)
            with worker._fixed_memory_lock:
                require_available(worker)
                _generations(worker).add(generation)
    except BaseException:
        generation.close()
        raise
    return generation


def _cache_memories(worker, device_ids):
    if len(device_ids) != 1:
        raise ValueError("C1 cache requires one Device")
    return (worker.device_memory(),)


def _cache_placement(memories, device_ids, owners, placement):
    if placement is None:
        placement = {owner: (0, physical_core_id(owner)) for owner in owners}
    if set(placement) != set(owners) or len(set(placement.values())) != len(owners):
        raise ValueError("cache owner placement must name each logical owner's actual child and Core")
    for child, core in placement.values():
        if child != 0:
            raise ValueError("cache owner placement must use the single Device")
        memories[child].get_base_addr(coreid=core)
    return placement


def _resident(worker, memories, device_ids, owners, offset, name, data, *, copies, owner_placement=None, batch=None):
    """Bind an ordinary native SRAM Tensor at each explicitly selected owner."""

    values = np.ascontiguousarray(data)
    dtype = "u32" if values.dtype == np.dtype("<u4") else "u8"
    native = DataType.UINT32 if dtype == "u32" else DataType.UINT8
    placement = _cache_placement(memories, device_ids, owners, owner_placement)
    if isinstance(offset, dict):
        addresses = {owner: offset[owner] for owner in owners}
    else:
        addresses = {
            owner: memories[placement[owner][0]].get_base_addr(coreid=placement[owner][1]) + offset for owner in owners
        }
    payload = values.tobytes()
    pending = {}
    for rank, address in addresses.items():
        view = None
        if batch is not None:
            child, core = placement[rank]
            view = batch.view(address.tensor(values.shape, native), child=child, core=core, address=address)
            pending[rank] = view
        copies.append((address, payload, view))
    result = dict(
        worker=worker,
        device_ids=tuple(device_ids),
        owners=tuple(owners),
        owner_placement=dict(placement),
        axes=INDEX_LAYOUTS[name][0] if name in INDEX_LAYOUTS else ("page",),
        memory="sram",
        shape=values.shape,
        dtype=dtype,
        addresses=addresses,
        nbytes=values.nbytes,
        endpoints={
            owner: Endpoint(address, values.nbytes, *placement[owner], int(device_ids[placement[owner][0]]))
            for owner, address in addresses.items()
        },
        tensors={owner: address.tensor(shapes=values.shape, dtype=native) for owner, address in addresses.items()},
        pending=pending,
    )
    result["image"] = ReplicaImage(
        worker,
        tuple(device_ids),
        tuple(result["endpoints"].items()),
        values.shape,
        dtype,
        payload if dtype == "u32" else hashlib.sha256(payload).digest(),
        batch,
        None,
        name,
    )
    return result


@dataclass(frozen=True)
class MainInitialization:
    worker: object
    batch: object
    copies: tuple
    result: dict
    pool: tuple


def bind_main_cache(
    worker,
    pool,
    table,
    *,
    owners,
    offset,
    page_offset,
    device_ids=(0,),
    owner_placement=None,
    batch=None,
    permit=None,
):
    plan = plan_main_cache(
        worker,
        pool,
        table,
        owners=owners,
        offset=offset,
        page_offset=page_offset,
        device_ids=device_ids,
        owner_placement=owner_placement,
        batch=batch,
    )
    current = initialize_cache(worker, plan.copies, batch=batch, permit=permit, pool=plan.pool)
    pages = plan.result["pages"]
    pages["image"] = replace(pages["image"], generation=current)
    plan.result["pool"]["generation"] = current
    return plan.result


def plan_main_cache(
    worker,
    pool,
    table,
    *,
    owners,
    offset,
    page_offset,
    device_ids=(0,),
    owner_placement=None,
    batch=None,
):
    owners = tuple(owners)
    pool = np.asarray(pool)
    if pool.dtype != np.dtype("u1") or pool.ndim != 2 or pool.shape[1] != 320:
        raise ValueError("main pool must contain 320-byte records")
    table = _page_table(table, pool.shape[0])
    memories = _cache_memories(worker, device_ids)

    placement = _cache_placement(memories, device_ids, owners, owner_placement)
    addresses = {owner: memories[placement[owner][0]].get_base_addr(memory="global") + offset for owner in owners}
    if not addresses:
        raise ValueError("main cache requires at least one consumer owner")
    home_windows = tuple(memory.get_base_addr(memory="global") for memory in memories)
    if any(offset < 0 or offset > window.nbytes or pool.nbytes > window.nbytes - offset for window in home_windows):
        raise ValueError("main cache payload exceeds a selected home GM window")
    home_tensors = tuple((window + offset).tensor(shapes=pool.shape, dtype=DataType.UINT8) for window in home_windows)
    # One payload with one canonical view per participating child.
    main_range = global_region("main pool", memories, device_ids, offset, pool.nbytes)
    for start in main_range.starts:
        check_retained_write(worker, start, pool.nbytes)
    binding = dict(
        worker=worker,
        device_ids=tuple(device_ids),
        owners=tuple(owners),
        owner_placement=dict(placement),
        axes=("slot", "byte"),
        shape=pool.shape,
        dtype="u8",
        memory="global",
        home_tensors=home_tensors,
        global_offset=offset,
        addresses=addresses,
        nbytes=pool.nbytes,
        tensors={
            owner: address.tensor(shapes=pool.shape, dtype=DataType.UINT8) for owner, address in addresses.items()
        },
    )
    copies = []
    pages = _resident(
        worker,
        memories,
        device_ids,
        owners,
        page_offset,
        "pages",
        table,
        copies=copies,
        owner_placement=placement,
        batch=batch,
    )
    payload = None if batch is not None else np.ascontiguousarray(pool).tobytes()
    return MainInitialization(
        worker,
        batch,
        tuple(copies),
        dict(pool=binding, pages=pages, table=table),
        (main_range, next(iter(addresses.values())), payload),
    )


def main_updates(worker, cache, devices, start, rows, *, batch=None):
    """Resolve the same GM views and page slots used by the compressor."""
    pool = cache["pool"]
    if pool["worker"] is not worker or tuple(pool["device_ids"]) != tuple(devices):
        raise ValueError("main pool belongs to another Worker or Device order")
    homes = [m.get_base_addr(memory="global") for m in _cache_memories(worker, devices)]
    offset = pool["global_offset"]
    shape = pool["shape"]
    views = tuple((h + offset).tensor(shapes=shape, dtype=DataType.UINT8) for h in homes)
    if views != tuple(pool["home_tensors"]) or tuple(shape) != (pool["nbytes"] // 320, 320):
        raise ValueError("compressor requires the original main pool")
    for owner in pool["owners"]:
        home = homes[pool["owner_placement"][owner][0]]
        addr = pool["addresses"][owner]
        if addr.identity != home.identity or addr.base != home.base + offset:
            raise ValueError("compressor main pointer differs from the bound pool")
    pages = cache["pages"]
    pages["image"].verify(worker, devices, pages, words=cache["table"], batch=batch)
    if pages["image"].name != "pages" or pool["generation"] is not pages["image"].generation:
        raise ValueError("main pool and pages require the same initialization")
    slots = cache_slots(cache["table"], shape[0], start, rows)
    bases = tuple(dict.fromkeys(h.base + offset for h in homes))
    updates = tuple(Region("compressor row", tuple(a + 320 * int(p) for a in bases), 320) for p in slots)
    for first, end in _spans(updates):
        check_retained_write(worker, first, end - first, owner=pool["generation"])
    return updates


@dataclass(frozen=True)
class IndexInitialization:
    worker: object
    batch: object
    copies: tuple
    result: dict

    def initialize(self, *, permit=None):
        current = initialize_cache(self.worker, self.copies, batch=self.batch, permit=permit)
        for name in (*INDEX_LAYOUTS, "split_pages", "combined_pages"):
            field = self.result[name]
            field["image"] = replace(field["image"], generation=current)
        return self.result


def index_generation(worker, cache, *, batch=None):
    """Verify the ordered targets and both page images before an in-place K update."""
    generation = cache["split_k"]["image"].generation
    for name in (*INDEX_LAYOUTS, "split_pages", "combined_pages"):
        binding = cache[name]
        image = binding["image"]
        words = cache[name.replace("_pages", "_table")] if name.endswith("_pages") else None
        image.verify(worker, binding["device_ids"], binding, words=words, batch=batch)
        if image.name != name or image.generation is not generation:
            raise ValueError("mixed index cache generations")
    return generation


def bind_index_cache(
    worker,
    split_table,
    combined_table,
    *,
    owners,
    offsets,
    history=None,
    initial=None,
    batch=None,
    device_ids=(0,),
    owner_placement=None,
):
    """Bind independent fixed cache replicas in one initialization."""
    return plan_index_cache(
        worker,
        split_table,
        combined_table,
        owners=owners,
        offsets=offsets,
        history=history,
        initial=initial,
        batch=batch,
        device_ids=device_ids,
        owner_placement=owner_placement,
    ).initialize()


def plan_index_cache(
    worker,
    split_table,
    combined_table,
    *,
    owners,
    offsets,
    history=None,
    initial=None,
    batch=None,
    device_ids=(0,),
    owner_placement=None,
):
    """Validate all index layouts before the layer uploads the companion pool."""
    owners = tuple(owners)
    copies = []
    if initial is None:
        split_rows = PAGE_ROWS * np.asarray(split_table).size
        combined_rows = PAGE_ROWS * np.asarray(combined_table).size
    else:
        split_rows = np.asarray(initial["split_k"]).shape[0]
        combined_rows = 8 * np.asarray(initial["combined_k"]).shape[0]
    split_table = _page_table(split_table, split_rows)
    combined_table = _page_table(combined_table, combined_rows)
    shapes = {"split_k": (split_rows, 64), "split_s": (split_rows, 4), "combined_k": (combined_rows // 8, 544)}
    if initial is None:
        keys, scales = history
        if keys.shape != (len(keys), 64) or scales.shape != (len(keys), 4):
            raise ValueError("index history requires 64 code bytes and 4 scale bytes per row")
        split = cache_slots(split_table, split_rows, 0, len(keys))
        combined = cache_slots(combined_table, combined_rows, 0, len(keys))
        initial = {name: np.full(shape, 0xA5, "u1") for name, shape in shapes.items()}
        initial["split_k"][split] = keys
        initial["split_s"][split] = scales
        packed = initial["combined_k"]
        packed[:, :512].reshape(-1, 8, 64)[combined // 8, combined % 8] = keys
        packed[:, 512:].reshape(-1, 8, 4)[combined // 8, combined % 8] = scales
    memories = _cache_memories(worker, device_ids)
    result = dict(split_table=split_table, combined_table=combined_table)
    for name in INDEX_LAYOUTS:
        data = np.asarray(initial[name])
        if data.shape != shapes[name] or data.dtype != np.dtype("u1"):
            raise ValueError(f"invalid index cache layout {name}")
        result[name] = _resident(
            worker,
            memories,
            device_ids,
            owners,
            offsets[name],
            name,
            data,
            owner_placement=owner_placement,
            copies=copies,
            batch=batch,
        )
    for name, table in (("split_pages", split_table), ("combined_pages", combined_table)):
        result[name] = _resident(
            worker,
            memories,
            device_ids,
            owners,
            offsets[name],
            name,
            table,
            owner_placement=owner_placement,
            copies=copies,
            batch=batch,
        )
    return IndexInitialization(worker, batch, tuple(copies), result)


def claim_cache(batch, main, index):
    """Expose pending cache views only within the planning transaction."""
    for cache, fields in ((main, ("pages",)), (index, (*INDEX_LAYOUTS, "split_pages", "combined_pages"))):
        image = CacheGeneration(batch.worker, _cache_regions(cache, fields), batch=batch)
        for name in fields:
            f = cache[name]
            f["image"] = replace(f["image"], generation=image)
        if "pool" in cache:
            cache["pool"]["generation"] = image


def _cache_regions(cache, fields):
    return tuple(region(name, e.address, e.nbytes) for name in fields for e in cache[name]["endpoints"].values())


def initial_segments(plan, targets=()):
    """Partition each initial image into immutable bytes and the exact first writes of the projection."""
    cuts = {}
    for row in targets:
        for e in row:
            cuts.setdefault((e.child, e.core), []).append((e.address.base, e.nbytes))
    for address, data, view in plan.copies:
        end = address.base + len(data)
        cursor = 0
        for first, size in sorted(cuts.get((view.child, view.core), ())):
            if not address.base <= first < end:
                continue
            pos = first - address.base
            if pos < cursor or pos + size > len(data):
                raise ValueError("K writeback targets overlap or exceed an initial index field")
            if pos > cursor:
                yield address + cursor, data[cursor:pos], view
            cursor = pos + size
        if cursor < len(data):
            yield address + cursor, data[cursor:], view


def cache_outputs(main, index, *, page_tables=True):
    outputs = {name: index[name] for name in INDEX_LAYOUTS}
    outputs["compressed_pool"] = main["pool"]
    if page_tables:
        outputs["compressed_pages"] = main["pages"]
        outputs["combined_pages"] = index["combined_pages"]
    return outputs


def index_target_addresses(worker, cache, start, rows):
    """Check native resident layout extents and return destinations in replica order."""
    buffers = [cache[name] for name in INDEX_LAYOUTS]
    if any(
        not isinstance(buffer, dict) or buffer.get("worker") is not worker or buffer.get("memory") != "sram"
        for buffer in buffers
    ):
        raise ValueError("K index targets must bind resident SRAM in this Worker")
    owners = buffers[0]["owners"]
    if not owners or len(set(owners)) != len(owners):
        raise ValueError("K index targets require distinct resident owners")
    for buffer, (axes, width) in zip(buffers, INDEX_LAYOUTS.values(), strict=True):
        if (
            len(buffer["owners"]) != len(owners)
            or set(buffer["owners"]) != set(owners)
            or set(buffer["endpoints"]) != set(owners)
            or buffer["axes"] != axes
            or len(buffer["shape"]) != 2
            or buffer["shape"][1] != width
            or buffer["dtype"] != "u8"
            or buffer["nbytes"] < np.prod(buffer["shape"])
            or set(buffer["addresses"]) != set(owners)
        ):
            raise ValueError("incompatible K index target owners or byte layout")
    split_k, split_s, combined = buffers
    split_rows = split_k["shape"][0]
    if split_s["shape"][0] != split_rows:
        raise ValueError("K split codes and scales must have the same row count")
    cache_slots(cache["split_table"], split_rows, start, rows)
    cache_slots(cache["combined_table"], combined["shape"][0] * 8, start, rows)
    return np.asarray([[buffer["addresses"][owner].base for buffer in buffers] for owner in owners], "<u8")


def index_target_spans(worker, cache, start, rows):
    """Resolve each produced row to actual ordered replica byte spans.

    The four spans preserve split codes/scales and combined codes/scales.
    Physical target endpoints are independent of producer logical roles.
    """
    index_target_addresses(worker, cache, start, rows)
    codes, scales, combined = (cache[name] for name in INDEX_LAYOUTS)
    split_slots = cache_slots(cache["split_table"], codes["shape"][0], start, rows)
    combined_slots = cache_slots(cache["combined_table"], combined["shape"][0] * 8, start, rows)
    result = []
    for split_slot, combined_slot in zip(split_slots, combined_slots, strict=True):
        block, within = divmod(int(combined_slot), 8)
        spans = []
        for owner in codes["owners"]:
            for binding, offset, extent in (
                (codes, 64 * int(split_slot), 64),
                (scales, 4 * int(split_slot), 4),
                (combined, 544 * block + 64 * within, 64),
                (combined, 544 * block + 512 + 4 * within, 4),
            ):
                endpoint = binding["endpoints"][owner]
                if (
                    (endpoint.child, endpoint.core) != binding["owner_placement"][owner]
                    or endpoint.address.identity != binding["addresses"][owner].identity
                    or endpoint.address.base != binding["addresses"][owner].base
                    or endpoint.nbytes < binding["nbytes"]
                ):
                    raise ValueError("index target endpoint differs from its declared resident allocation")
                spans.append(endpoint.slice(offset, extent))
        result.append(tuple(spans))
    return tuple(result)
