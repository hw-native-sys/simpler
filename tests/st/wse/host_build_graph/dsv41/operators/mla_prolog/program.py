# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the independent native operators used by the original MLA composition."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from math import prod
from pathlib import Path

import numpy as np
from simpler.callable_identity import CallableHandle
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
    TaskHandle,
    TensorArgType,
    get_element_size,
)
from simpler.worker import RunHandle, Worker

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa import program as hc_qa
from ..hc_qa.program import allocate_frames, physical_core_words, preparation
from ..window_cache import program as window_cache
from ..window_qkv import program as window_qkv

# ── Program Build ─────────────────────


def mla_children(
    *, build_dir, c2_reuse=False, compensated=True, flash_norm=True, managed=False, qa_kernel=14, compiled=None
):
    """Build the shared fixed-delivery leaves for full and reuse C2 layers."""
    root = Path(build_dir)
    result = hc_qa.kernel_needs(root / "hc")
    result.extend(
        window_qkv.window_children(
            build_dir=root / "window",
            flash_norm=flash_norm,
            qa_kernel=246 if managed else qa_kernel,
            compensated=compensated,
            managed=managed,
            compiled=compiled,
        )
    )
    compiler = KernelCompiler("wsesim")
    for number, name in ((229, "hidden"), (226, "qr"), (216, "query_gather")):
        folder = root / f"mla_{number}"
        folder.mkdir(parents=True, exist_ok=True)
        source = Path(__file__).parent / "kernels/incore" / f"t{number}_{name}.cpp"
        binary = compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=str(folder),
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        )
        signature = ([D.IN] if number == 226 else []) + [D.INOUT, D.INOUT, D.SCALAR, D.SCALAR]
        result.append((number, CoreCallable.build(signature=signature, binary=binary)))
    return result


def build(binding, platform="wsesim", *, build_dir):
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return ChipCallable.build(
        platform=platform,
        signature=binding["signature"],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir),
        children=mla_children(build_dir=build_dir, flash_norm=False, compensated=binding["compensated"]),
    )


def history_children(platform, build_dir):
    root = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    hidden = CoreCallable.build(
        signature=[D.INOUT, D.INOUT],
        binary=compiler.compile_incore(
            str(root / "incore/t231_history.cpp"),
            core_type="",
            build_dir=build_dir,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(231, hidden)]


# ── Resource Planning ─────────────────


def mla_plan(inputs, query_cores, kv_cores):
    """Lay out the fixed C2 front-end records on their original physical cores."""
    if inputs.get("options", {}).get("input_layout", "sharded") != "sharded":
        raise ValueError("MLA requires sharded inputs")
    hc, _ = hc_qa.hc_qa_plan(inputs["front"])
    weights, sizes = window_qkv.window_plan(inputs, query_cores, kv_cores)
    records = {core: hc.get(core, b"") + weights.get(core, b"") for core in hc.keys() | weights.keys()}
    # After the window workspace, QR and query share 100352 bytes. Hidden delivery has its own 4096.
    sizes = {core: size + 100352 + 4096 for core, size in sizes.items()}
    if inputs.get("graph_inputs"):
        for core in hc:
            sizes[core] += 256  # Per-rank QA packet, private through the QR gather.
    return records, sizes


def mla_pack_cores(query_cores):
    """K26 enumerates both halves of each reticle before the next reticle."""
    return tuple(36 * region + local for region, row in enumerate(query_cores) for local in row)


@dataclass(frozen=True, eq=False)
class Registration:
    """The standalone entry owns one query variant for every request on its Worker."""

    worker: Worker
    built: InitVar[ChipCallable]
    _handle: CallableHandle | None = field(init=False)
    signature: tuple[D, ...] = field(init=False)
    compensated: bool = field(init=False)

    def __post_init__(self, built):
        query = {built.child_func_id(i) for i in range(built.child_count)} & {17, 137}
        if len(query) != 1:
            raise ValueError("standalone MLA requires exactly one query kernel")
        object.__setattr__(self, "compensated", 137 in query)
        object.__setattr__(self, "signature", tuple(built.sig(i) for i in range(built.sig_count)))
        object.__setattr__(self, "_handle", self.worker.register(built))

    def unregister(self):
        if self._handle is None:
            raise ValueError("retired MLA registration")
        self.worker.unregister(self._handle)
        object.__setattr__(self, "_handle", None)


def register(worker, built):
    """Call entry.unregister() after its last Run."""
    return Registration(worker, built)


# ── Request Preparation ───────────────


def graph_fields(inputs, query, kv):
    """Prepare one layer of the multi-layer request. The graph owns allocation and pool binding."""
    window, slots = window_cache.cache_fields(inputs)
    work, _, _ = hc_qa.hc_qa_request(inputs["front"])
    if "qkv" in inputs:
        rot = inputs["qkv"]["rotation"]
    else:
        read = window_qkv.capture(inputs["options"]["rotation"])
        rot = np.stack([read(n, "<f4", (8, 64))[:, ::2] for n in ("cos", "sin")], axis=2)
    rotation = window_qkv.bf16_rotation(np.asarray(getattr(rot, "data", rot))).astype("<f4", copy=False).tobytes()
    receivers = tuple(36 * r + j for r in range(4) for j in range(30) if j % 3 != 2)
    others = tuple(36 * r + j for r in range(4) for j in range(2, 30, 3))
    q, k = window_qkv._sites(query, kv)
    fields = {
        "Window": dict.fromkeys(receivers, window),
        "slots": dict.fromkeys(receivers, slots),
        "rotation": dict.fromkeys(sorted(q + k[:32]), rotation),
        "HCQA.work": work,
        "QKV.query": dict.fromkeys(sorted(q)),
        "QKV.kv": dict.fromkeys(k, bytes(70720)),
        "Window.shard": dict.fromkeys(sorted(k[:32])),
        "K221.gather_mask": dict.fromkeys(others, bytes(4)),
    }
    if not inputs.get("graph_inputs"):
        fields["QANorm.packet"] = dict.fromkeys(work)
        fields.update({"MLA.hidden": dict.fromkeys(k), "MLA.qr": dict.fromkeys(q), "compact": dict.fromkeys(receivers)})
    return fields


def bind_mla_fields(batch, inputs, query_cores, kv_cores, *, placement=None):
    """Allocate the fixed receivers and bind front-end columns in layer entry order."""
    roots = window_qkv.bind_window_fields(batch, inputs, query_cores, kv_cores)
    work, x, mix = hc_qa.hc_qa_request(inputs["front"], placement)
    qa = hc_qa.cores_for(80, placement)
    packets = {ep.core: ep for ep in roots["QANorm.packet"]}
    roots["QANorm.packet"] = tuple(packets[c] for c in qa)
    pack = mla_pack_cores(query_cores)
    args = TaskArgs()
    read, write, update = TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT

    def column(name, direction, shape, dtype=DataType.UINT8, cores=None, payload=None):
        if cores is not None:
            size = prod(shape) * get_element_size(dtype)
            addresses, _ = allocate_frames(batch, cores, size)
            endpoints = []
            register = {read: batch.input, write: batch.output, update: batch.workspace}[direction]
            for core, address in zip(cores, addresses, strict=True):
                view = batch.view(address.tensor(shape, dtype), child=0, core=core, address=address)
                register(view, data=None if payload is None else payload[core])
                endpoints.append(Endpoint(address, size, 0, core, view.device))
            roots[name] = tuple(endpoints)
        for endpoint in roots[name]:
            args.add_tensor(endpoint.tensor(shapes=shape, dtype=dtype), direction)

    # Reuse the window endpoints. The layer owns these columns through both branches and FA.
    column("Window", update, (256, 544))
    receivers = tuple(ep.core for ep in roots["Window"])
    if inputs.get("compact_bytes", False):
        column("compact", write, (32768,), DataType.UINT8, receivers)
    else:
        column("compact", write, (32, 512), DataType.BFLOAT16, receivers)
    column("slot_storage", read, (8,), DataType.UINT32)
    column("K221.gather_mask", update, (1,), DataType.UINT32)
    # Each request starts with fresh HC notifications. Engram can produce x in the frame prefix.
    column("HCQA.work", update, (215040,), cores=qa, payload=work)
    column("QANorm.packet", write, (132,))
    column("QKV.query", write, (8, 512), DataType.BFLOAT16)
    column("QKV.kv", update, (70720,))
    column("Window.shard", write, (136,))
    column("MLA.hidden", write, (2048,), cores=tuple(ep.core for ep in roots["QKV.kv"]))
    column("MLA.qr", write, (10560,), cores=tuple(sorted(pack)))
    column("first.x", read, (8, 4, 64), DataType.BFLOAT16, qa, x)
    column("first.pre_mix", read, (8, 4), DataType.FLOAT32, qa, mix)
    if inputs.get("rotation_bytes") or inputs.get("stage_placements", {}).get("wo_input"):
        column("rotation", read, (2048,))
    else:
        column("rotation", read, (8, 32, 2), DataType.FLOAT32)
    return dict(args=args, window=roots["Window"], pack_cores=pack, hc_work=roots["HCQA.work"], roots=roots)


def deploy(
    worker, inputs, *, qa_cores=None, kv_cores=None, group_ids=(2, 4, 7), rms_epsilon=1e-6, window_rms_epsilon=1e-20
):
    qa = qa_cores or (tuple(range(20)),) * 4
    if len(qa) != 4 or any(sorted(row) != list(range(20)) for row in qa):
        raise ValueError("invalid MLA QA placement")
    query = tuple(row[:16] for row in qa)
    kv = kv_cores or (tuple(range(20, 30)),) * 4
    q, k = window_qkv._sites(query, kv)
    placement = tuple(36 * r + c for r, row in enumerate(qa) for c in (*row, *range(20, 30)))
    hc = hc_qa.cores_for(80, placement)
    if len(group_ids) != 3 or group_ids[1] != 4:
        raise ValueError("invalid MLA groups")
    model, workspace = mla_plan(inputs, query, kv)
    original = dict(model)
    for rank, c in enumerate(hc):
        source = 36 * (rank % 4) + rank // 4
        model[c] = original[source][:194176] + original[c][194176:]
    compensated = bool(inputs.get("compensated_wq_b", False))
    with preparation(worker) as batch:
        fields = bind_mla_fields(batch, inputs, query, kv, placement=placement)
        args = fields["args"]
        cores = tuple(36 * r + i for r in range(4) for i in range(30))
        for data, tag in ((model, TensorArgType.INPUT), (workspace, TensorArgType.INOUT)):
            sizes = tuple(len(data[c]) if data is model else data[c] for c in cores)
            addresses, _ = allocate_frames(batch, cores, sizes)
            for c, address, n in zip(cores, addresses, sizes, strict=True):
                t = address.tensor((n,), DataType.UINT8)
                if data is model:
                    batch.input(t, address=address, child=0, core=c, data=data[c])
                else:
                    batch.workspace(t, address=address, child=0, core=c, data=0)
                args.add_tensor(t, tag)
        for v in (
            int(compensated),
            np.float32(rms_epsilon).view("<u4").item(),
            np.float32(window_rms_epsilon).view("<u4").item(),
            *physical_core_words(hc),
            *physical_core_words(k),
            group_ids[0],
            group_ids[2],
        ):
            args.add_scalar(v)
        signature = (
            [D.INOUT] * 80
            + [D.OUT] * 80
            + [D.IN] * 80
            + [D.INOUT] * 120
            + [D.OUT] * 144
            + [D.INOUT] * 40
            + [D.OUT] * 136
            + [D.IN] * 376
            + [D.INOUT] * 120
            + [D.SCALAR] * 20
        )
        return dict(fields, batch=batch, signature=signature, compensated=compensated, query=q, kv=k)


# ── Execution ─────────────────────────


def launch(worker, entry, binding, config):
    if not isinstance(entry, Registration) or entry._handle is None:
        raise ValueError("expected a live MLA registration")
    if entry.worker is not worker or binding["batch"].worker is not worker:
        raise ValueError("invalid MLA Worker")
    args = binding["args"]
    signature = tuple(args.direction(i) for i in range(args.tensor_count())) + (D.SCALAR,) * args.scalar_count()
    if (
        entry.signature != tuple(binding["signature"])
        or entry.signature != signature
        or entry.compensated != binding["compensated"]
        or not args.scalar_count()
        or args.scalar(0) != int(entry.compensated)
    ):
        raise ValueError("MLA callable variant mismatch")
    validate_receivers(binding)
    return binding["batch"].launch(entry._handle, args, config)


def validate_receivers(binding):
    """Check the standalone receiver columns against placement, including equal-valued replicas."""
    args = binding["args"]
    receivers = tuple(36 * r + j for r in range(4) for j in range(30) if j % 3 != 2)
    query = sorted(binding["query"])
    for name, start, cores, shape, dtype in (
        ("Window", 0, receivers, (256, 544), DataType.UINT8),
        ("compact", 80, receivers, (32, 512), DataType.BFLOAT16),
        ("QKV.query", 440, query, (8, 512), DataType.BFLOAT16),
        ("MLA.hidden", 576, tuple(36 * (r % 4) + 20 + r // 4 for r in range(40)), (2048,), DataType.UINT8),
        ("MLA.qr", 616, query, (10560,), DataType.UINT8),
    ):
        for i, (core, ep) in enumerate(zip(cores, binding["roots"][name], strict=True)):
            if ep.core != core or ep.tensor(shapes=shape, dtype=dtype) != args.tensor(start + i):
                raise ValueError(f"wrong {name} receiver at slot {start + i}, expected core {core}")


# ── Results ───────────────────────────


def output_bindings(binding):
    roots = binding["roots"]
    result = {}

    def views(name, key, offset, n, cores=None):
        by_core = {ep.core: ep for ep in roots[key]}
        selected = by_core if cores is None else cores
        result[name] = {i: by_core[c].slice(offset, n) for i, c in enumerate(selected)}

    for name, (offset, n) in hc_qa.FIELDS.items():
        if name not in ("x", "pre_mix"):
            views(name, "HCQA.work", offset, n)
    views("qr_codes", "QANorm.packet", 0, 128)
    views("qr_scale_shards", "QANorm.packet", 128, 4)
    views("qr_input", "MLA.qr", 0, 10240, binding["query"])
    views("qr_scales", "MLA.qr", 10240, 320, binding["query"])
    views("projected_query", "QKV.query", 0, 8192, binding["query"])
    for name, offset, n in (("kv_codes", 0, 1024), ("kv_scales", 1024, 32), ("kv_sum", 1088, 16384)):
        views(name, "QKV.kv", offset, n, binding["kv"])
    views("kv_shards", "Window.shard", 0, 136, binding["kv"][:32])
    for name, key in (("query", "compact"), ("window", "Window")):
        result[name] = {30 * (ep.core // 36) + ep.core % 36: ep for ep in roots[key]}
    return result


def norm_source(norm, ready):
    """Describe rank-ordered resident normalized hidden shards for Indexer weights.

    ``norm`` maps each original logical owner to its native Endpoint in original
    rank order. ``ready`` is the actual producer RunHandle or native TaskHandle;
    binding the descriptor neither waits for completion nor moves any payload.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("normalized hidden source requires an actual RunHandle or native TaskHandle")
    if not isinstance(norm, Mapping) or norm.keys() != set(range(80)):
        raise ValueError("normalized hidden source requires eighty rank-ordered Endpoint shards")
    shards = []
    for owner in range(80):
        endpoint = norm[owner]
        if not isinstance(endpoint, Endpoint) or endpoint.nbytes < 8 * 128 or endpoint.address.base % 2:
            raise ValueError("normalized hidden source requires bounded BF16 [8,64] Endpoint shards")
        shards.append(dict(owner=owner, column=64 * owner, shape=[8, 64], endpoint=endpoint, row_stride_bytes=128))
    return dict(shape=[8, 5120], dtype="bf16", shards=shards, completion=ready)


def qr_source(codes, scales, ready):
    """Publish paired Endpoint owners in token, then K128 order.

    Both mappings are keyed by logical rank, independent of physical placement
    and insertion order.
    """
    if not isinstance(ready, (RunHandle, TaskHandle)):
        raise TypeError("QR source requires an actual RunHandle or native TaskHandle")
    if (
        not isinstance(codes, Mapping)
        or not isinstance(scales, Mapping)
        or codes.keys() != scales.keys()
        or len(codes) % 10
        or not 10 <= len(codes) <= 80
        or codes.keys() != set(range(len(codes)))
        or any(type(rank) is not int for rank in codes)
    ):
        raise ValueError("QR needs ten paired K128 shards per token")
    tokens = len(codes) // 10
    shards = []
    for rank in range(len(codes)):
        code, scale = codes[rank], scales[rank]
        if (
            not isinstance(code, Endpoint)
            or not isinstance(scale, Endpoint)
            or code.nbytes != 128
            or scale.nbytes != 4
            or (code.child, code.core, code.device_id) != (scale.child, scale.core, scale.device_id)
        ):
            raise ValueError("QR requires paired 128-byte payload and 4-byte scale Endpoints on each owner")
        shards.append(dict(owner=rank, row=rank // 10, column=128 * (rank % 10), payload=code, scale=scale))
    return dict(shape=[tokens, 1280], scale_shape=[tokens, 40], shards=shards, ready_after_task=ready)
