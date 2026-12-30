# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One C1 graph with shared history and a separate selection for each search."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from typing import TypedDict

import numpy as np
from simpler.task_interface import DataType as T
from simpler.task_interface import TaskArgs, get_element_size
from simpler.task_interface import TensorArgType as Tag
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ...layers.l0_swa.program import checked_children
from ...layers.l20_c1_full import program as full
from ...layers.l24_c1_reindex import program as reindex
from ...layers.l25_c1_reuse import program as reuse
from ...operators.ffn import program as ffn
from ...operators.indexer_qw import program as index
from ...operators.wo_projection import program as projection

KERNEL_VARIANTS = {
    "c1_full": {14: 246, 238: 252, 244: 245, 101: 247},
    "c1_reindex": {14: 246, 238: 252, 244: 245},
    "c1_reuse": {14: 246, 238: 252, 244: 245},
}
STAGES = ("wo_input", "wo_projection", "hc_ffn", "gate", "ffn")
CORES = full.CORES
DENSE = tuple(36 * (r % 4) + r // 4 for r in range(80))
FA = tuple(36 * (t // 2) + 3 * (t % 2) + h + 6 * lane for t in range(8) for h in range(2) for lane in range(5))

# ── Program Build ─────────────────────


def build(*, build_dir, single=False):
    """K247 and K101 are distinct WO-A implementations in the same graph."""
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    ids = KERNEL_VARIANTS["c1_full"]
    children = [(ids.get(k, k), core) for k, core in full.children(root / "full", keep=True)]
    if not single:
        children.append((101, projection.build_field_core(build_dir=root / "wo", compensated_wo_a=False)))
    return checked_children(children)


def compile_chain(root, model, children):
    if model.args.tag(0) != Tag.INOUT or any(
        model.args.tag(i) != column.tag for i, column in enumerate(model.columns, 1)
    ):
        raise ValueError("C1 signature direction differs from the prepared columns")
    root.mkdir(parents=True, exist_ok=True)
    _write_layout(root / "c1_layout.h", model)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(source), build_dir=str(root), extra_include_dirs=[str(root)]
    )
    return binary, children


# ── Resource Planning ─────────────────
@dataclass
class Column:
    name: str
    core: int
    tag: object
    dtype: object
    shape: tuple
    stride: int
    layers: tuple
    payload: bytes | None
    tensor: object = None

    @property
    def size(self):
        return (len(self.layers) - 1) * self.stride + prod(self.shape) * get_element_size(self.dtype)


@dataclass
class Chain:
    worker: object
    device: int
    start: int
    remapped: bool
    transform: int = 0
    placements: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    projections: dict = field(default_factory=dict)
    segments: list = field(default_factory=list)
    rows: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)
    args: TaskArgs = field(default_factory=TaskArgs)
    peak_bytes: dict = field(default_factory=dict)


def validate_stage_placements(stages):
    result = {}
    for name, cores in stages.items():
        if name not in STAGES or cores is None:
            raise ValueError(f"unsupported C1 stage placement: {name}")
        cores = tuple(cores)
        if len(cores) != 120 or any(type(c) is not int or not 0 <= c < 144 for c in cores) or len(set(cores)) != 120:
            raise ValueError("expected 120 distinct physical Core IDs")
        result[name] = cores
    return result


def _layer_placements(stage_placements):
    placements = {}
    if stage_placements is None:
        stage_placements = {}
    if not isinstance(stage_placements, dict):
        raise ValueError("stage_placements must be a dictionary keyed by layer number")
    for layer, stages in stage_placements.items():
        if type(layer) is not int or layer not in (20, 24, 25):
            raise ValueError(f"unsupported layer placement: {layer}")
        if not isinstance(stages, dict):
            raise ValueError(f"layer {layer} requires a dictionary of stage placements")
        placements[layer] = validate_stage_placements(stages)
    return placements


def _tail_groups(placements):
    """A cross-region slot has one ordered membership for the entire Run."""

    def members(placement):
        return tuple(sorted((placement or CORES)[30 * (rank % 4) + rank // 4] for rank in range(80)))

    # Group 3 is the dense HC/Combine set. Groups 5 and 6 can remain live
    # across layers. IDs 0 and 1 also name local Scan/FA groups, so each
    # can carry only one additional cross-region declaration.
    dense = members(None)
    layouts = {
        n: tuple(members(placements.get(n, {}).get(stage)) for stage in ("wo_projection", "hc_ffn"))
        for n in (20, 24, 25)
    }
    # Consecutive WO and HC declarations with the same members share one native definition.
    counts = Counter(row for pair in layouts.values() for row in dict.fromkeys(pair) if row != dense)
    groups = {dense: 3}
    for (row, uses), slot in zip(counts.most_common(), (6, 5, 1, 0)):
        if slot >= 5 or uses == 1:
            groups[row] = slot
    if counts.keys() - groups.keys():
        raise ValueError("resident tail placements exceed the available cross-Device Groups")
    return {n: tuple(groups[row] for row in pair) for n, pair in layouts.items()}


def _specs(start):
    """The two searches share page words. Each has its own result and scan stripe pages."""
    i, m, o = Tag.INPUT, Tag.INOUT, Tag.OUTPUT_EXISTING
    u, b, f, w = T.UINT8, T.BFLOAT16, T.FLOAT32, T.UINT32
    yield "Window", m, u, (256, 544)
    yield "layer_workspace", m, u, ()
    yield "compact", o, b, (32, 512)
    yield "K221.gather_mask", m, w, ()
    yield "HCQA.work", m, u, (215040,)
    yield "QANorm.packet", o, u, (132,), 256
    yield "QKV.query", o, b, (8, 512)
    yield "QKV.kv", m, u, (70720,), 70784
    yield "Window.shard", o, u, (136,), 256
    yield "MLA.hidden", o, u, (2048,)
    yield "MLA.qr", o, u, (10560,), 10624
    yield "WO.pack", o, u, (41984,)
    yield "WO.local", m, u, (313344,)
    yield "WO.reduce", m, u, (149504,)
    yield "WO.attention", o, b, (8, 64)
    for name, size in (
        ("HCFFN.post_z", 4096),
        ("HCFFN.xffn", 1024),
        ("HCFFN.ffn_coeff", 768),
        ("Combine.landing", 1024),
        ("Combine.x", 4096),
        ("Combine.pre_mix", 128),
    ):
        yield name, o, u, (size,)
    yield "first.x", i, u, (4096,)
    yield "first.pre_mix", i, u, (128,)
    yield "Combine.remote", i, u, (3072,)
    yield "rotation", i, f, (8, 32, 2)
    yield "ModelWeights", i, u, ()
    for j in range(3):
        yield f"Gate.requests[{j}]", i, u, (2 if j < 2 else 1, 8)
        if j < 2:
            yield f"Gate.external_q[{j}]", i, u, (j + 1, 5120)
            yield f"Gate.external_s[{j}]", i, u, (j + 1, 160)
    yield "Gate.selection", o, u, (48,)
    yield "Gate.pair", o, u, (128,)
    yield "Gate.selected", o, u, (384,)
    yield "Gate.dispatch.routed", o, u, (84616,)
    yield "Gate.dispatch.shared", m, u, (84616,)
    yield "FFN.output.routed", o, u, (163840,)
    yield "FFN.output.shared", m, u, (163840,)
    yield "FFN.local.routed", o, u, (3, 2048)
    yield "FFN.local.shared", o, u, (4096,)
    yield "FFN.packed.routed", o, u, (3, 1024)
    yield "FFN.packed.shared", o, u, (2048,)
    yield "Indexer.QB.sine", i, u, (4096,)
    yield "Indexer.QB.cosine", i, u, (4096,)
    yield "Indexer.Post.record", o, u, (2176,)
    yield "Indexer.W.result", o, u, (512,)
    yield "Indexer.Post.wrow", o, u, (64,)
    yield "C1.rotation", i, f, (64,)
    yield "C1.sin", i, f, (8, 64)
    yield "C1.cos", i, f, (8, 64)
    yield "K.X", m, b, (128, 64)

    pages = (start + 135) // 128
    yield "Cache.split_k", m, u, (128 * pages, 64)
    yield "Cache.split_s", m, u, (128 * pages, 4)
    yield "Cache.combined_k", m, u, (16 * pages, 544)
    yield "Cache.split_pages", i, u, (4 * pages,)
    yield "Cache.combined_pages", i, w, (pages,)
    yield "Cache.main_pages", i, w, (max(2, pages),)
    yield "fa_result", o, u, (32768,)
    yield "fa_records", o, u, ()
    yield "fa_length", o, u, (4,)
    yield "fa_meta", i, T.UINT64, (8,)
    yield "fa_mask", i, u, (512,)
    yield "page_pos", i, u, (512,)
    yield "FA.pages.C1", i, u, (4 * pages,)
    yield "Scan.pages.C1.F", i, u, ()
    if start == 1016:
        yield "Scan.pages.C1.R", i, u, (32,)
    yield "C1.candidate", m, u, (8196,)
    yield "C1.fa", o if start == 1016 else m, u, (2052,)
    yield "slots", i, w, (8,)


def _order(name, cores):
    if name in (
        "HCQA.work",
        "QANorm.packet",
        "first.x",
        "first.pre_mix",
        "WO.attention",
    ) or name.startswith(("HCFFN.", "Combine.")):
        order = DENSE
        if (name == "WO.attention" or name.startswith("HCFFN.")) and set(cores) != set(order):
            return sorted(cores)
    elif name in ("QKV.kv", "MLA.hidden"):
        order = tuple(36 * (k % 4) + 20 + k // 4 for k in range(40))
    elif name.startswith(("fa_", "FA.pages")) or name == "page_pos":
        order = FA
    elif name.startswith(("Gate.", "FFN.")):
        return tuple(cores)
    else:
        return sorted(cores)
    if set(cores) - set(order):
        raise ValueError(f"invalid physical owners for {name}")
    return tuple(c for c in order if c in cores)


def _column(name, core, tag, dtype, shape, rows, start, pitch=None):
    if name == "WO.local":
        shape = (len(next(iter(rows.values()))),)
    if name == "fa_records":
        shape = (128 if start == 1016 else 9 + FA.index(core) // 10, 320)
        pitch = (prod(shape) + 127) // 128 * 128
    if name == "Scan.pages.C1.F":
        shape = (len(rows[20]),)
        if shape[0] not in (4, 8):
            raise ValueError("invalid C1 scan page slice")
    if name == "Cache.main_pages" and core == 6:
        dtype, shape = T.UINT8, (4 * shape[0],)
    size = prod(shape) * get_element_size(dtype)
    pitch = pitch or size
    if pitch < size or pitch % get_element_size(dtype):
        raise ValueError(f"invalid row pitch for {name}")
    data = None
    if tag == Tag.INPUT or any(value is not None for value in rows.values()):
        data = bytearray((len(rows) - 1) * pitch + size)
        for j, (n, value) in enumerate(rows.items()):
            if value is None or len(value) != size:
                raise ValueError(f"L{n} {name} core {core} requires {size} bytes")
            data[j * pitch : j * pitch + size] = value
        data = bytes(data)
    return Column(name, core, tag, dtype, shape, pitch, tuple(rows), data)


# ── Request Preparation ───────────────


def _layer(batch, values, number, sites):
    inputs = dict(values, graph_inputs=False, publish_layer_output=True, rotated_wo=False, stage_placements=sites)
    program = {20: full, 24: reindex, 25: reuse}[number]
    if "wo_input" in sites:
        inputs["pack_cores"] = tuple(sites["wo_input"][30 * (i // 16) + i % 16] for i in range(64))
    fields, plans, query, kv = program.prepare_in_graph(batch, inputs)
    pack = inputs.get("pack_cores", tuple(36 * r + c for r, row in enumerate(query) for c in row))
    if number == 20:
        x, mix = inputs["front"][0][:2]
        fields["first.x"] = {c: _bf16(x[..., r * 64 : r * 64 + 64]) for r, c in enumerate(DENSE)}
        fields["first.pre_mix"] = dict.fromkeys(DENSE, np.asarray(mix, dtype="<f4").tobytes())
    remote = inputs["remote_expert_outputs"]
    if remote.shape != (8, 3, 5120):
        raise ValueError("expected eight EP returns from three remote experts")
    fields["Combine.remote"] = {c: _bf16(remote[..., r * 64 : r * 64 + 64]) for r, c in enumerate(DENSE)}
    for name in ("Combine.landing", "Combine.x", "Combine.pre_mix"):
        fields[name] = dict.fromkeys(DENSE)

    def physical(rows):
        return tuple(36 * q + rows[q][r] for r in range(len(rows[0])) for q in range(4))

    return fields, plans, (physical(query), physical(kv), pack)


def _segments(model, plans, core, weights):
    # Place all Combine notification targets before any other workspace on these cores.
    data = bytearray()
    if not weights and core in DENSE:
        data.extend(bytes(32768 * len(plans)))
    for n, stages in plans.items():
        for stage, (images, sizes) in stages.items():
            value = (images if weights else sizes).get(core)
            if not value:
                continue
            if weights and not isinstance(value, bytes):
                raise TypeError(f"{stage} requires a read-only weight image")
            offset = (len(data) + 127) // 128 * 128
            data.extend(bytes(offset - len(data)))
            size = len(value) if weights else value
            data.extend(value if weights else bytes(size))
            model.segments.append((n, stage, core, weights, offset, size))
    if not data:
        raise ValueError(f"empty model or workspace on core {core}")
    return bytes(data)


def prepare(batch, model, values, placements):
    model.placements = placements
    model.groups = _tail_groups(placements)
    fields = defaultdict(lambda: defaultdict(dict))
    plans = {}
    for n, sample in values.items():
        if n in (20, 24):
            options = sample["options"]
            mode = index.transform_mode(options)
            model.transform |= mode << (0 if n == 20 else 2)
        data, plans[n], model.projections[n] = _layer(batch, sample, n, placements.get(n, {}))
        for name, owners in data.items():
            if name == "Scan.pages.C1":
                name += ".F" if n == 20 else ".R"
            for core, image in owners.items():
                if n != 20 and name == "FA.pages.C1":
                    if fields[name][core][20] != image:
                        raise ValueError("C1 main page mapping differs")
                    continue
                fields[name][core][n] = image
    _append_columns(model, fields, plans)
    base = len(model.columns)
    _append_transforms(model, fields)
    if fields:
        raise ValueError(f"unbound C1 graph fields {tuple(fields)}")
    if model.columns[359].name != "HCQA.work":
        raise ValueError("C1 column 360 must belong to HCQA")
    if not model.remapped and model.start == 1016 and base != 3414:
        raise ValueError(f"expected 3414 C1 SRAM columns, got {len(model.columns)}")
    _allocate(batch, model)
    if model.transform:
        model.args.add_scalar(model.transform)


def _append_columns(model, fields, plans):
    for name, tag, dtype, shape, *pitch in _specs(model.start):
        if name in ("ModelWeights", "layer_workspace"):
            owners = sorted(
                set().union(
                    *(stage[name == "layer_workspace"] for stages in plans.values() for stage in stages.values())
                )
            )
            for core in owners:
                data = _segments(model, plans, core, name == "ModelWeights")
                model.columns.append(Column(name, core, tag, dtype, (len(data),), len(data), (-1,), data))
            continue
        if name == "WO.attention" and set(fields[name]) - set(DENSE):
            dtype, shape = T.UINT8, (1024,)
        by_core = fields.pop(name)
        for core in _order(name, by_core):
            model.columns.append(_column(name, core, tag, dtype, shape, by_core[core], model.start, *pitch))


def _append_transforms(model, fields):
    # Request matrices are separate per search. K and Post on Core zero borrow one L20 root.
    matrices = fields.pop("Indexer.Post.hadamard", {})
    for n, shift in ((20, 0), (24, 2)):
        owners = sorted(core for core, rows in matrices.items() if n in rows)
        count = (17 if model.start == 8 else 120) if ((model.transform >> shift) & 3) == 2 else 0
        if len(owners) != count:
            raise ValueError("invalid graph transform readers")
        for core in owners:
            dtype, shape = (T.UINT8, (32768,)) if model.start == 8 and core != 0 else (T.BFLOAT16, (128, 128))
            model.columns.append(
                _column("Indexer.Post.hadamard", core, Tag.INPUT, dtype, shape, {n: matrices[core][n]}, model.start)
            )


def _allocate(batch, model):
    memory = batch.worker.device_memory()
    priority = ("layer_workspace", "ModelWeights", "Combine.x", "Combine.pre_mix")
    for col in sorted(model.columns, key=lambda x: priority.index(x.name) if x.name in priority else len(priority)):
        core = col.core
        addresses = memory.alloc_local((core,), shape=(col.size,), dtype=T.UINT8)
        batch.callback(memory.free_local, addresses)
        (address,) = addresses
        window = memory.get_base_addr(coreid=core)
        offset = address.base - window.base
        if offset < 0 or offset % 128 or offset + col.size > window.nbytes:
            raise ValueError("invalid C1 SRAM allocation")
        if col.name == "layer_workspace" and core in DENSE and offset + 32768 * len(model.projections) > 1 << 27:
            raise ValueError("Combine notification offsets exceed 27 bits")
        model.peak_bytes[core] = max(model.peak_bytes.get(core, 0), offset + col.size)
        shape, strides = _geometry(col)
        col.tensor = address.tensor(shape, col.dtype, strides)
        size = prod(col.shape) * get_element_size(col.dtype)
        register = {Tag.INPUT: batch.input, Tag.OUTPUT_EXISTING: batch.output, Tag.INOUT: batch.workspace}[col.tag]
        for j, n in enumerate(col.layers):
            ep = Endpoint(address + j * col.stride, size, 0, core, model.device)
            if n != -1:
                model.rows[n, col.name, core] = ep
            data = None if col.payload is None else col.payload[j * col.stride : j * col.stride + size]
            if col.name in ("C1.fa", "C1.candidate") and data is not None:
                t = FA.index(core) // 10 if col.name == "C1.fa" else (core // 36) * 2 + (core % 6) // 3
                count = model.start + t + 1
                live = 4 * (1 + (count if col.name == "C1.fa" else (count + 7) // 8))
                batch.output(ep.address.tensor((live,), T.UINT8), address=ep.address, core=core, child=0)
                tail = ep.address + live
                batch.input(tail.tensor((size - live,), T.UINT8), address=tail, core=core, child=0, data=data[live:])
            else:
                register(
                    ep.address.tensor(col.shape or (1,), col.dtype), address=ep.address, core=core, child=0, data=data
                )
        col.payload = None
    for col in model.columns:
        model.args.add_tensor(col.tensor, col.tag)


@dataclass(frozen=True)
class Activation:
    batch: object
    outputs: dict

    def validate(self):
        for name, size in (("x", 4096), ("pre_mix", 128)):
            for core, ep in zip(DENSE, self.outputs[name], strict=True):
                if ep.core != core or ep.nbytes != size or ep.child:
                    raise ValueError("wrong Combine receiver")


class ResidentActivation(TypedDict):
    endpoints: tuple[Endpoint, ...]
    completion: full.Binding


def _resident(binding: full.Binding) -> dict[str, ResidentActivation]:
    combine = binding.stages["combine"]
    if combine.batch is not binding.batch or any(
        binding.outputs[name] is not combine.outputs[name] for name in ("x", "pre_mix")
    ):
        raise ValueError("HC requires the original Combine output in this batch")
    combine.validate()
    return {name: ResidentActivation(endpoints=combine.outputs[name], completion=binding) for name in ("x", "pre_mix")}


class Publication:
    """One submission owns the pool, split cache, candidate generation and both FA selections."""

    def __init__(self, binding, upload):
        self.binding = binding
        self.upload = upload
        self.phase = "planned"
        self.run = None

    def publish(self):
        if self.phase != "planned":
            raise ValueError("C1 graph history cannot be replayed")
        verify_history(self.binding)
        self.upload()
        self.upload = None
        self.phase = "ready"

    def begin_updates(self):
        if self.phase != "ready":
            raise ValueError("C1 history is not ready")
        verify_history(self.binding)
        self.phase = "writing"

    def submitted(self, run):
        if self.phase != "writing" or run is None:
            raise ValueError("C1 requires its own launch")
        self.phase = "submitted"
        self.run = run

    def finish_updates(self, run, error=None, *, confirmed=True):
        if not confirmed:
            self.phase = "quarantined"
            return
        if self.phase not in ("writing", "submitted") or self.run is not run:
            raise ValueError("C1 completion differs from its writer")
        self.phase = "aborted"
        if error is not None:
            return
        if run is None or not run.finalized:
            raise ValueError("C1 publication requires a completed Run")
        self.phase = "complete"
        for layer in self.binding.layers.values():
            layer.completion = run
            layer.resident_inputs["completion"] = run

    def close(self):
        if self.phase not in ("quarantined", "aborted", "writing", "submitted"):
            self.phase = "closed"


def bind_history(binding, upload):
    """Attach resident consumers to the same allocations used by the C++ entry."""
    model = binding.model
    rows = model.rows
    previous = None
    history = (20,) if model.start == 8 else (20, 24, 25)
    for n in history:
        layer = full.Binding(binding.worker, binding.batch, binding.args, {}, binding.layout, binding.built)
        binding.layers[n] = layer
        out = {name: tuple(rows[n, "Combine." + name, c] for c in DENSE) for name in ("x", "pre_mix")}
        layer.stages["combine"] = Activation(binding.batch, out)
        layer.outputs.update(out)
        layer.resident_inputs = dict(pool=model.pool, start=model.start)
        if previous:
            layer.resident_inputs.update(_resident(previous))
        if n == 20:
            layer.outputs["index_cache"] = {
                key: tuple(rows[n, "Cache." + key, c] for c in range(8))
                for key in ("split_k", "split_s", "split_pages")
            }
            layer.outputs["cand_pool"] = tuple(rows[n, "C1.candidate", c] for c in CORES)
            layer.outputs["candidate_blocks"] = tuple(
                layer.outputs["cand_pool"][30 * (t // 2) + 3 * (t % 2)] for t in range(8)
            )
        if n == 24:
            for name in ("index_cache", "cand_pool"):
                layer.resident_inputs[name] = previous.outputs[name]
        if n in (20, 24):
            headers = tuple(rows[n, "C1.fa", c] for c in FA)
            layer.outputs["selection_fa"] = {(b // 10, (b % 10) // 5, b % 5): ep for b, ep in enumerate(headers)}
            layer.outputs["selected_records"] = headers[::10]
        else:
            layer.resident_inputs["selection_fa"] = previous.outputs["selection_fa"]
            headers = previous.headers
        layer.stages["scan"] = dict(headers=headers, roots={"C1.fa": headers})
        previous = layer
    binding.publication = owner = Publication(binding, upload)
    binding.batch.callback(owner.close)
    binding.stages["cache"] = dict(
        publish=owner.publish,
        begin_updates=owner.begin_updates,
        submitted=owner.submitted,
        finish_updates=owner.finish_updates,
    )
    verify_history(binding)


def _verify_candidates(layers, incoming, model):
    for name in ("index_cache", "cand_pool"):
        if incoming[name] is not layers[20].outputs[name]:
            raise ValueError("wrong C1 pending candidates or index cache")
    if any(
        ep is not model.rows[20, "C1.candidate", core] for core, ep in zip(CORES, incoming["cand_pool"], strict=True)
    ):
        raise ValueError("changed C1 candidate")
    for name in ("split_k", "split_s", "split_pages"):
        if len(incoming["index_cache"].get(name, ())) != 8 or any(
            ep is not model.rows[20, "Cache." + name, core] for core, ep in enumerate(incoming["index_cache"][name])
        ):
            raise ValueError("wrong L20 index cache")


def verify_history(binding):
    model = binding.model
    proof = binding.publication
    if proof.phase in ("closed", "aborted", "quarantined"):
        raise ValueError("closed C1 history")
    if proof.binding is not binding or model.worker is not binding.worker or binding.batch.worker is not binding.worker:
        raise ValueError("foreign C1 history")
    layers = binding.layers
    previous = None
    for n, layer in layers.items():
        incoming = layer.resident_inputs
        if layer.batch is not binding.batch or layer.worker is not binding.worker:
            raise ValueError("C1 pending candidates require the producer batch")
        if layer.completion is not binding.completion or incoming.get("completion") is not binding.completion:
            raise ValueError("wrong C1 completion")
        if incoming["start"] != model.start or incoming["pool"] is not model.pool:
            raise ValueError("C1 rescan history differs from L20")
        _resident(layer)
        for name in ("x", "pre_mix"):
            if any(
                ep is not model.rows[n, "Combine." + name, c] for c, ep in zip(DENSE, layer.outputs[name], strict=True)
            ):
                raise ValueError("changed original Combine row")
            if previous and (
                incoming[name]["completion"] is not previous
                or incoming[name]["endpoints"] is not previous.outputs[name]
            ):
                raise ValueError("wrong original Combine source")
        if n == 24:
            _verify_candidates(layers, incoming, model)
        if n == 25 and incoming["selection_fa"] is not layers[24].outputs["selection_fa"]:
            raise ValueError("L25 requires the L24 selection")
        selected = layer.outputs["selection_fa"] if n != 25 else incoming["selection_fa"]
        for b, core in enumerate(FA):
            ep = model.rows[20 if n == 20 else 24, "C1.fa", core]
            if selected[b // 10, (b % 10) // 5, b % 5] is not ep or layer.headers[b] is not ep:
                raise ValueError("wrong C1 FA receiver or L24 selection")
        previous = layer


# ── Execution ─────────────────────────


def deploy(
    worker, inputs, *, built, build_dir, device_ids=None, global_offset=160 << 20, config=None, stage_placements=None
):
    """Prepare all generations in one batch. The caller retains the completed batch for observation."""
    full.require_available(worker)
    placements = _layer_placements(stage_placements)
    _tail_groups(placements)
    device = worker._config.get("device_id", 0)
    if worker.level != 2 or device_ids is not None and tuple(device_ids) != (device,):
        raise ValueError("expected one C1 Worker")
    layers = (20,) if set(inputs) == {20} else (20, 24, 25)
    if set(inputs) != set(layers) or (len(layers) == 3) != (101 in dict(built)):
        raise ValueError("C1 layers and children disagree")
    start = 8 if len(layers) == 1 else 1016
    values = {n: dict(inputs[n] if isinstance(inputs[n], dict) else vars(inputs[n])) for n in layers}
    model = Chain(worker, device, start, bool(placements))
    source = values[20]
    options = source["options"]
    index.require_index_cache_basis(options.get("index_history_basis"), options)
    pool = source["attention"]["pool"]
    if pool.dtype != np.uint8 or pool.shape != (max(256, start + 8), 320):
        raise ValueError("invalid C1 main pool")
    for n, sample in values.items():
        opts = sample["options"]
        if opts["layer"] != n or opts["index_start"] != start or opts["index_ratio"] != 1:
            raise ValueError("invalid C1 history")
        if not np.array_equal(sample["attention"]["table"], source["attention"]["table"]):
            raise ValueError("C1 history table differs")
        if n == 24:
            opts = sample["options"] = dict(opts)
            for key in ("li_hadamard_transpose", "index_transform"):
                if key in options:
                    opts.setdefault(key, options[key])
            index.require_index_cache_basis(index.index_cache_basis(options), opts)
            if not np.array_equal(sample["index"]["history"][0], source["index"]["history"][0]):
                raise ValueError("C1 split table differs")
    offset = source["attention"].get("pool_offset")
    if offset is None:
        offset = global_offset
    gm = worker.device_memory().get_base_addr(memory="global")
    if type(offset) is not int or offset < 0 or offset % 64 or offset + pool.nbytes > gm.nbytes:
        raise ValueError("invalid C1 GM region")
    with SramBinding(worker) as batch:
        model.pool = Endpoint(gm + offset, pool.nbytes, 0, 0, device)
        model.args.add_tensor((gm + offset).tensor(pool.shape, T.UINT8), Tag.INOUT)
        prepare(batch, model, values, placements)
        binary = compile_chain(Path(build_dir), model, built)
        binding = full.Binding(worker, batch, model.args, {}, model.segments, binary)
        binding.model = model
        bind_history(binding, lambda: full.input_pool(batch, gm + offset, pool))
    full.execute(binding, config)
    try:
        verify_history(binding)
        binding.next_global_offset = offset + pool.nbytes
        _results(binding)
    except BaseException:
        binding.close()
        raise
    return binding


# ── Results ───────────────────────────


def selection(binding, layer):
    if not binding.completion.finalized or layer not in (20, 24, 25):
        raise ValueError("invalid C1 selection reader")
    producer = 20 if layer == 20 else 24
    return tuple(binding.model.rows[producer, "C1.fa", c] for c in FA)


def _results(binding):
    """Readback descriptors retain the physical producer order until the caller closes the batch."""
    model = binding.model
    binding.actual_prefix = binding.capture_prefix
    for n, layer in binding.layers.items():
        layer.capture_prefix = binding.capture_prefix
        sites = model.placements.get(n, {})
        stages = layer.stages
        stages.update(placements=sites, projection_group=model.groups[n][0])

        def column(name, number=n):
            return {c: ep for (owner, key, c), ep in model.rows.items() if owner == number and key == name}

        def ordered(name, cores, number=n):
            return tuple(model.rows[number, name, c] for c in cores)

        stages["mla"] = dict(
            hc_work=ordered("HCQA.work", DENSE),
            pack_cores=model.projections[n][2],
            roots={"QANorm.packet": ordered("QANorm.packet", DENSE), "MLA.qr": tuple(column("MLA.qr").values())},
        )
        fa = {name: column(name) for name in ("fa_result", "fa_records", "fa_length", "fa_meta", "fa_mask", "page_pos")}
        fa["FA.pages.C1"] = column("FA.pages.C1", 20)
        fa["FA.pages.C1"][6] = model.rows[20, "Cache.main_pages", 6]
        stages["fa"] = dict(endpoints=fa)
        if n == 20:
            layer.outputs["compressed_pool"] = (model.pool,)
            stages["cache"] = {}
            for key in ("split_k", "split_s", "combined_k", "main_pages", "combined_pages"):
                stages["cache"][key] = layer.outputs[key] = ordered("Cache." + key, range(8))
        if n != 25:
            records = column("Indexer.Post.record")
            rows = column("Indexer.Post.wrow")
            (result,) = column("Indexer.W.result").values()
            q, w = {}, {}
            for token in range(8):
                for stripe in range(15):
                    c = 36 * (token // 2) + 3 * (token % 2) + stripe // 5 + 6 * (stripe % 5)
                    if c in records:
                        q[token, stripe] = records[c]
                        w[token, stripe] = result.slice(token * 64, 64) if c == result.core else rows[c]
            stages["index"] = dict(
                scan_q=q, scan_w=w, record=tuple(records.values()), wrow=tuple(rows.values()), result=(result,)
            )
        layer.outputs["window"] = ordered("Window", sorted(FA))
        gates = ffn.expert_owners(placement=sites.get("gate"))
        experts = ffn.expert_owners(placement=sites.get("ffn"))
        stages["gate"] = dict(owners=gates)
        stages["ffn"] = dict(owners=experts)
        scores = tuple(column("Gate.selection").values())
        stages["experts"] = dict(
            selection=scores,
            pair=ordered("Gate.pair", gates[:90:30]),
            dispatch=tuple(
                model.rows[n, "Gate.dispatch.shared" if slot == 3 else "Gate.dispatch.routed", gates[r]]
                for slot, ranks in enumerate(ffn.EXPERT_UP)
                for r in ranks
            ),
            output=ordered("FFN.output.routed", experts[:90:30]) + ordered("FFN.output.shared", experts[90:91]),
        )
        layer.outputs.update(ffn.expert_outputs(stages["experts"]))
        for slot in range(4):
            if slot == 3:
                roots = ordered("FFN.local.shared", experts[80:])
            else:
                roots = tuple(ep.slice(slot * 2048, 2048) for ep in ordered("FFN.local.routed", experts[:80]))
            layer.outputs[f"slot{slot}_result"] = roots
    binding.outputs = binding.layers[20].outputs


# ── Private Implementation ────────────


def _bf16(values):
    if values.dtype == np.uint16:
        return values.astype("<u2", copy=False).tobytes()
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return np.where(bits & 0x7F800000 == 0x7F800000, bits >> 16, rounded).astype("<u2").tobytes()


def _geometry(col):
    if col.name == "fa_length":
        return (col.size,), (1,)
    shape = col.shape
    strides = tuple(prod(shape[k + 1 :]) for k in range(len(shape)))
    if len(col.layers) > 1 or not shape:
        return (len(col.layers), *shape), (col.stride // get_element_size(col.dtype), *strides)
    return shape, strides


def _write_layout(path, model):
    """Describe typed parent allocations, participating layers and per-stage byte extents."""

    def array(numbers):
        return "{" + ",".join(map(str, numbers)) + "}"

    with path.open("w") as out:
        print("#pragma once\nnamespace dsv41::c1_chain {", file=out)
        print("constexpr unsigned Transform =", model.transform, ";", file=out)
        print("constexpr bool Remapped =", str(model.remapped).lower(), ";", file=out)
        print("constexpr unsigned External =", 1 + len(model.columns), ";", file=out)
        print("constexpr Deployment Layers[] = {", file=out)
        for n, (query, kv, pack) in model.projections.items():
            start = model.start
            sites = model.placements.get(n, {})
            deployments = tuple(array(sites.get(stage, CORES)) for stage in STAGES)
            print(
                array((n, start, array(query), array(kv), array(pack), *deployments, *model.groups[n])) + ",", file=out
            )
        print("};", file=out)
        print("constexpr Column Columns[] = {", file=out)
        for col in model.columns:
            shape, strides = _geometry(col)
            mask = sum(1 << n for n in col.layers if n >= 0)
            print(
                array(
                    (
                        f'"{col.name}"',
                        col.core,
                        f"TensorArgType::{col.tag.name}",
                        f"DataType::{col.dtype.name}",
                        f"{mask}ull",
                        len(shape),
                        array(shape),
                        array(strides),
                        col.size,
                    )
                )
                + ",",
                file=out,
            )
        print("};\nconstexpr Segment Segments[] = {", file=out)
        for n, stage, core, weight, offset, size in model.segments:
            print(array((n, f'"{stage}"', core, int(weight), offset, size)) + ",", file=out)
        print("};\n}", file=out)
