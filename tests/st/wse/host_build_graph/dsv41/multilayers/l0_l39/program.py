# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One resident forty-layer graph with an optional three-layer Target readout."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from typing import NamedTuple

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, TaskArgs, get_element_size
from simpler.task_interface import DataType as T
from simpler.task_interface import TensorArgType as Tag
from simpler.wse import SramBinding
from simpler.wse._arena import build_hbg_callable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ...layers.l0_swa import program as swa
from ...layers.l2_c2_full import program as c2_full
from ...layers.l3_c2_reuse import program as c2_reuse
from ...layers.l20_c1_full import program as c1_full
from ...layers.l24_c1_reindex import program as c1_reindex
from ...layers.l25_c1_reuse import program as c1_reuse
from ...operators.c1_compressor import program as c1
from ...operators.c2_compressor import program as c2
from ...operators.dspark_target_hidden import program as hidden
from ...operators.engram import program as engram
from ...operators.ffn import program as ffn
from ...operators.hc_ffn import program as hc_ffn
from ...operators.indexer_k import program as key
from ...operators.indexer_qw import program as index
from ...operators.mla_prolog import program as mla
from ...operators.retrieval import program as scan
from ...operators.sparse_attn import program as fa
from .. import VARIANTS, ProgramKernels, require_variants, stage_column, write_variants

CORES = tuple(30 * q + i for q in range(4) for i in range(30))
DENSE = tuple(30 * (r % 4) + r // 4 for r in range(80))
FA = tuple(30 * (t // 2) + 3 * (t % 2) + h + 6 * lane for t in range(8) for h in range(2) for lane in range(5))
POOL_BYTES = 43392

# ── Program Build ─────────────────────


def build(model):
    """Compile the layout for this placement. No parameter data or predecessor lists enter the binary."""
    root = model.root
    root.mkdir(parents=True, exist_ok=True)
    variants = {step.layer: VARIANTS[step.family] for step in model.steps}
    _write_layout(root / "backbone_layout.h", model, variants)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(source), build_dir=str(root), extra_include_dirs=[str(root)]
    )
    kernels = _children(root, tuple(variants.values()), model.capture, model.engram)
    return build_hbg_callable(
        pools=[(core, POOL_BYTES) for core in CORES],
        signature=model.signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=require_variants(kernels, variants.values()),
    )


# ── Resource Planning ─────────────────


class Step(NamedTuple):
    layer: int
    family: str
    cache: int | None
    selection: int | None


def schedule():
    steps = [Step(n, "swa", None, None) for n in range(2)]
    for n in range(2, 20):
        full = 2 + (n - 2) // 6 * 6
        steps.append(Step(n, "c2_full" if n == full else "c2_reuse", full, full))
    for n in range(20, 40):
        scan = n // 4 * 4
        family = "c1_full" if n == 20 else "c1_reindex" if n == scan else "c1_reuse"
        steps.append(Step(n, family, 20, scan))
    return tuple(steps)


def _pack(layer):
    # WO rotates the last six pack ranks in each reticle. Query and KV follow the scan placement.
    row = (*range(20, 30), *(10 + (j + 3 * layer) % 10 for j in range(6)))
    return tuple(30 * q + c for q in range(4) for c in row)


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


def _specs(long_history):
    """Entry order, single-row geometry and non-contiguous row pitches in bytes."""
    i, m, o = Tag.INPUT, Tag.INOUT, Tag.OUTPUT_EXISTING
    u, f, w = T.UINT8, T.FLOAT32, T.UINT32
    yield "Window", m, u, (256, 544)
    yield "layer_workspace", m, u, ()
    yield "K221.gather_mask", m, w, ()
    yield "HCQA.work", m, u, (215040,)
    yield "QKV.query", o, u, (8192,)
    yield "QKV.kv", m, u, (70720,), 70784
    yield "Window.shard", o, u, (136,), 256
    for name, size in (
        ("HCFFN.post_z", 4096),
        ("HCFFN.xffn", 1024),
        ("HCFFN.ffn_coeff", 768),
        ("Combine.landing", 1024),
        ("Combine.x", 4096),
        ("Combine.pre_mix", 128),
        ("Capture.F", 1024),
    ):
        yield name, o, u, (size,)
    yield "first.x", i, u, (4096,)
    yield "first.pre_mix", i, u, (128,)
    yield "Combine.remote", i, u, (3072,)
    yield "rotation", i, u, (2048,)
    yield "ModelWeights", i, u, ()
    for j in range(3):
        yield f"Gate.requests[{j}]", i, u, (2 if j < 2 else 1, 8)
        if j < 2:
            yield f"Gate.external_q[{j}]", i, u, (j + 1, 5120)
            yield f"Gate.external_s[{j}]", i, u, (j + 1, 160)
    yield "Gate.selection", o, u, (48,)
    yield "Gate.dispatch.shared", m, u, (84616,)
    yield "FFN.packed.routed", o, u, (3, 1024)
    yield "FFN.packed.shared", o, u, (2048,)
    yield "Engram.image_mask", i, u, (8,), 64
    for name, size in (
        ("windows", 32),
        ("multipliers", 32),
        ("buckets", 96),
        ("offsets", 96),
        ("count", 4),
        ("table_ids", 192),
    ):
        yield "Engram." + name, i, u, (size,)
    yield "Indexer.QB.sine", i, u, (4096,)
    yield "Indexer.QB.cosine", i, u, (4096,)
    yield "Indexer.Post.angles", i, u, (512,)
    yield "Indexer.Post.record", o, u, (2176,)
    yield "Indexer.W.result", o, u, (512,)
    yield "Indexer.Post.wrow", o, u, (64,)
    yield "C2.rotation", i, f, (64,)
    yield "C2.carry", i, f, (2, 512)
    yield "C2.kg", m, f, (2, 8, 512)
    yield "C2.sin", i, f, (4, 64)
    yield "C2.cos", i, f, (4, 64)
    yield "C2.records", o, u, (4, 68), 384
    yield "C1.rotation", i, f, (64,)
    yield "C1.sin", i, f, (8, 64)
    yield "C1.cos", i, f, (8, 64)
    yield "K.X", m, u, (16384,)
    for pages in (1, 6) if long_history else (1,):
        suffix = ".long" if pages == 6 else ""
        yield "Cache.split_k" + suffix, m, u, (128 * pages, 64)
        yield "Cache.split_s" + suffix, m, u, (128 * pages, 4)
        yield "Cache.combined_k" + suffix, m, u, (16 * pages, 544)
        yield "Cache.split_pages" + suffix, i, u, (4 * pages,), 128
        yield "Cache.combined_pages" + suffix, i, w, (pages,), 128
    yield "Cache.main_pages", i, w, (2,), 128
    if long_history:
        yield "Cache.main_pages.long", i, w, (6,), 128
    yield "fa_result", o, u, (32768,)
    yield "fa_records", o, u, ()
    yield "fa_length", o, u, (4,)
    yield "fa_meta", i, T.UINT64, (8,)
    yield "fa_mask", i, u, (512,)
    yield "swa_pos", i, T.INT32, ()
    yield "page_pos", i, u, (512,)
    yield "FA.pages", i, u, (4,)
    if long_history:
        yield "FA.pages.long", i, u, (24,)
    yield "Scan.pages.C2", i, u, (4,)
    yield "Scan.pages.C1", i, u, (4,)
    if long_history:
        yield "Scan.pages.C1.long", i, u, (24,)
    yield "C2.root", m, u, (2052,)
    yield "C2.fa", m, u, (2052,)
    yield "C1.candidate", m, u, (8196,)
    yield "C1.fa", o if long_history else m, u, (2052,)
    yield "slots", i, w, (8,)


def _order(name):
    if name in (
        "HCQA.work",
        "Gate.selection",
        "Engram.image_mask",
        "first.x",
        "first.pre_mix",
        "Capture.F",
    ) or name.startswith(("HCFFN.", "Combine.")):
        return DENSE
    if name == "QKV.kv":
        return tuple(30 * (k % 4) + 20 + k // 4 for k in range(40))
    if name.startswith(("fa_", "FA.pages")) or name in ("swa_pos", "page_pos"):
        return FA
    if name.startswith(("Gate.", "FFN.")):
        owners = ffn.expert_owners()
        if name.startswith("Gate.dispatch"):
            return tuple(owners[j] for group in ffn.EXPERT_UP for j in group)
        return owners
    return CORES


def _column(name, core, tag, dtype, shape, rows, long_history, pitch=None):
    if name == "fa_records":
        shape = (128 if long_history else 9 + FA.index(core) // 10, 320)
        pitch = (prod(shape) + 127) // 128 * 128
    if name == "swa_pos":
        shape = (26 if FA.index(core) % 5 <= 2 else 25,)
    if name == "Scan.pages.C1" and long_history and core % 30 in (26, 29):
        shape = (8,)
    if name.startswith("Cache.main_pages") and core == 6:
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
    return Column(name.removesuffix(".long"), core, tag, dtype, shape, pitch, tuple(rows), data)


# ── Request Preparation ───────────────


def _layer(batch, step, sample, remote, table, capture):
    n = step.layer
    if sample.options["layer"] != n or remote.shape != (8, 3, 5120):
        raise ValueError(f"invalid L{n} sample or remote expert returns")
    inputs = dict(
        vars(sample),
        graph_inputs=True,
        rotated_wo=True,
        publish_layer_output=True,
        pack_cores=_pack(n),
        compensated_wq_b=n >= 2,
    )
    if table is not None:
        inputs["attention"] = dict(sample.attention, table=table)
    if n < 2:
        fields, plans, query, kv = swa.graph_fields(inputs)
    elif step.family == "c2_full":
        fields, plans, query, kv = c2_full.graph_fields(inputs)
    elif n < 20:
        fields, plans, query, kv = c2_reuse.graph_fields(inputs)
    elif n == 20:
        fields, plans, query, kv = c1_full.prepare_in_graph(batch, inputs)
    elif step.family == "c1_reindex":
        fields, plans, query, kv = c1_reindex.prepare_in_graph(batch, inputs)
    else:
        fields, plans, query, kv = c1_reuse.prepare_in_graph(batch, inputs)

    # K26 consumes the same rotation bytes on every additional pack owner.
    rotation = fields["rotation"]
    for core in inputs["pack_cores"]:
        rotation.setdefault(core, next(iter(rotation.values())))

    # Only L0 needs external activations. Every other layer takes the previous Combine, including L24.
    if not n:
        x, mix = sample.front[0][:2]
        fields["first.x"] = {c: _bf16(x[..., r * 64 : r * 64 + 64]) for r, c in enumerate(DENSE)}
        fields["first.pre_mix"] = dict.fromkeys(DENSE, np.asarray(mix, dtype="<f4").tobytes())
    fields["Combine.remote"] = {c: _bf16(remote[..., r * 64 : r * 64 + 64]) for r, c in enumerate(DENSE)}
    for name in ("Combine.landing", "Combine.x", "Combine.pre_mix"):
        fields[name] = dict.fromkeys(DENSE)
    if capture and n in hidden.FEATURE_LAYERS:
        fields["Capture.F"] = dict.fromkeys(DENSE)

    def physical(rows, count):
        if len(rows) != 4 or any(len(row) != count for row in rows):
            raise ValueError(f"invalid L{n} projection")
        return tuple(30 * q + rows[q][r] for r in range(count) for q in range(4))

    return fields, plans, (physical(query, 16), physical(kv, 10), inputs["pack_cores"])


def _columns(model, fields, plans):
    columns = []
    for name, tag, dtype, shape, *pitch in _specs(model.long_history):
        if name in ("ModelWeights", "layer_workspace"):
            for core in CORES:
                data = stage_column(
                    model.budgets,
                    plans,
                    core,
                    name == "ModelWeights",
                    ffn.COMBINE_WORKSPACE_BYTES if core in DENSE else 0,
                )
                columns.append(Column(name, core, tag, dtype, (len(data),), len(data), (-1,), data))
            continue
        by_core = fields.pop(name, {})
        for core in _order(name):
            if core in by_core:
                columns.append(_column(name, core, tag, dtype, shape, by_core.pop(core), model.long_history, *pitch))
        if by_core:
            raise ValueError(f"unexpected {name} owners {tuple(by_core)}")
    if fields:
        raise ValueError(f"unbound graph fields {tuple(fields)}")
    count = len(model.caches) + len(columns)
    expected = {40: 2631 + 80 * model.capture, 7: 2601, 6: 3096}[len(model.steps)]
    if len(model.steps) == 40 and not model.engram:
        expected -= 104
    if count != expected:
        raise ValueError(f"backbone expected {expected} fields, got {count}")
    if columns[360 - len(model.caches)].name != "QKV.query":
        raise ValueError("unexpected backbone QKV column")
    return columns


def _validate_index(step, sample, long_history):
    if step.family in ("c1_full", "c1_reindex") and index.transform_mode(sample.options):
        raise ValueError("Backbone requires direct C1 index quantization")
    n = step.layer
    if n >= 2 and sample.options["index_start"] != (1 if n < 20 else 640 if long_history else 8):
        raise ValueError(f"invalid L{n} index start")


def _prepare(batch, model, samples, boundary):
    fields = defaultdict(lambda: defaultdict(dict))
    plans = {}
    tables = {}
    memory = batch.worker.device_memory()
    for step, (sample, remote) in zip(model.steps, samples, strict=True):
        n = step.layer
        if not n and boundary is not None:
            x, mix = boundary
            if x.shape != (8, 4, 5120) or mix.shape != (8, 4):
                raise ValueError("invalid embedded L0 input")
            operands, gamma = sample.front
            sample = replace(sample, front=((x, mix, *operands[2:]), gamma))
        _validate_index(step, sample, model.long_history)
        # The physical history and its logical page map have one producer, even on a rescan.
        if step.cache == n:
            values = sample.attention
            pool = np.ascontiguousarray(values["pool"])
            table = np.array(values["table"], copy=True)
            pages = 6 if model.long_history and n == 20 else 2
            if (
                pool.dtype != np.uint8
                or pool.shape != (128 * pages, 320)
                or table.shape != (pages,)
                or sorted(table) != list(range(pages))
            ):
                raise ValueError(f"invalid L{n} compressed pool or page permutation")
            address = memory.get_base_addr(memory="global") + ((2048 + n) << 20)
            if address.nbytes < pool.nbytes:
                raise MemoryError("compressed pool exceeds GM")
            model.caches[n] = Endpoint(address, pool.nbytes, 0, 0, model.device)
            model.pool_data[n] = pool
            model.pool_updates.extend(key.compressor_rows(address, len(pool), table, sample.options))
            tables[n] = table
            if n == 20:
                basis = index.index_cache_basis(sample.options)
                split_pages = np.array(sample.index["history"][0], copy=True)
        if step.family == "c1_reindex":
            index.require_index_cache_basis(basis, sample.options)
            # Only the split page order travels with the borrowed K/S storage.
            history = (split_pages, *sample.index["history"][1:])
            sample = replace(sample, index=dict(sample.index, history=history))
        data, plans[n], model.projections[n] = _layer(
            batch, step, sample, remote, tables.get(step.cache), model.capture
        )
        if "Engram.image_mask" in data:
            if n not in (1, 14):
                raise ValueError("Engram rows require L1 or L14")
            model.engram.add(n)
        if step.selection == n:
            model.scans.add(n)
        for field, rows in data.items():
            name = "FA.pages" if field in ("FA.pages.C1", "FA.pages.C2") else field
            if model.long_history and (
                (n == 20 and name.startswith("Cache."))
                or (n >= 20 and name == "FA.pages")
                or (n > 20 and name == "Scan.pages.C1")
            ):
                name += ".long"
            for core, value in rows.items():
                fields[name][core][n] = value
    model.pool_generation = key.CacheGeneration(model.worker, _pool_regions(model)).reserve(batch)
    model.columns = _columns(model, fields, plans)
    del fields, plans
    _allocate(batch, model)


def _allocate(batch, model):
    memory = model.worker.device_memory()
    windows = {c: memory.get_base_addr(coreid=c) for c in CORES}
    spans = defaultdict(list)
    priority = ("layer_workspace", "ModelWeights", "Combine.x", "Combine.pre_mix", "Capture.F")
    # Physical allocation order is independent of the external signature.
    for col in sorted(model.columns, key=lambda x: priority.index(x.name) if x.name in priority else len(priority)):
        core = col.core
        addresses = memory.alloc_local((core,), shape=(col.size,), dtype=T.UINT8)
        batch.callback(memory.free_local, addresses)
        (address,) = addresses
        offset = address.base - windows[core].base
        if offset < 0 or offset % 128 or address.nbytes != col.size:
            raise ValueError("invalid SRAM column allocation")
        if (
            col.name == "layer_workspace"
            and core in DENSE
            and offset + ffn.COMBINE_WORKSPACE_BYTES * len(model.steps) > 1 << 32
        ):
            raise MemoryError("Combine notification offsets exceed the 32-bit notification field")
        spans[core].append((offset, offset + (col.size + 127) // 128 * 128))
        register = {Tag.INPUT: batch.input, Tag.OUTPUT_EXISTING: batch.output, Tag.INOUT: batch.workspace}[col.tag]
        register(address.tensor((col.size,), T.UINT8), address=address, core=core, child=0, data=col.payload)
        col.payload = None
        shape, strides = _geometry(col)
        col.tensor = address.tensor(shape, col.dtype, strides)
        size = prod(col.shape) * get_element_size(col.dtype)
        for j, n in enumerate(col.layers):
            if n != -1:
                model.rows[n, col.name, core] = Endpoint(address + j * col.stride, size, 0, core, model.device)
    for core, intervals in spans.items():
        high = 0
        for start, end in sorted(intervals):
            if start < high or end + POOL_BYTES > windows[core].nbytes:
                raise MemoryError(f"Core {core} application columns overlap or exceed SRAM")
            high = end
        model.peak_bytes[core] = high + POOL_BYTES + (160 << 20) - windows[core].nbytes
    for n, ep in model.caches.items():
        model.args.add_tensor(ep.address.tensor(model.pool_data[n].shape, T.UINT8), Tag.INOUT)
        model.signature.append(D.INOUT)
    for col in model.columns:
        model.args.add_tensor(col.tensor, col.tag)
        model.signature.append({Tag.INPUT: D.IN, Tag.OUTPUT_EXISTING: D.OUT, Tag.INOUT: D.INOUT}[col.tag])


# ── Execution ─────────────────────────


@contextmanager
def deploy(worker, samples, *, device_ids, build_dir, dispatch_dir=None, boundary=None, capture_hidden=False):
    """Hold the registration, all cache generations and each local column through terminal readback."""
    model = Backbone(worker, device_ids, build_dir, capture_hidden)
    config = CallConfig()
    if dispatch_dir is not None:
        config.output_prefix = str(dispatch_dir)
    key.require_available(worker)
    with SramBinding(worker) as batch:
        _prepare(batch, model, samples, boundary)
        program = build(model)
        model.handle = worker.register(program)
        batch.callback(model.retire)
    failed = True
    owner = model.pool_generation
    try:
        _publish_pools(model)
        if owner is not None:
            owner.begin(worker, 0, model.pool_updates)
        run = batch.launch(model.handle, model.args, config)
        try:
            batch.wait(run, timeout=1200)
        except TimeoutError:
            if run.finalized:
                raise
            batch.wait(run, timeout=1200)
        if not run.finalized:
            raise RuntimeError("backbone wait did not finalize its Run")
        if owner is not None:
            owner.complete(worker, revision=0)
        model.run = run
        yield model
        failed = False
    finally:
        # Preserve the submit, wait or readback error if retirement also fails.
        model.closed = True
        try:
            batch.close()
        except BaseException:
            if model.handle is not None:
                worker._dsv41_pending = (batch, model.handle)
            if not failed:
                raise
        else:
            # A safe close also confirms a refused launch or terminal failure.
            if owner is not None and owner.pending:
                owner.complete(worker, revision=0, error=True)
        if not failed and model.retirement_error is not None:
            raise model.retirement_error


# ── Results ───────────────────────────


class Backbone:
    def __init__(self, worker, device_ids, root, capture):
        self.worker = worker
        self.device = worker._config.get("device_id", 0)
        if isinstance(device_ids, int):
            device_ids = (device_ids,)
        if worker.level != 2 or (device_ids is not None and tuple(device_ids) != (self.device,)):
            raise ValueError("expected one L2 Worker and its executing device")
        self.root = Path(root)
        self.steps = schedule()
        layers = tuple(s.layer for s in self.steps)
        self.long_history = layers == (0, 2, 20, 24, 36, 37)
        if layers != tuple(range(40)) and not (
            self.long_history and not capture or layers == (0, 2, 20, 36, 37, 38, 39) and capture
        ):
            raise ValueError("invalid backbone layer sequence")
        self.capture = capture
        self.engram = set()
        self.caches = {}
        self.pool_data = {}
        self.pool_generation = None
        self.pool_updates = []
        self.scans = set()
        self.rows = {}
        self.budgets = []
        self.projections = {}
        self.peak_bytes = {}
        self.signature = []
        self.args = TaskArgs()
        self.run = None
        self.handle = None
        self.retirement_error = None
        self.closed = False

    def retire(self):
        self.closed = True
        handle, self.handle = self.handle, None
        if handle is None:
            return
        try:
            self.worker.unregister(handle)
        except BaseException as error:
            lost = getattr(self.worker, "_dsv41_lost_registration", [])
            lost.append((handle, type(error).__name__, str(error)))
            self.worker._dsv41_lost_registration = lost
            self.retirement_error = error

    def endpoints(self, n, name, cores=DENSE):
        if self.closed or self.run is None or not self.run.finalized:
            raise ValueError("backbone rows require a live completed Run")
        return tuple(self.rows[n, name, c] for c in cores)

    def target_outputs(self):
        if not self.capture or self.steps[-1].layer != 39 or hidden.FEATURE_LAYERS != (36, 37, 38):
            raise ValueError("missing completed DSpark Target outputs")

        def collect(n, name):
            shards = []
            for ep in self.endpoints(n, name):
                bits = np.frombuffer(_read(self.worker, ep), "<u2").astype("<u4")
                shards.append((bits << 16).view("<f4").reshape(8, -1, 64))
            return np.concatenate(shards, axis=2)

        x = collect(39, "Combine.x")
        pre = np.frombuffer(_read(self.worker, self.endpoints(39, "Combine.pre_mix")[0]), "<f4").reshape(8, 4).copy()
        features = np.concatenate([collect(n, "Capture.F")[:, 0] for n in hidden.FEATURE_LAYERS], axis=1)
        return x, pre, features


# ── Private Implementation ────────────


def _bf16(values):
    if values.dtype == np.uint16:
        return values.astype("<u2", copy=False).tobytes()
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return np.where(bits & 0x7F800000 == 0x7F800000, bits >> 16, rounded).astype("<u2").tobytes()


def _read(worker, ep):
    host = worker.create_buffer(ep.nbytes)
    try:
        worker.copy_from(host, ep.address, nbytes=ep.nbytes)
        return bytes(host.host_view()[: ep.nbytes])
    finally:
        worker.release_buffer(host)


def _pool_regions(model):
    return tuple(key.region(f"L{n} compressed cache", ep.address, ep.nbytes) for n, ep in model.caches.items())


def _publish_pools(model):
    owner = model.pool_generation
    if owner is None and not model.caches:
        return
    targets = _pool_regions(model)
    if owner is None or targets != owner.regions or model.caches.keys() != model.pool_data.keys():
        raise ValueError("changed compressed pool destinations")
    transfers = [(n, ep.address, model.pool_data[n]) for n, ep in model.caches.items()]
    if any(data.nbytes != target.size for (_, _, data), target in zip(transfers, targets, strict=True)):
        raise ValueError("invalid compressed pool extent")
    with key.cache_uploads(model.worker, targets, owner=owner) as copy:
        for n, address, data in transfers:
            copy(address, data.tobytes())
            del model.pool_data[n]


def _geometry(col):
    if col.name == "fa_length":
        return (col.size,), (1,)
    shape = col.shape
    strides = tuple(prod(shape[k + 1 :]) for k in range(len(shape)))
    if (
        len(col.layers) > 1
        or not shape
        or col.name in ("QKV.query", "Window.shard", "rotation")
        or col.name.startswith("Indexer.")
    ):
        return (len(col.layers), *shape), (col.stride // get_element_size(col.dtype), *strides)
    return shape, strides


def _children(root, variants, capture, lookup):
    compiled = {}
    children = [
        *mla.mla_children(build_dir=root / "mla", managed=True, flash_norm=True, compiled=compiled),
        *c2.c2_children(build_dir=root / "c2", graph=True, compiled=compiled),
        *c1.c1_children(build_dir=root / "c1", compiled=compiled),
        *index.index_children(build_dir=root / "index", mixed=True, compiled=compiled),
        *scan.scan_children(build_dir=root / "scan"),
        *fa.fa_children(build_dir=root / "fa", compiled=compiled),
    ]
    for v in set(variants):
        if v.family == "c2_reuse":
            children.extend(
                fa.fa_children(build_dir=root / "reuse", c2_reuse=True, kernel=v.registrations[134], compiled=compiled)
            )
    if lookup:
        children.extend(engram.engram_children(build_dir=root / "engram"))
    for compensated in sorted({v.compensated_wo for v in variants}):
        ids = next(v.registrations for v in variants if v.compensated_wo == compensated)
        for kid, child in hc_ffn.wo_hc_children(
            build_dir=root / f"wo_{compensated}", compensated_wo_a=compensated, compiled=compiled
        ):
            children.append((ids.get(kid, kid), child))
    for compensated in sorted({v.compensated_ffn for v in variants}):
        group = [v for v in variants if v.compensated_ffn == compensated]
        for kid, child in ffn.expert_children(
            build_dir=root / f"experts_{compensated}", compensated_projection=compensated, keep=True, compiled=compiled
        ):
            children.extend((target, child) for target in sorted({v.registrations.get(kid, kid) for v in group}))
    if capture:
        children.append(hidden.child(root / "target_hidden"))
    return ProgramKernels.build(children, variants, compiled)


def _write_layout(path, model, variants):
    """Describe typed parent allocations, participating layers and per-stage byte extents."""

    def array(numbers):
        return "{" + ",".join(map(str, numbers)) + "}"

    with path.open("w") as out:
        print("#pragma once\nnamespace dsv41::backbone {", file=out)
        print("constexpr bool Capture =", str(model.capture).lower(), ";", file=out)
        print("constexpr unsigned External =", len(model.signature), ";", file=out)
        write_variants(out, variants.values())
        print("constexpr Deployment Layers[] = {", file=out)
        for n, (query, kv, pack) in model.projections.items():
            start = 8 if n < 2 else 1 if n < 20 else 640 if model.long_history else 8
            print(
                array((n, start, f"{variants[n].family}_variant", array(query), array(kv), array(pack))) + ",", file=out
            )
        print("};\nconstexpr unsigned Pools[] =", array(model.caches), ";", file=out)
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
        print("};\nconstexpr StageBudget Budgets[] = {", file=out)
        for n, stage, core, weight, size in model.budgets:
            print(array((n, f'"{stage}"', core, int(weight), size)) + ",", file=out)
        print("};\n}", file=out)
