# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-layer DSpark history and non-causal query layout."""

from math import prod
from pathlib import Path
from typing import NamedTuple

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType, get_element_size
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ...operators.ffn import program as ffn
from ...operators.gate import program as gate
from ...operators.hc_ffn import program as hc_ffn
from ...operators.hc_qa import program as hc_qa
from ...operators.lm_head.program import decode_bf16, encode_bf16, physical_core_words, positions, read_bytes
from ...operators.mla_prolog import program as mla
from ...operators.sparse_attn import program as sparse
from ...operators.window_cache.program import bf16_rotation

ROWS, QUERIES, SHARDS, HIDDEN = 8, 7, 80, 5120
OWNERS = tuple(30 * (o // 30) + o % 30 for o in range(120))
RECEIVERS = tuple(o for o in range(120) if o % 3 != 2)
INPUT, INOUT, OUTPUT = TensorArgType.INPUT, TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING


# ── Program Build ─────────────────────


def attention_children(*, build_dir):
    root = Path(build_dir)
    return [
        *mla.mla_children(build_dir=root / "front", compensated=False, flash_norm=True),
        *mla.history_children("wsesim", root / "front"),
        *sparse.fa_children(build_dir=root / "swa", c2_reuse=False, swa=True, draft=True),
        # The compensated WO variant also uses TwoSum for the 64-rank WO-B sum.
        *hc_ffn.wo_hc_children(build_dir=root / "tail", compensated_wo_a=True),
    ]


def moe_children(*, build_dir):
    return gate.draft_children(build_dir=build_dir) + ffn.draft_children(build_dir=build_dir)


def build_attention(columns, n, *, kernels, build_dir):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    placement = ",".join(map(str, columns.owners))
    (root / "placement.h").write_text(
        f"constexpr std::array<unsigned,120> Placement = {{{placement}}};\n"
        f"constexpr unsigned ValidRows = {valid_length(n)};\n"
    )
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(source), build_dir=root, extra_include_dirs=[str(root)]
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=columns.signature,
        children=kernels,
        binary=binary,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
    )


# ── Resource Planning ─────────────────


def valid_length(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= ROWS:
        raise ValueError("expected 1 to 8 valid rows")
    return int(n)


class Layout(NamedTuple):
    history: np.ndarray
    query: np.ndarray
    visible: np.ndarray


def layout(n):
    """Logical positions before translating through this layer's private slot map."""
    n = valid_length(n)
    start = ROWS + n
    history = np.full(ROWS, -1, np.int32)
    query = np.full(ROWS, -1, np.int32)
    history[:n] = np.arange(ROWS, start)
    query[:QUERIES] = np.arange(start, start + QUERIES)
    visible = np.full((ROWS, 256), -1, np.int32)
    visible[:QUERIES, : start + QUERIES] = np.arange(start + QUERIES)
    for array in (history, query, visible):
        array.flags.writeable = False
    return Layout(history, query, visible)


def map_slots(rows, slots, n):
    """Keep the query tail at physical indices 16..22 for every history length."""
    slots = np.asarray(slots)
    if (
        slots.shape != (23,)
        or slots.dtype.kind not in "iu"
        or len(np.unique(slots)) != 23
        or np.any(slots < 0)
        or np.any(slots >= 256)
    ):
        raise ValueError("Draft requires 23 distinct physical window slots")
    if any(not np.array_equal(x, y) for x, y in zip(rows, layout(n), strict=True)):
        raise ValueError("incorrect Draft history or query positions")
    physical = np.concatenate((slots[: 8 + n], slots[16:]))
    stores = physical[np.maximum(np.r_[rows.history, rows.query], 0)].astype("<u4")
    return stores, sparse.draft_visibility(rows.visible, physical)


def plan_fields(params, rows, n):
    stores, visible = map_slots(rows, params["slots"], n)
    rotation = bf16_rotation(params["rotation"])
    front = (({}, {}, *params["hc"]), params["qa_gamma"])
    query = (tuple(range(16)),) * 4
    inputs = dict(
        front=front,
        options={},
        cache=dict(gamma=params["kv_gamma"]),
        qkv=dict(params["qkv"], rotation=rotation[np.maximum(rows.query, 0)]),
    )
    model, _ = mla.mla_plan(inputs, query, (tuple(range(20, 30)),) * 4)
    hc = hc_qa.hc_qa_request(front)[0]
    tail, _ = hc_ffn.wo_hc_plan(dict(wo=params["wo"], ffn=params["ffn"]), mla.mla_pack_cores(query), placement=OWNERS)
    fa = dict(zip(RECEIVERS, sparse.draft_request(visible, params["sink"]), strict=True))
    weights = []
    for o, core in enumerate(OWNERS):
        t = o % 30
        record = model[core]
        if t < 20:
            record = record[:194176] + tail[core][-33088:] + bytes(64) + record[194176:] + tail[core][:-33088]
        else:
            # History and Query each retain a KV record and a separate normalization vector.
            record = record[:67584] * 2 + record[67584:] * 2
        if o in fa:
            record += fa[o][1]
        weights.append(record)
    return dict(
        model=weights,
        hc=hc,
        fa=fa,
        slots=stores.tobytes(),
        rot_h=rotation[np.maximum(rows.history, 0)].astype("<f4").tobytes(),
        rot_q=inputs["qkv"]["rotation"].astype("<f4").tobytes(),
        window=params["initial"].tobytes(),
        history_slots=params["slots"][: 8 + n],
    )


def model_size(rank):
    t = rank // 4
    return (
        (227328 if t < 20 else 135168)
        + (1892352 if t < 16 else 0)
        + (512 if 20 <= t < 28 else 0)
        + (128 if t % 3 != 2 else 0)
    )


# ── Request Preparation ───────────────


class Columns:
    """Each allocation holds a single field on one core, optionally with a layer axis."""

    def __init__(self, batch, placement=OWNERS):
        self.batch = batch
        self.memory = batch.worker.device_memory()
        self.owners = tuple(placement)
        _, sites = positions(batch.worker, placement=placement)
        self.device = sites[0][2]
        self.ranks = tuple(core for _, core, _ in sites)
        self.args = TaskArgs()
        self.signature = []
        self.layout = []
        self.used = dict.fromkeys(self.owners, 0)

    def add(self, cores, tag, shape, *, dtype=DataType.UINT8, count=1, data=None):
        role = {INPUT: self.batch.input, INOUT: self.batch.workspace, OUTPUT: self.batch.output}[tag]
        width = int(get_element_size(dtype))
        rows = [[] for _ in range(count)]
        for j, core in enumerate(cores):
            dims = shape(j) if callable(shape) else shape
            if isinstance(dims, int):
                dims = (dims,)
            size = prod(dims) * width
            pitch = (size + 127) // 128 * 128 if dtype == DataType.UINT8 else size
            extent = (count - 1) * pitch + size
            buffers = self.memory.alloc_local((core,), shape=(extent,), dtype=DataType.UINT8)
            self.batch.callback(self.memory.free_local, buffers)
            address = buffers[0]
            window = self.memory.get_base_addr(coreid=core)
            start = address.base - window.base
            limit = start + (extent + 127) // 128 * 128
            if start < 0 or limit > window.nbytes:
                raise MemoryError("Draft exceeds application SRAM")
            self.used[core] = max(self.used[core], limit)
            strides = None
            shape_root = dims
            if count > 1:
                if dtype != DataType.UINT8:
                    shape_root = (count, *dims)
                elif tag == OUTPUT and (pitch != size or callable(shape)):
                    shape_root = (count, size)
                    strides = (pitch, 1)
                else:
                    shape_root = (extent,)
            tensor = address.tensor(shape_root, dtype, strides)
            self.args.add_tensor(tensor, tag)
            self.layout.append((core, start, shape_root, dtype, strides, tag))
            self.signature.append({INPUT: D.IN, INOUT: D.INOUT, OUTPUT: D.OUT}[tag])
            for i, row in enumerate(rows):
                addr = address + i * pitch
                value = data(i, j) if callable(data) else data
                role(addr.tensor(dims, dtype), address=addr, child=0, core=core, data=value)
                row.append(Endpoint(addr, size, 0, core, self.device))
        return tuple(tuple(row) for row in rows)


def bind_attention(c, plans):
    """E0..2319 or E440..2295 plus the three late delivery columns."""
    count = len(plans)
    b, r = c.owners, c.ranks
    d, q, v, k = r[:80], r[:64], r[80:], r[80:112]
    a = tuple(b[o] for o in RECEIVERS)
    layers = [dict(history_slots=p["history_slots"]) for p in plans]

    def field(name, cores, tag, shape, data=None, dtype=DataType.UINT8):
        parts = c.add(cores, tag, shape, count=count, data=data, dtype=dtype)
        for layer, row in zip(layers, parts, strict=True):
            layer[name] = row

    field("window", a, INOUT, (256, 544), lambda i, j: plans[i]["window"])
    field("history_cache", b, INOUT, 24576, 0)
    field("query_cache", b, INOUT, 24576, 0)
    field("query_workspace", b, INOUT, 100352, 0)
    field("hidden_workspace", b, INOUT, 4096, 0)
    field("history_workspace", r, INOUT, 2048, 0)
    field("compact", a, OUTPUT, (32, 512), dtype=DataType.BFLOAT16)
    if count == 1:
        for key, size in (("x", 4096), ("mix", 128), ("c", 1024)):
            field(key, d, INPUT, size)
        field("slots", a, INPUT, (16,), lambda i, j: plans[i]["slots"], DataType.UINT32)
    field("hc", d, INOUT, 215040, lambda i, j: plans[i]["hc"][30 * (j % 4) + j // 4])
    field("qa", d, OUTPUT, 132)
    field("kv_h", v, INOUT, 70720, 0)
    field("kv_q", v, INOUT, 70720, 0)
    field("q17", q, OUTPUT, (8, 512), dtype=DataType.BFLOAT16)
    field("sh_h", k, INOUT, 136, 0)
    field("sh_q", k, INOUT, 136, 0)
    field("fa", a, INOUT, lambda j: 282752 if RECEIVERS[j] % 30 < 6 else 209024, 0)
    field("pack", q, INOUT, 41984, 0)
    field("pack_workspace", q, INOUT, 65536, 0)
    field("wo_workspace", d, INOUT, lambda j: 313344 if j < 64 else 149504, 0)
    field("wo_y", d, OUTPUT, (8, 64), dtype=DataType.BFLOAT16)
    field("hc_workspace", d, INOUT, 65536, 0)
    field("post_z", d, OUTPUT, (8, 4, 64), dtype=DataType.BFLOAT16)
    field("xffn", d, OUTPUT, (8, 64), dtype=DataType.BFLOAT16)
    field("ffn_coeff", d, OUTPUT, (8, 24), dtype=DataType.FLOAT32)
    field("hist_dst", v, OUTPUT, 2048)
    return layers


def bind_delivery(c, count):
    c.add(c.ranks[:64], OUTPUT, 10560, count=count)
    c.add(c.ranks[80:], OUTPUT, 2048, count=count)
    c.add(c.owners[2::3], INOUT, (2,), count=count, dtype=DataType.UINT32, data=0)


def bind_request(c, plans):
    count = len(plans)
    receivers = tuple(c.owners[o] for o in RECEIVERS)
    if count > 1:
        c.add(receivers, INPUT, (16,), dtype=DataType.UINT32, count=count, data=lambda i, j: plans[i]["slots"])
    for key, cores in (("rot_h", c.ranks[80:112]), ("rot_q", c.ranks[80:112]), ("rot_q", c.ranks[:64])):
        c.add(cores, INPUT, (8, 32, 2), dtype=DataType.FLOAT32, count=count, data=lambda i, j, k=key: plans[i][k])
    c.add(
        receivers,
        INPUT,
        lambda j: 680 if RECEIVERS[j] % 30 < 18 else 676,
        count=count,
        data=lambda i, j: plans[i]["fa"][RECEIVERS[j]][0],
    )


def prepare_attention(batch, n, params, placement):
    c = Columns(batch, placement)
    plan = plan_fields(params, layout(n), n)
    (layer,) = bind_attention(c, [plan])
    bind_delivery(c, 1)
    bind_request(c, [plan])
    c.add(c.ranks, INPUT, model_size, data=lambda i, r: plan["model"][30 * (r % 4) + r // 4])
    if c.args.tensor_count() != 2648:
        raise ValueError("invalid Draft Attention signature")
    return c, layer


def prepare_moe(batch, post_z, xffn, ffn_coeff, binding):
    """Join public HC outputs to this layer's Gate and FFN workspaces."""
    require_worker(batch.worker)
    cores = binding["cores"]
    device = batch.worker._config.get("device_id", 0)
    root = []
    bind = ffn.bind_draft_shards(batch, binding, root)
    bind(("selected", "dispatch"), (8 * 24, 40), batch.output)
    bind(("packed",), lambda r: (8 * 5280 if r < 60 else 64,), batch.output)
    bind(("hidden", "down"), (2 * 8 * (2304 + 72), 2 * 1024), batch.output)
    bind(("x", "pre_mix"), (4096, 128), batch.output)
    bind(("gate_workspace",), (128 * 1024,), batch.workspace, 0)
    bind(("ffn_workspace",), (64 * 1024,), batch.workspace, 0)
    for name, value, shape, size in (
        ("post_z", post_z, (8, 4, HIDDEN), 4096),
        ("xffn", xffn, (8, HIDDEN), 1024),
        ("ffn_coeff", ffn_coeff, (8, 24), 768),
    ):
        if isinstance(value, tuple):
            if len(value) != SHARDS or any(
                ep.nbytes != size or ep.child or ep.core != core or ep.device_id != device
                for ep, core in zip(value, cores, strict=True)
            ):
                raise ValueError(f"Draft MoE invalid resident {name} shard")
            binding[name] = value
            root.append(value)
        elif value.shape != shape:
            raise ValueError(f"Draft MoE invalid {name} shape")
        elif name == "ffn_coeff":
            bind((name,), (size,), batch.input, value.astype("<f4", copy=False).tobytes())
        else:
            bind((name,), (size,), batch.input, lambda r, v=value: encode_bf16(v[..., 64 * r : 64 * (r + 1)]))
    binding["root"] = (*root, *binding["inputs"])
    return binding


def moe_arguments(binding):
    args = TaskArgs()
    directions = (TensorArgType.OUTPUT_EXISTING,) * 4 + (TensorArgType.INOUT,) * 2 + (TensorArgType.INPUT,) * 6
    for group, tag in zip(binding["root"], directions, strict=True):
        for ep in group:
            args.add_tensor(ep.tensor(), tag)
    for word in physical_core_words(binding["cores"]):
        args.add_scalar(word)
    args.add_scalar(binding["local"])
    args.add_scalar(binding["requests"])
    if args.tensor_count() != 960 or args.scalar_count() != 12:
        raise ValueError("invalid Draft MoE signature")
    return args


# ── Execution ─────────────────────────


def require_worker(worker):
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed Draft reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unresolved Draft registration requires Worker teardown")


def close_batch(batch, handle, *, failed=False):
    worker = batch.worker
    if getattr(worker, "_dsv41_pending", None) is not None:
        return
    try:
        batch.close()
    except BaseException:
        worker._dsv41_pending = (batch, handle)
        if not failed:
            raise


class DraftRegistration:
    """A standalone call retires with its batch. A three-layer deployment owns multiple batches."""

    def __init__(self, worker, chip):
        require_worker(worker)
        self.worker = worker
        self.handle = worker.register(chip)
        self.error = None

    def retire(self):
        if self.error is not None or getattr(self.worker, "_dsv41_pending", None) is not None:
            return
        try:
            self.worker.unregister(self.handle)
        except BaseException as error:
            lost = getattr(self.worker, "_dsv41_lost_registration", [])
            lost.append((self.handle, type(error).__name__, str(error)))
            self.worker._dsv41_lost_registration = lost
            self.error = error

    def finish(self, batch, *, failed=False):
        close_batch(batch, self.handle, failed=failed)
        if self.error is not None and not failed:
            raise self.error


def run_moe(worker, program, post_z, xffn, ffn_coeff, *, inputs, observe=False, config=None, placement=None):
    require_worker(worker)
    with SramBinding(worker) as batch:
        fields = ffn.prepare_draft_inputs(batch, inputs, placement=placement)
        binding = prepare_moe(batch, post_z, xffn, ffn_coeff, fields)
        args = moe_arguments(binding)
        registration = DraftRegistration(worker, program)
        batch.callback(registration.retire)
    try:
        run = batch.launch(registration.handle, args, config)
        try:
            batch.wait(run, timeout=1200)
        except TimeoutError:
            if run.finalized:
                raise
            batch.wait(run, timeout=1200)
        result = collect_moe(worker, binding, observe=observe)
    except BaseException:
        registration.finish(batch, failed=True)
        raise
    registration.finish(batch)
    return result


# ── Results ───────────────────────────


def collect_attention(worker, binding, *, diagnostics=False):
    """Read only retained observations after the complete graph has retired."""
    window = binding["window"][0]
    result = _read(worker, window, "u1", (256, 544))
    output = dict(window=result, history=result[binding["history_slots"]])
    if diagnostics:

        def shards(key, shape):
            return np.concatenate([_read(worker, ep, "bf16", shape) for ep in binding[key]], axis=-1)

        heads = [ep.slice(249984, 32768) for j, ep in enumerate(binding["fa"]) if RECEIVERS[j] % 30 < 6]
        output.update(
            swa=np.stack([_read(worker, ep, "bf16", (32, 512)) for ep in heads]).reshape(8, 64, 512),
            wo=shards("wo_y", (8, 64)),
            attention_coeff=_read(worker, binding["hc"][0].slice(48832, 768), "<f4", (8, 24)),
            post_z=shards("post_z", (8, 4, 64)),
            xffn=shards("xffn", (8, 64)),
            ffn_coeff=_read(worker, binding["ffn_coeff"][0], "<f4", (8, 24)),
        )
    return output


def collect_moe(worker, binding, *, observe=False, boundary=True, summary_only=False):
    def read(field, rank=0):
        ep = binding[field][rank]
        return read_bytes(worker, ep.address, ep.nbytes)

    selected = read("selected")
    choices = np.frombuffer(selected, "<i4").reshape(8, 6)[:, :3]
    weights = np.frombuffer(selected, "<f4").reshape(8, 6)[:, 3:]
    for chosen, returned in zip(choices[:QUERIES], binding["_ids"][:QUERIES], strict=True):
        if sorted(chosen[chosen != binding["local"]]) != sorted(returned[returned >= 0]):
            raise ValueError("Draft Gate selection differs from unweighted EP returns")
    result = dict(choices=choices, weights=weights)
    if boundary:
        result["x"] = np.concatenate([decode_bf16(read("x", r)).reshape(8, 4, 64) for r in range(SHARDS)], axis=-1)
        result["pre_mix"] = np.frombuffer(read("pre_mix"), "<f4").reshape(8, 4)
    if observe:
        dispatch = read("dispatch")
        count = int.from_bytes(dispatch[:8], "little")
        result["rows"] = np.frombuffer(dispatch, "<i4", 8, 8)
        down = np.concatenate([decode_bf16(read("down", r)).reshape(2, 8, 64) for r in range(SHARDS)], axis=-1)
        hidden = None if summary_only else read("hidden")
        for i, (name, rank, rows) in enumerate((("local", 0, count), ("shared", 24, QUERIES))):
            if not summary_only:
                packed = read("packed", rank)
                result[name + "_input"] = (
                    np.frombuffer(packed, "u1", ROWS * HIDDEN).reshape(ROWS, HIDDEN)[:rows],
                    np.frombuffer(packed, "u1", 8 * 160, ROWS * HIDDEN).reshape(8, 160)[:rows],
                )
                offset = i * 8 * (2304 + 72)
                result[name + "_hidden"] = (
                    np.frombuffer(hidden, "u1", 8 * 2304, offset).reshape(8, 2304)[:rows],
                    np.frombuffer(hidden, "u1", 8 * 72, offset + 8 * 2304).reshape(8, 72)[:rows],
                )
            result[name] = down[i, :rows]
    return result


# ── Private Implementation ────────────


def _read(worker, endpoint, dtype, shape):
    data = read_bytes(worker, endpoint.address, endpoint.nbytes)
    if dtype == "bf16":
        return decode_bf16(data).reshape(shape)
    return np.frombuffer(data, dtype).reshape(shape)
