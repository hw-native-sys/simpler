# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Layer and independent indexer fields in physical core order."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..indexer_head_weights import program as weights
from ..indexer_q import program as q

# ── Program Build ─────────────────────


def index_children(*, build_dir, mixed=False, fused_q=False, compiled=None):
    """Build QB and Post with the same signature. Mixed graphs bind the fused path to K249."""
    root = Path(build_dir)
    result = [
        (130, q.build_core(build_dir=root / "q", fused_q=fused_q, compiled=compiled)),
        (131, weights.build_core(build_dir=root / "weights")),
    ]

    if mixed and fused_q:
        raise ValueError("Mixed graphs require direct K130 and fused K249")
    if mixed:
        result.append((249, q.build_core(build_dir=root / "fused", fused_q=True, compiled=compiled)))
    return result


def build(binding, platform="wsesim", *, build_dir):
    children = index_children(build_dir=build_dir)
    binary = KernelCompiler(platform).compile_orchestration(
        "host_build_graph",
        str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
        build_dir=Path(build_dir),
    )
    args = binding.args
    directions = {TensorArgType.INPUT: D.IN, TensorArgType.INOUT: D.INOUT, TensorArgType.OUTPUT_EXISTING: D.OUT}
    return ChipCallable.build(
        platform=platform,
        signature=[directions[args.tag(i)] for i in range(args.tensor_count())] + [D.SCALAR] * args.scalar_count(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )


# ── Resource Planning ─────────────────


HADAMARD_SCALE = np.float32(1 / np.sqrt(128))


def bf16(values):
    values = np.asarray(values)
    if values.dtype == np.uint16:
        return np.ascontiguousarray(values, dtype="<u2")
    bits = np.asarray(values, dtype="<f4").view("<u4")
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")


def hadamard(options):
    if "li_hadamard_transpose" in options:
        ht = np.asarray(options["li_hadamard_transpose"])
        if ht.shape != (128, 128) or ht.dtype != np.uint16:
            raise ValueError("li_hadamard_transpose requires BF16 uint16 [128,128]")
        return bf16(ht)
    h = np.ones((1, 1), np.float32)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return bf16(h.T)


def index_quant_mode(options):
    """2: direct post-RoPE MXFP4. 0: explicit normalized-Hadamard experiment."""
    return 0 if "li_hadamard_transpose" in options or options.get("index_transform") == "hadamard" else 2


def transform_mode(options):
    """0 direct, 1 fixed Hadamard panel, 2 request-provided transpose."""
    if index_quant_mode(options) == 2:
        return 0
    if options.get("index_ratio") == 2:
        raise ValueError("Fused C2 Q requires direct quantization")
    return 2 if "li_hadamard_transpose" in options else 1


def index_transform_operand(options):
    return hadamard(options) if index_quant_mode(options) == 0 else np.zeros((128, 128), "<u2")


def index_cache_basis(options):
    """Version the on-device representation, independently of page placement."""
    if index_quant_mode(options) == 2:
        return "rope-mxfp4-fused-k-v1" if options.get("index_ratio") == 2 else "rope-mxfp4-rne-v1"
    return "normalized-hadamard-fp4-v1:" + hashlib.sha256(hadamard(options).tobytes()).hexdigest()


def require_index_cache_basis(basis, options):
    expected = index_cache_basis(options)
    if basis != expected:
        raise ValueError(f"index K history must be rebuilt for {expected} (received {basis!r})")


def query_ranks(columns):
    """K226 emits interleaved regions. The two free columns are selected by the layer."""
    if len(columns) != 4 or any(len(row) != 16 or len(set(row)) != 16 for row in columns):
        raise ValueError("Expected 64 QR ranks")
    for row in columns:
        if row[7] >= row[15]:
            raise ValueError("Expected increasing free QR columns")
        for j, k in enumerate(row):
            if type(k) is not int or not 0 <= k < 20 or (k % 3 != 2 if j % 8 == 7 else k != 3 * (j % 8) + j // 8):
                raise ValueError("QR ranks must follow the MLA projection order")
    return tuple(30 * (r % 4) + columns[r % 4][r // 4] for r in range(64))


def index_plan(inputs, scan_plan, query_cores):
    rows = _rows(inputs, scan_plan)
    index = inputs["index"]
    panels = weights.index_weights(index["operands"][2])
    query_ranks(query_cores)
    query = q.index_panels(index["qweights"], query_cores)
    for core, panel in query.items():
        panels[core] += panel
    mode = transform_mode(inputs["options"])
    ratio = inputs["options"]["index_ratio"]
    if inputs.get("publish_layer_output"):
        # Per-role resident budgets include the layer's handoff to Scan.
        dense, receiver = (54, 35) if ratio == 1 and not mode else (64, 44)
        workspace = {k: (dense if k in rows else 21) * 1024 for k in panels}
        workspace.update({k: receiver * 1024 for k in rows if k not in panels})
        if inputs.get("raw_index_angles"):
            if ratio == 1:
                for k in query_ranks(query_cores)[1::2]:
                    workspace[k] = (62 if k in rows else 29) * 1024
            else:
                for k in rows:
                    workspace[k] = (65 if k in panels else 45) * 1024
    else:
        # Single-layer entries decode sequential stages with fixed lengths.
        home = next((k for k in panels if k in rows), 0)
        workspace = {k: 17408 + 1024 * (k == home) for k in panels}
        width = 128 * ratio
        for core in query:
            workspace[core] += 64 + width * (8 - int(core in rows))
        for core in rows:
            workspace[core] = workspace.get(core, 0) + 64 * width + 24576 + (8192 if mode else 0)
    if mode == 1:
        fixed = hadamard(inputs["options"]).tobytes()
        for core in rows:
            panels[core] = panels.get(core, b"") + fixed
    return panels, workspace


# ── Request Preparation ───────────────


def graph_fields(inputs, scan_plan, query_cores=None):
    rows = _rows(inputs, scan_plan)
    cs = np.asarray(inputs["index"]["operands"][-1], dtype="<f4").reshape(8, 32, 2)
    mode = transform_mode(inputs["options"])
    columns = {}
    if inputs.get("raw_index_angles"):
        columns["Indexer.cs"] = {0: cs.tobytes()}
    elif inputs["options"]["index_ratio"] == 1:
        odd = query_ranks(query_cores)[1::2]
        for name, component in (("sine", 1), ("cosine", 0)):
            tile = np.zeros((16, 64), "<f4")
            tile[:8] = np.repeat(cs[:, :, component], 2, axis=1)
            if component:
                tile[8, 0] = HADAMARD_SCALE if mode else 1.0
            columns["Indexer.QB." + name] = dict.fromkeys(sorted(odd), tile.tobytes())
    else:
        columns["Indexer.Post.angles"] = {
            k: np.repeat(cs[rows[k][0], :, ::-1].T, 2, axis=1).tobytes() for k in sorted(rows)
        }
    single = not inputs.get("publish_layer_output")
    if single:
        columns["Indexer.Post.record"] = dict.fromkeys(sorted(rows))
    if single or inputs["observe_index_weights"]:
        home = next((k for r in range(80) if (k := 30 * (r % 4) + r // 4) in rows), 0)
        columns["Indexer.W.result"] = {home: None}
        columns["Indexer.Post.wrow"] = dict.fromkeys(sorted(rows.keys() - {home}))
    if mode == 2:
        readers = set(rows)
        if inputs["options"]["layer"] == 20:
            readers.add(0)
        columns["Indexer.Post.hadamard"] = dict.fromkeys(sorted(readers), hadamard(inputs["options"]).tobytes())
    return columns


def bind_index_fields(batch, inputs, scan_plan, query_cores=None):
    """Keep the scan rows in their original allocation through the final K138 reader."""
    rows = _rows(inputs, scan_plan)
    result = dict(args=TaskArgs(), scan_q={}, scan_w={}, transform=transform_mode(inputs["options"]))
    for name, column in graph_fields(inputs, scan_plan, query_cores).items():
        if name == "Indexer.Post.hadamard":
            result["matrices"] = tuple(
                _matrix(batch, k, data, encoded=len(rows) == 16 and k in rows) for k, data in column.items()
            )
            continue
        short = name.split(".")[-1]
        size = {"sine": 4096, "cosine": 4096, "angles": 512, "record": 2176, "result": 512, "wrow": 64}[short]
        endpoints = []
        for core, data in column.items():
            ep = _bind(batch, result["args"], core, size, data)
            endpoints.append(ep)
            if short == "record":
                result["scan_q"][rows[core]] = ep
            elif short == "result" and core in rows:
                result["scan_w"][rows[core]] = ep.slice(64 * rows[core][0], 64)
            elif short == "wrow":
                result["scan_w"][rows[core]] = ep
        result[short] = tuple(endpoints)
    return result


def prepare(worker, inputs, *, device_ids=None, q_placement=None, scope_owners=range(120)):
    devices = (worker._config.get("device_id", 0),)
    if device_ids is not None and tuple(device_ids) != devices:
        raise ValueError("Expected executing Device")
    _require_idle(worker)
    with SramBinding(worker) as batch:
        binding = prepare_host(batch, inputs, device_ids=devices, q_placement=q_placement, scope_owners=scope_owners)
    return binding


def prepare_host(
    batch, query, *, device_ids, scope_owners=range(120), q_placement=None, group_ids=(3, 4), fused_q=False
):
    """Independent QW supplies all stripes. K131 keeps its original 80 cores and rank 37."""
    owners = tuple(scope_owners)
    placement = tuple(30 * (o // 30) + o % 30 for o in range(120)) if q_placement is None else tuple(q_placement)
    if (
        len(owners) != 120
        or set(owners) != set(range(120))
        or tuple(group_ids) != (3, 4)
        or len(placement) != 120
        or len(set(placement)) != 120
        or any(type(k) is not int or not 0 <= k < 120 for k in placement)
    ):
        raise ValueError("Expected 120 distinct Scan sites and groups 3,4")
    x = bf16(query["x"])
    ww = bf16(query["ww"])
    code, scale = map(np.asarray, (query["qr"], query["qs"]))
    if (
        x.shape != (8, 5120)
        or ww.shape != (32, 5120)
        or code.shape != (8, 1280)
        or scale.shape != (8, 40)
        or code.dtype != np.uint8
        or scale.dtype != np.uint8
    ):
        raise ValueError("Expected direct QW with eight prequantized QR rows")
    mode = transform_mode(query.get("options", {}))
    if fused_q and mode:
        raise ValueError("Fused Q cannot apply Hadamard")
    fixtures = [dict(x=x[:, i : i + 64], w=ww[:, i : i + 64].T) for i in range(0, 5120, 64)]
    w = weights.prepare_in_graph(
        batch.worker,
        dict(mode="projection_pipeline", fixtures=fixtures, kernel_id=131),
        batch=batch,
        device_ids=device_ids,
    )
    args = TaskArgs()
    for i in range(w.args.tensor_count()):
        args.add_tensor(w.args.tensor(i), w.args.tag(i))
    words = [w.args.scalar(i) for i in range(w.args.scalar_count())]
    words.append(int(fused_q) | (mode << 1))
    for row in (placement, owners):
        for i in range(0, 120, 8):
            words.append(int.from_bytes(bytes(row[i : i + 8]), "little"))
    panels = q.index_panels(query["qweights"], (tuple(range(16)),) * 4)
    replicas = []
    for rank, panel in enumerate(panels.values()):
        k = placement[30 * (rank % 4) + rank // 4]
        _bind(batch, args, k, len(panel), panel)
        replicas.append(_bind(batch, args, k, 10560, code.tobytes() + scale.tobytes()))
    rows = {owners[o]: (t, s) for t, group in enumerate(q.LI_GROUPS) for s, o in enumerate(group)}
    width = 256 if fused_q else 128
    ropes = {}
    for o, k in enumerate(placement):
        start = 64 + 7 * width if o % 30 < 16 else 0
        ws = _bind(batch, args, k, start + 64 * width + 24576 + (8192 if mode else 0), workspace=True)
        ropes[rows[o]] = ws.slice(start, 64 * width)
    _angles(batch, args, query, placement, rows, fused_q)
    if mode:
        matrix = hadamard(query["options"]).tobytes()
        for k in placement:
            args.add_tensor(_matrix(batch, k, matrix), TensorArgType.INPUT)
    records = {rows[o]: _bind(batch, args, k, 2176) for o, k in enumerate(placement)}
    weights_by_row = {
        rows[o]: w.weight.slice(64 * rows[o][0], 64) if k == w.weight.core else _bind(batch, args, k, 64)
        for o, k in enumerate(placement)
    }
    for word in words:
        args.add_scalar(word)
    operands = {}
    for name, values, size in (("scan_q", records, 2176), ("scan_weights", weights_by_row, 64)):
        operands[name] = {}
        for key, ep in values.items():
            view = batch.view(ep.tensor(shapes=(1, size)), address=ep.address, child=0, core=ep.core)
            batch.indirect_input(view)
            operands[name][key] = view
    return Binding(
        batch, args, dict(scan_q=records, scan_weights=weights_by_row, query_rows=1), ropes, tuple(replicas), operands
    )


# ── Execution ─────────────────────────


@dataclass(frozen=True)
class Binding:
    batch: object
    args: TaskArgs
    scan_inputs: dict
    ropes: dict
    replicas: tuple
    scan_operands: dict

    def launch(self, handle, config=None):
        _require_idle(self.batch.worker)
        return self.batch.launch(handle, self.args, config)


# ── Results ───────────────────────────


def local_scan_q(records, groups=q.LI_GROUPS):
    ordered = {owner: records[t, s] for t, row in enumerate(groups) for s, owner in enumerate(row)}
    if len(groups) != 8 or len(ordered) != 120 or sum(map(len, groups)) != 120:
        raise ValueError("Expected eight disjoint Scan groups")
    return tuple(ordered[o] for o in range(120))


def local_scan_weights(records, groups=q.LI_GROUPS):
    return local_scan_q(records, groups)


# ── Private Implementation ────────────


def _bind(batch, args, core, size, data=None, *, workspace=False):
    memory = batch.worker.device_memory()
    addresses = memory.alloc_local((core,), shape=(size,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, addresses)
    address = addresses[0]
    view = batch.view(address.tensor((size,), DataType.UINT8), address=address, child=0, core=core)
    if workspace:
        batch.workspace(view, data=0)
        direction = TensorArgType.INOUT
    elif data is None:
        batch.output(view)
        direction = TensorArgType.OUTPUT_EXISTING
    else:
        batch.input(view, data=data)
        direction = TensorArgType.INPUT
    args.add_tensor(view.tensor, direction)
    return Endpoint(address, size, 0, core, view.device)


def _rows(inputs, plan):
    options = inputs["options"]
    start = options["index_start"]
    ratio = options["index_ratio"]
    if (
        type(start) is not int
        or not 0 <= start <= 131064
        or ratio not in (1, 2)
        or start != plan.start
        or len(plan.sites) != 8
        or len(plan.rows) != 8
    ):
        raise ValueError("Expected matching direct Indexer and Scan batch")
    rows = {}
    for t in range(8):
        visible = (start + t + 1) // ratio
        blocks = (visible + 7) // 8
        for s, site, count in zip(range(15), plan.sites[t], plan.rows[t], strict=True):
            first, last = blocks * s // 15, blocks * (s + 1) // 15
            expected = min(visible, 8 * last) - 8 * first
            if options.get("layer", 0) > 20 and ratio == 1:
                limit = min(blocks, 2048)
                expected = min(
                    visible, 8 * max(n * (s + 1) // 15 - n * s // 15 for n in range(max(0, limit - 14), limit + 1))
                )
            slot = s
            if ratio == 2 and start == 1 and getattr(plan, "q_placement", None) is None and s in (0, 14):
                slot = 14 - s
            elif ratio == 2 and start == 1023:
                slot = (
                    (14, 1, 2, 0, 4, 11, 7, 5, 8, 9, 3, 10, 12, 13, 6),
                    (3, 1, 2, 0, 4, 11, 6, 5, 8, 9, 7, 10, 12, 13, 14),
                    (5, 1, 2, 3, 4, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14),
                )[min(t, 2)][s]
            elif ratio == 2 and start == 131064 and t < 2:
                slot = (
                    (0, 1, 2, 3, 4, 5, 7, 10, 8, 9, 14, 11, 12, 13, 6),
                    (0, 1, 2, 3, 4, 7, 6, 5, 8, 9, 14, 11, 12, 13, 10),
                )[t][s]
            core = 30 * (t // 2) + 3 * (t % 2) + slot // 5 + 6 * (slot % 5)
            if ratio == 2 and getattr(plan, "q_placement", None) is not None:
                core = plan.q_placement[core]
            if count != expected or tuple(site) != (0, core):
                raise ValueError("Indexer and Scan differ on fragment or physical receiver")
            if count:
                rows[core] = (t, s)
    return rows


def _angles(batch, args, query, placement, rows, fused_q):
    cs = np.asarray(query["cs"], "<f4").reshape(8, 32, 2)
    if fused_q:
        for o, k in enumerate(placement):
            _bind(batch, args, k, 512, np.repeat(cs[rows[o][0], :, ::-1].T, 2, axis=1).tobytes())
    else:
        for component in (1, 0):
            tile = np.zeros((16, 64), "<f4")
            tile[:8] = np.repeat(cs[:, :, component], 2, axis=1)
            tile[8, 0] = component * (HADAMARD_SCALE if transform_mode(query.get("options", {})) else 1.0)
            for o, k in enumerate(placement):
                if o % 30 < 16 and (o // 30) % 2:
                    _bind(batch, args, k, 4096, tile.tobytes())


def _require_idle(worker):
    if getattr(worker, "_dsv41_pending", None) is not None or getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("Worker requires teardown before another Indexer invocation")


def _matrix(batch, core, data, *, encoded=False):
    memory = batch.worker.device_memory()
    shape = (32768,) if encoded else (128, 128)
    dtype = DataType.UINT8 if encoded else DataType.BFLOAT16
    addresses = memory.alloc_local((core,), shape=shape, dtype=dtype)
    batch.callback(memory.free_local, addresses)
    tensor = addresses[0].tensor(shape, dtype)
    batch.input(tensor, child=0, core=core, address=addresses[0], data=data)
    return tensor
