# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile and register the native source sparse-attention entries."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import allocate_frames, bf16_bytes, device_id, physical_core_id, placement_override
from ..indexer_k.program import cache_uploads, check_retained_write, region

CORES = 120
RETICLES = 4
DEVICE_CORES = 120
REGION_CORES = 30
LOGICAL_OWNERS_PER_REGION = 30
LI_GROUPS = tuple(tuple(30 * (t // 2) + 3 * (t % 2) + s // 5 + 6 * (s % 5) for s in range(15)) for t in range(8))
FA_GROUPS = tuple(group[5 * h : 5 * (h + 1)] for group in LI_GROUPS for h in (0, 1))
META = 0
QUERY = 64
DELIVERY = QUERY + 64 * 512 * 2
ALL_STATS = DELIVERY + 8192
PARTIAL_O = ALL_STATS + 5 * 32 * 4 + 3520
GATHERED_O = PARTIAL_O + 64 * 512 * 4
OUTPUT = GATHERED_O + 20 * 512 * 4
WORKSPACE_BYTES = OUTPUT + 32 * 512 * 2
SINK_BYTES = 128
MASK_BYTES = 512
PAIR_BYTES = 80
REUSE = 1 << 40
DYNAMIC_COUNTS = 1 << 41

HERE = Path(__file__).parent
_FA_CORES = tuple(physical_core_id(owner) for head in FA_GROUPS for owner in head)


# ── Program Build ─────────────────────


def compiler_with_flags(platform="wsesim", *extra_flags):
    """Return a KernelCompiler configured with extra simulator in-core flags."""
    if not extra_flags:
        return KernelCompiler(platform)

    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), *extra_flags]

    return Compiler(platform)


def fa_children(*, build_dir, c2_reuse=False, swa=False, draft=False, c1=False, kernel=134, compiled=None):
    """Build K134 for the layer entry. L3 selects the reuse variant at compile time."""
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = compiler_with_flags("wsesim", *(["-DDSV41_C2_REUSE_MLA"] if c2_reuse else []))
    binary = compiler.compile_incore(
        str(HERE / "kernels/incore/t134_sparse_attention.cpp"),
        core_type="",
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        build_dir=str(build_dir),
    )
    signature = [D.INOUT] + [D.IN] * 2 + [D.INOUT] + [D.IN] * 3 + [D.INOUT, D.INOUT] + [D.SCALAR] * 15
    core = CoreCallable.build(signature=signature, binary=binary)
    if compiled is not None:
        compiled[134, c2_reuse] = core
    return [(kernel, core)]


def build_device(binding, work_dir, *, platform="wsesim", pto_isa_root=None, c2_reuse_mla=None):
    """Compile K134 with one block per explicit physical lane."""
    if platform != "wsesim" or c2_reuse_mla not in (None, binding["c2_reuse_mla"]):
        raise ValueError("Sparse Attention build mode differs from the prepared binding")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    binary = KernelCompiler(platform).compile_orchestration(
        "host_build_graph", str(HERE / "kernels/orchestration/orchestration.cpp"), build_dir=str(work_dir)
    )
    return ChipCallable.build(
        platform=platform,
        signature=binding["signature"],
        func_name=binding["entry"],
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=fa_children(build_dir=work_dir, c2_reuse=binding["c2_reuse_mla"]),
    )


# ── Resource Planning ─────────────────


def cache_slots(table, slots, start, rows):
    """Validate the logical range and return the mapped physical slots."""
    if type(start) is not int or rows < 0 or not 0 <= start <= 131072 - rows:
        raise ValueError("cache range must fit in the 128K context")
    pos = np.arange(start, start + rows, dtype="int64")
    pages = pos // 128
    if len(pages) and pages[-1] >= len(table):
        raise ValueError("cache page table is too short for this batch")
    mapped = 128 * table[pages].astype("int64") + pos % 128
    if np.any(mapped < 0) or np.any(mapped >= slots):
        raise ValueError("cache batch exceeds the target capacity")
    return mapped


def _fa_cores(inputs):
    mapping = placement_override(inputs.get("stage_placements", {}).get("attention"))
    return tuple(physical_core_id(o, mapping) for group in FA_GROUPS for o in group)


def fa_plan(inputs):
    """One sink replica and one reduction workspace per physical lane."""
    sink = np.asarray(inputs["attention"]["sink"])
    if sink.dtype.kind != "f" or sink.size != 64:
        raise ValueError("FA needs a floating-point sink per head")
    halves = sink.astype("<f4").reshape(2, 32)
    cores = _fa_cores(inputs)
    weights = {core: halves[b // 5 % 2].tobytes() for b, core in enumerate(cores)}
    if not inputs.get("publish_layer_output"):
        return weights, {core: 209024 if b % 5 else 249984 for b, core in enumerate(cores)}

    # Resident per-Core budgets include the layer's handoff on each head root.
    opts = inputs["options"]
    private_records = opts["layer"] >= 20 and not inputs.get("observe_fa_records")
    budgets = {}
    for b, core in enumerate(cores):
        lane = b % 5
        if not lane:
            budgets[core] = 283392
        elif private_records and opts["index_start"] > 8:
            budgets[core] = 250112
        elif private_records and lane == 1:
            budgets[core] = 214272
        else:
            budgets[core] = 209664
    return weights, budgets


# ── Request Preparation ───────────────


def draft_request(visible, sink):
    """Return independent request and model bytes in ascending attention owner order."""
    attn = {"visible": visible, "sink": sink}
    cols = _swa_columns(attn)
    weights, _ = fa_plan({"attention": attn})
    return tuple(
        (b"".join(cols[k][core].tobytes() for k in ("fa_meta", "fa_mask", "swa_pos")), weights[core])
        for core in sorted(weights)
    )


def graph_fields(inputs, placement=None):
    """Encode the local row only. The graph owner allocates all generations of each column."""
    opts = inputs["options"]
    if opts["layer"] < 2:
        columns = _swa_columns(inputs["attention"], graph=True)
    else:
        columns = _fa_columns(inputs, None, None, None, c1=opts["layer"] >= 20, graph=True)
    return {
        name: {c: v.tobytes() if isinstance(v, np.ndarray) else None for c, v in rows.items()}
        for name, rows in columns.items()
    }


def bind_fa_fields(batch, inputs, *, scan=None, main=None, swa=False, c1=False):
    """Stage one request in the layer batch and return the 16 K26 inputs in token and half order."""
    # Preserve column and core order. Pages, IDs and positions carry four-byte words in U8 views.
    columns = (
        _swa_columns(inputs["attention"]) if swa else _fa_columns(inputs, scan, main, device_id(batch.worker), c1=c1)
    )
    args, roots = TaskArgs(), {}
    result = []
    endpoints = {}
    types = {"fa_meta": DataType.UINT64, "swa_pos": DataType.INT32}
    if inputs.get("stage_placements", {}).get("attention") is not None and _fa_cores(inputs)[0] == 113:
        if c1 or swa or inputs["options"]["layer"] != 2 or inputs["options"]["index_start"] != 1:
            raise ValueError("unsupported FA relay placement")
        types.pop("fa_meta")
        words = columns["fa_meta"][113]
        positions = columns["page_pos"][113]
        words[6] = int(words[6]) | 64
        words[7] = len(np.unique(positions[positions >= 0]))
        if words[7] > 2:
            raise ValueError("invalid FA relay window")
    elif "fa_length" not in columns:
        types["fa_mask"] = DataType.FLOAT32
    for name, rows in columns.items():
        sizes = [v.nbytes if isinstance(v, np.ndarray) else int(np.prod(v)) for v in rows.values()]
        addresses, _ = allocate_frames(batch, rows, sizes)
        tensors = []
        endpoints[name] = {}
        for (core, data), address, size in zip(rows.items(), addresses, sizes, strict=True):
            is_input = isinstance(data, np.ndarray)
            shape = (data.shape if name in types else (size,)) if is_input else data
            tensor = address.tensor(shape, types.get(name, DataType.UINT8))
            view = batch.view(tensor, address=address, child=0, core=core)
            if is_input:
                batch.input(view, data=data.tobytes())
                args.add_tensor(tensor, TensorArgType.INPUT)
            else:
                batch.output(view)
                args.add_tensor(tensor, TensorArgType.OUTPUT_EXISTING)
            tensors.append(tensor)
            endpoints[name][core] = Endpoint(address, size, 0, core, view.device)
            if name == "fa_result":
                result.append(Endpoint(address, size, 0, core, view.device))
        roots[name] = tuple(tensors)
    # L2 wires Scan directly. L3 borrows only the count and valid IDs from each resident reader.
    if scan is not None and len(scan) == 8:
        roots["Reuse.roots"] = tuple(ep.tensor() for ep in scan)
        for tensor in roots["Reuse.roots"]:
            args.add_tensor(tensor, TensorArgType.INPUT)
    elif scan is not None and inputs["options"]["layer"] == 3:
        selected = []
        for b, core in enumerate(_fa_cores(inputs)):
            if core in columns["FA.pages.C2"]:
                n = 1 + min(512, (inputs["options"]["index_start"] + b // 10 + 1) // 2)
                tensor = scan[b].slice(0, 4 * n).tensor()
                args.add_tensor(tensor, TensorArgType.INPUT)
                selected.append(tensor)
        roots["Reuse.headers"] = tuple(selected)
    return dict(args=args, roots=roots, result=tuple(result), endpoints=endpoints)


class Binding(dict):
    @property
    def output_endpoints(self):
        return self["outputs"]["attention"]

    @property
    def task_args_by_device(self):
        return self["tasks"]

    def validate(self):
        if self["batch"].worker is not self["worker"] or self["batch"]._state == "closed":
            raise ValueError("attention binding is no longer live")


def prepare(
    worker, inputs, *, device_ids=None, group_id=2, placement=None, batch=None, publish=False, c2_reuse_mla=False
):
    """Prepare the packed window or hybrid operator with a separate immutable sink per core."""
    _require_worker(worker)
    device = device_id(worker, device_ids)
    mapping = placement_override(placement)
    values = {k: v.data if hasattr(v, "axes") else v for k, v in inputs.items()}
    values.setdefault("visible", values.get("slots", values.get("window_slots")))
    values.setdefault("query", values.get("q"))
    if batch is not None and batch.worker is not worker:
        raise ValueError("attention batch belongs to another Worker")
    if "cache" not in values and ("pool" in values or "main_cache" in values):
        if batch is not None:
            return _prepare_paged(batch, values, device, mapping, group_id, c2_reuse_mla)
        with SramBinding(worker) as active:
            result = _prepare_paged(active, values, device, mapping, group_id, c2_reuse_mla)
        try:
            publish_pool(result)
            return result
        except BaseException:
            active.close()
            raise
    with SramBinding(worker) if batch is None else nullcontext(batch) as active:
        args = TaskArgs()
        signature = []
        query = encode_query(values["query"])
        window = np.asarray(values["window"])
        visible = np.asarray(values["visible"])
        sink = np.asarray(values["sink"], "<f4")
        cache = np.asarray(values.get("cache", []), dtype="u1")
        if (
            window.shape not in ((128, 544), (256, 544))
            or window.dtype != np.uint8
            or sink.shape != (64,)
            or (visible.shape != (8, 128) or np.any(visible < -1) or np.any(visible >= len(window)))
            or (len(cache) and cache.shape[1:] != (320,))
        ):
            raise ValueError("invalid attention window, sink or cache")
        cores = tuple(physical_core_id(o, mapping) for group in FA_GROUPS for o in group)
        outputs = []
        for b, core in enumerate(cores):
            t, i = divmod(b, 10)
            h, lane = divmod(i, 5)
            pos = _positions(values, visible.astype("<i4"), cache, t, lane)
            pos, rows = compact_rows(pos)
            cached = bool(len(cache) and lane)
            records = (cache if cached else window)[rows]
            padded = np.zeros((4, 16, 512), "<u2")
            padded[:, :8] = query[t, 32 * h : 32 * h + 32].reshape(4, 8, 512)
            mask = np.full(128, -np.inf, "<f4")
            mask[: len(pos)][pos >= 0] = 0
            meta = np.array([0, 0, 0, int(not len(records)), len(cache), len(pos), int(cached), 0], "<u8")
            ws = GATHERED_O if lane else OUTPUT

            def add(data, dtype=DataType.UINT8, tag=TensorArgType.INPUT):
                return _operand(active, args, signature, device, core, data, dtype, tag)

            add(ws, tag=TensorArgType.INOUT)
            add(sink[32 * h : 32 * h + 32])
            add(padded, DataType.BFLOAT16)
            add(meta, DataType.UINT64)
            add(mask, DataType.FLOAT32)
            add(pos, DataType.INT32)
            if len(records):
                add(records)
            if not lane:
                outputs.append(add(32768, tag=TensorArgType.OUTPUT_EXISTING))
        _placement_words(args, group_id, cores)
        return Binding(
            tasks=args,
            entry="aicpu_orchestration_entry",
            worker=worker,
            batch=active,
            outputs={"attention": tuple(outputs)},
            signature=signature + [D.SCALAR] * 11,
            c2_reuse_mla=c2_reuse_mla,
            cores=cores,
            device_ids=(device,),
        )


def publish_pool(binding):
    """Stage the GM pool after SRAM initialization and before registration or launch."""
    source = binding["source"]
    if source.published or source.worker._attention_pool is not source:
        raise ValueError("attention pool generation changed")
    host = source.worker.create_buffer(len(source.upload))
    try:
        host.host_view()[:] = source.upload
        source.worker.copy_to(source.address, host)
    finally:
        source.worker.release_buffer(host)
    source.published = True
    source.upload = None


def encode_query(values):
    """Encode logical Host Q once before slicing the two head groups."""
    query = np.asarray(values)
    is_bf16 = query.dtype.kind == "u" and query.itemsize == 2
    if query.size != 8 * 64 * 512 or (query.dtype.kind != "f" and not is_bf16):
        raise ValueError("expected floating-point Q or uint16 BF16 words for eight tokens and 64 heads")
    if is_bf16:
        words = np.ascontiguousarray(query, dtype="<u2")
    else:
        words = np.frombuffer(bf16_bytes(query), dtype="<u2")
    return words.reshape(8, 64, 512)


def draft_visibility(positions, slots):
    """Translate the full K7 noncausal block to K134's physical window indices."""
    slots = np.asarray(slots)
    positions = np.asarray(positions)
    if positions.shape != (8, 256) or np.any(positions[:, 128:] != -1) or np.any(positions[7] != -1):
        raise ValueError("Draft requires seven window queries and one empty PAD query")
    visible = positions[:, :128]
    valid = visible >= 0
    if np.any(visible[valid] >= len(slots)) or np.any(visible < -1):
        raise ValueError("Draft query refers to a missing history or temporary slot")
    result = np.full((8, 128), -1, "<i4")
    result[valid] = slots[visible[valid]]
    return result


# ── Execution ─────────────────────────


def launch(worker, handle, binding, config, *, compiled_for=None):
    """Launch on the owning Worker. Keep the batch and borrowed pool live through completion."""
    _require_worker(worker)
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    binding.validate()
    if compiled_for is not None and (
        binding["entry"] != compiled_for["entry"]
        or binding["signature"] != compiled_for["signature"]
        or binding["c2_reuse_mla"] != compiled_for["c2_reuse_mla"]
    ):
        raise ValueError("incompatible attention program")
    return binding["batch"].launch(handle, binding["tasks"], config)


# ── Private Implementation ────────────


def _operand(batch, args, signature, device, core, data, dtype=DataType.UINT8, tag=TensorArgType.INPUT):
    payload = None if isinstance(data, int) else data.tobytes()
    size = data if payload is None else len(payload)
    (address,), _ = allocate_frames(batch, (core,), size)
    shape = (size,) if dtype == DataType.UINT8 else data.shape
    tensor = address.tensor(shape, dtype)
    method, direction = {
        TensorArgType.INPUT: (batch.input, D.IN),
        TensorArgType.INOUT: (batch.workspace, D.INOUT),
        TensorArgType.OUTPUT_EXISTING: (batch.output, D.OUT),
    }[tag]
    method(tensor, child=0, core=core, address=address, data=payload)
    args.add_tensor(tensor, tag)
    signature.append(direction)
    return Endpoint(address, size, 0, core, device)


def _check_ids(row, selected, limit, table, slots):
    if (
        row.shape != (selected,)
        or row.dtype.kind not in "iu"
        or np.any(row < 0)
        or np.any(row >= limit)
        or len(np.unique(row)) != selected
    ):
        raise ValueError("invalid FA ID segment")
    if np.any(row // 128 >= len(table)) or np.any(table[row // 128].astype("i8") * 128 + row % 128 >= slots):
        raise ValueError("FA segment outside pool")


def _selection_counts(inputs, batch, table, pool):
    scan = inputs.get("selection_scan")
    dynamic = scan is not None
    if dynamic and (scan.batch is not batch or scan.outputs["selection_fa"] is not inputs["selection_fa"]):
        raise ValueError("Scan requires its exact 80 selection_fa endpoints")
    counts = []
    for t in range(8):
        if dynamic:
            limit = (inputs["start"] + t + 1) // inputs["ratio"]
            cache_slots(table, len(pool), 0, limit)
            counts.append(min(512, limit))
        else:
            ids = np.asarray(inputs["ids"][t])
            if (
                ids.ndim != 1
                or len(ids) > 512
                or (len(ids) and ids.dtype.kind not in "iu")
                or (
                    np.any(ids < 0)
                    or len(np.unique(ids)) != len(ids)
                    or np.any(ids // 128 >= len(table))
                    or np.any(128 * table[ids.astype(int) // 128].astype("i8") + ids % 128 >= len(pool))
                )
            ):
                raise ValueError("invalid attention IDs or page table")
            counts.append(len(ids))
    return dynamic, counts


def _group_plan(inputs, mapping, dynamic, c2_reuse_mla, counts):
    cores = tuple(physical_core_id(o, mapping) for group in FA_GROUPS for o in group)
    roots = ()
    if "roots" in inputs:
        if dynamic or not c2_reuse_mla or len(inputs["roots"]) != 8:
            raise ValueError("external token roots require eight C2 reuse senders")
        roots = tuple(physical_core_id(o, mapping) for o in inputs["roots"])
        if len(set(roots)) != 8 or set(roots).intersection(cores) or min(counts) < 8:
            raise ValueError("external roots require disjoint senders with at least eight live IDs")
    required = sum(len({c // 30 for c in cores[i : i + 5]}) > 1 for i in range(0, 80, 5))
    for t, n in enumerate(counts):
        required += (
            len({cores[10 * t + h * 5 + lane] // 30 for h in range(2) for lane in range(1, (n + 127) // 128 + 1)}) > 1
        )
    if required > 8:
        raise ValueError(f"K134 needs {required} cross-region Group slots, capacity 8")
    return cores, roots


def _swa_columns(attention, *, graph=False):
    visible = np.asarray(attention["visible"])
    if visible.shape != (8, 128) or visible.dtype.kind not in "iu" or np.any(visible < -1) or np.any(visible >= 256):
        raise ValueError("invalid SWA window slots")
    cols = dict(swa_pos={}) if graph else dict(fa_result={}, fa_meta={}, fa_mask={}, swa_pos={})
    for t, row in enumerate(visible):
        segments = np.array_split(row.astype("<i4"), 5)
        for i in range(10):
            core = _FA_CORES[t * 10 + i]
            lane = i % 5
            pos = segments[lane]
            cols["swa_pos"][core] = pos
            if graph:
                continue
            if not lane:
                cols["fa_result"][core] = (32768,)
            valid = np.zeros(128, bool)
            valid[: len(pos)] = pos >= 0
            cols["fa_meta"][core] = np.asarray([1, 1, 0, 0, 0, len(pos), 0, 0], "<u8")
            cols["fa_mask"][core] = np.where(valid, 0.0, -np.inf).astype("<f4")
    return cols


def _fa_fields(inputs, cpu, dynamic, graph):
    columns = {} if graph else {"fa_result": {}}
    if cpu or (dynamic and (not graph or inputs.get("observe_fa_records"))):
        columns["fa_records"] = {}
    if dynamic and (not graph or inputs.get("observe_fa_length")):
        columns["fa_length"] = {}
    if not graph:
        columns.update(fa_meta={}, fa_mask={})
    columns["page_pos"] = {}
    return columns


def _fa_outputs(columns, core, lane, count):
    if not lane:
        if "fa_result" in columns:
            columns["fa_result"][core] = (32768,)
    elif count:
        if "fa_records" in columns:
            columns["fa_records"][core] = (count, 320)
        if "fa_length" in columns:
            columns["fa_length"][core] = (4,)


def _fa_columns(inputs, scan, main, device, *, c1=False, graph=False):
    visible, table, slots, ids = _fa_sources(inputs, scan, main, device, graph=graph)
    cpu = ids is not None
    dynamic = c1 and not cpu
    columns = _fa_fields(inputs, cpu, dynamic, graph)
    pages = "FA.pages.CPU" if cpu else "FA.pages.C1" if c1 else "FA.pages.C2"
    columns[pages] = {}
    # Both halves need CPU record storage. Only the first half fetches pages and selection.
    segments = {}
    cores = _fa_cores(inputs)
    start = inputs["options"]["index_start"]
    for t in range(8):
        limit = (start + t + 1) // (1 if c1 else 2)
        selected = min(512, limit)
        if cpu:
            row = ids[t]
            _check_ids(row, selected, limit, table, slots)
        else:
            cache_slots(table, slots, 0, limit)
        for local in range(10):
            half, lane = divmod(local, 5)
            core = cores[10 * t + local]
            first = max(0, lane - 1) * 128
            count = min(128, max(0, selected - first)) if lane else 128
            reader = bool(lane and count and not half)
            words = 0
            if reader:
                if cpu:
                    segment = row[first : first + count].astype("<i4")
                    words = int(segment.max()) // 128 + 1
                    segments[core] = segment
                else:
                    words = (limit + 127) // 128
                if not (dynamic and core == 6 and (graph or inputs["options"]["layer"] == 20)):
                    columns[pages][core] = table[:words].astype("<u4")
            _fa_outputs(columns, core, lane, count)
            if not lane:
                columns["page_pos"][core] = visible[t].astype("<i4")
            if graph:
                continue
            role = (t % 2) | half << 1 | reader << 2 | (cpu or dynamic or reader) << 7 | first << 8
            role |= (selected if cpu or dynamic else limit) << 18
            columns["fa_meta"][core] = np.asarray(
                (1, 1, 1 if cpu or dynamic else 2, words, slots, count, role, 2 if dynamic else 0), "<u8"
            )
            if dynamic and lane and count:
                continue
            valid = np.arange(128) < count if lane else visible[t] >= 0
            columns["fa_mask"][core] = np.where(valid, 0.0, -np.inf).astype("<f4")
    # CPU ID roots follow physical core order, independently of the page column.
    if cpu:
        columns["Reuse.ids"] = dict(sorted(segments.items()))
    return columns


def _fa_sources(inputs, scan, main, device, *, graph):
    attention = inputs["attention"]
    visible = np.asarray(attention["visible"])
    if visible.shape != (8, 128) or visible.dtype.kind not in "iu" or np.any(visible < -1) or np.any(visible >= 256):
        raise ValueError("invalid FA window slots")
    if (scan is None) != (main is None):
        raise ValueError("FA needs matching selection and main pool sources")
    ids = None
    if graph:
        slots = len(attention["pool"])
        table = np.asarray(attention["table"])
        if slots != 128 * table.size:
            raise ValueError("resident FA pool capacity differs from the producer's page table")
    elif scan is None:
        incoming = inputs["incoming"]
        slots = len(incoming["pool"])
        table = np.asarray(incoming["table"])
        ids = tuple(np.asarray(row) for row in incoming["ids"])
        if len(ids) != 8:
            raise ValueError("FA needs one selection per token")
    else:
        slots = int(main["slots"])
        table = np.asarray(main["table"])
        if len(scan) != 80 and not (len(scan) == 8 and inputs["options"]["layer"] == 3):
            raise ValueError("FA needs all local Scan headers")
        for core, ep in zip(_fa_cores(inputs)[::10] if len(scan) == 8 else _fa_cores(inputs), scan, strict=True):
            if (ep.child, ep.core, ep.nbytes, ep.device_id) != (0, core, 2052, device):
                raise ValueError("wrong local FA selection replica")
    if table.ndim != 1 or table.dtype.kind not in "iu" or not np.array_equal(table, attention["table"]):
        raise ValueError("FA needs the producer's page order")
    return visible, table, slots, ids


def _positions(inputs, visible, cache, token, lane):
    if not len(cache):
        return np.array_split(visible[token], 5)[lane]
    if not lane:
        return visible[token]
    ids = np.asarray(inputs["cache_ids"])[token, 128 * (lane - 1) : 128 * lane]
    table = np.asarray(inputs["table"])
    if ids.dtype.kind not in "iu" or np.any(ids < -1) or np.any(ids > 0x7FFFFFFF):
        raise ValueError("cache selection requires valid signed 32-bit positions")
    if table.ndim != 1 or table.dtype.kind not in "iu":
        raise ValueError("invalid sparse attention page table")
    ids = ids.astype("<i4")
    valid = ids >= 0
    selected = ids[valid]
    if ids.size != 128 or np.any(selected // 128 >= len(table)):
        raise ValueError("cache selection exceeds page table")
    pages = table[selected // 128].astype("i8")
    rows = 128 * pages + selected % 128
    if np.any(rows < 0) or np.any(rows >= len(cache)):
        raise ValueError("cache selection exceeds pool")
    ids[valid] = rows
    return ids


def compact_rows(positions):
    """Preserve slot order and repeated row references when packing a subset of records."""
    mapping = dict.fromkeys(int(row) for row in positions if row >= 0)
    rows = np.asarray(list(mapping), "<i4")
    ranks = {row: rank for rank, row in enumerate(mapping)}
    return np.asarray([ranks.get(int(row), -1) for row in positions], "<i4"), rows


def _endpoint(view):
    return Endpoint(view.address, view.nbytes, view.child, view.core, view.device)


def _allocate(batch, source, cleanup, memories, site, data, dtype):
    child, core = site
    allocation = memories[child].alloc_local((core,), shape=data.shape, dtype=dtype)
    cleanup.callback(memories[child].free_local, allocation)

    address = allocation[0]
    view = batch.view(address.tensor(data.shape, dtype), child=child, core=core, address=address)
    batch.input(view, data=np.ascontiguousarray(data).tobytes())
    source.initialized.append(view)
    source.operands.append(view)
    return view


def _input(batch, source, ep, dtype, *, pending=False):
    shape = (ep.nbytes // 4,)
    if pending:
        view = batch.view(
            ep.tensor(shapes=shape, dtype=dtype),
            child=ep.child,
            core=ep.core,
            address=ep.address,
        )
    else:
        # Completed Scan outputs are held by their publication or reader lease.
        view = ep.protected_input(batch, shapes=shape, dtype=dtype)
    source.operands.append(view)
    return view


def _pages(batch, source, cleanup, memories, inputs, table, plan, key, site):
    count = plan["metadata"][3]
    if "page_bindings" in inputs:
        ep = inputs["page_bindings"][key].slice(0, count * 4)
        if (ep.child, ep.core) != site:
            raise ValueError("page binding must be local to its actual primary")
        if source.producer is not None:
            return ep, _input(batch, source, ep, DataType.UINT32, pending=inputs.get("page_source") is not None)
        # A Host pool supplies the authoritative pages. The caller names
        # their final locations, which may still contain an earlier table.
        tensor = ep.tensor(shapes=(count,), dtype=DataType.UINT32)
        view = batch.view(tensor, child=ep.child, core=ep.core, address=ep.address)
        batch.input(view, data=table[:count].tobytes())
        source.initialized.append(view)
        source.operands.append(view)
        return ep, view
    if plan["rank"] is not None:
        pages = inputs["main_cache"]["pages"]
        ep = pages["endpoints"][plan["rank"]].slice(0, count * 4)
        return ep, _input(batch, source, ep, DataType.UINT32, pending=pages["image"].batch is batch)
    view = _allocate(batch, source, cleanup, memories, site, table[:count], DataType.UINT32)
    return _endpoint(view), view


def _validate_rescan(inputs, cores):
    for b, core in enumerate(cores):
        if inputs["selection_fa"][b // 10, b // 5 % 2, b % 5].core != core:
            raise ValueError("Scan and FA are on different cores")


def pool_write(worker, address, size):
    """Reserve the GM destination through page and pool uploads."""
    return cache_uploads(worker, (region("attention pool", address, size),))


def _hold_pool(batch, inputs, pool):
    worker = batch.worker
    offset = inputs.get("global_offset", 0)
    gm = worker.device_memory().get_base_addr(memory="global")
    if offset < 0 or offset + pool.nbytes > gm.nbytes:
        raise ValueError("invalid attention pool capacity")
    address = gm + offset
    source = SimpleNamespace(
        batch=batch,
        base=address.base,
        end=address.base + pool.nbytes,
        published=False,
        upload=pool.tobytes(),
        address=address,
        worker=worker,
        producer=None,
        operands=[],
        initialized=[],
    )

    def release():
        with worker._fixed_memory_lock:
            if getattr(worker, "_attention_pool", None) is source:
                worker._attention_pool = None

    batch.callback(release)
    with worker._fixed_memory_lock:
        check_retained_write(worker, source.base, source.end - source.base)
        worker._attention_pool = source
    return source


def _placement_words(args, group_id, cores, counts=(), roots=()):
    args.add_scalar(group_id)
    for base in range(0, 80, 8):
        args.add_scalar(sum(c << (8 * i) for i, c in enumerate(cores[base : base + 8])))
    for n in counts:
        args.add_scalar(n)
    if roots:
        args.add_scalar(sum(c << (8 * i) for i, c in enumerate(roots)))


def _segment(inputs, counts, dynamic, roots, t, h, lane):
    segment = None
    first = max(0, lane - 1) * 128
    n = min(128, max(0, counts[t] - first)) if lane else 128
    reader = bool(lane and n and not h)
    words = 0
    if reader:
        if dynamic:
            words = (inputs["start"] + t + 128) // 128
        else:
            segment = np.asarray(inputs["ids"][t][first : first + n], "<i4")
            words = int(segment.max()) // 128 + 1
    role = t % 2 | h << 1 | reader << 2 | (0 if roots else 128) | first << 8 | counts[t] << 18
    return n, reader, words, segment, role


def _prepare_paged(batch, inputs, device, mapping, group_id, c2_reuse_mla):
    """Bind each local decoder. Only active primary lanes receive page and ID inputs."""
    worker = batch.worker
    _require_worker(worker)
    pool = np.asarray(inputs["pool"])
    table = np.asarray(inputs["table"])
    window = np.asarray(inputs["window"])
    visible = np.asarray(inputs["visible"])
    sink = np.asarray(inputs["sink"], "<f4")
    query = encode_query(inputs["query"])
    if (
        pool.dtype != np.uint8
        or pool.shape[1:] != (320,)
        or window.dtype != np.uint8
        or window.shape not in ((128, 544), (256, 544))
        or visible.shape != (8, 128)
        or np.any(visible < -1)
        or np.any(visible >= len(window))
        or sink.shape != (64,)
        or table.ndim != 1
        or table.dtype.kind not in "iu"
    ):
        raise ValueError("invalid attention inputs")
    dynamic, counts = _selection_counts(inputs, batch, table, pool)
    source = _hold_pool(batch, inputs, pool)
    address = source.address
    args = TaskArgs()
    args.add_tensor(address.tensor(pool.shape, DataType.UINT8), TensorArgType.INPUT)
    signature = [D.IN]
    cores, roots = _group_plan(inputs, mapping, dynamic, c2_reuse_mla, counts)
    endpoints = {}
    outputs = []
    for b, core in enumerate(cores):
        t, i = divmod(b, 10)
        h, lane = divmod(i, 5)
        key = t, h, lane
        fields = endpoints[key] = {}

        def add(name, data, dtype=DataType.UINT8, tag=TensorArgType.INPUT):
            fields[name] = _operand(batch, args, signature, device, core, data, dtype, tag)

        n, reader, words, segment, role = _segment(inputs, counts, dynamic, roots, t, h, lane)
        add("ws", GATHERED_O if lane else OUTPUT, tag=TensorArgType.INOUT)
        add("sink", sink[h * 32 : h * 32 + 32])
        padded = np.zeros((4, 16, 512), "<u2")
        padded[:, :8] = query[t, 32 * h : 32 * h + 32].reshape(4, 8, 512)
        add("query", padded, DataType.UINT8 if roots else DataType.BFLOAT16)
        add(
            "meta",
            np.array([0, 0, 1, words, len(pool), n, role, 2 if dynamic else int(bool(roots))], "<u8"),
            DataType.UINT8 if roots else DataType.UINT64,
        )
        if dynamic and lane and n:
            add("length", 4, tag=TensorArgType.OUTPUT_EXISTING)
            fields["count"] = fields["length"]
        else:
            valid = np.arange(128) < n if lane else visible[t] >= 0
            add(
                "mask",
                np.where(valid, 0, -np.inf).astype("<f4"),
                DataType.UINT8 if dynamic or roots else DataType.FLOAT32,
            )
        if not lane:
            add("window", window)
            add("pos", visible[t].astype("<i4"))
            add("result", 32768, tag=TensorArgType.OUTPUT_EXISTING)
            outputs.append(fields["result"])
        elif n:
            add("records", 320 * n, tag=TensorArgType.OUTPUT_EXISTING)
            if reader:
                add("pages", table[:words].astype("<u4"))
                if roots:
                    if lane == 1:
                        header = np.full(513, -1, "<i4")
                        header[0] = counts[t]
                        header[1 : 1 + counts[t]] = inputs["ids"][t]
                        fields["selection"] = _operand(batch, args, signature, device, roots[t], header)
                    else:
                        fields["selection"] = endpoints[t, 0, 1]["selection"]
                elif not dynamic:
                    add("selection", segment)
        if dynamic:
            fields["selection"] = inputs["selection_fa"][key]
    if dynamic:
        _validate_rescan(inputs, cores)
    _placement_words(args, group_id, cores, counts, roots)
    return Binding(
        worker=worker,
        batch=batch,
        tasks=args,
        signature=signature + [D.SCALAR] * (19 + bool(roots)),
        entry="external_attention_entry" if roots else "paged_attention_entry",
        cores=cores,
        source=source,
        device_ids=(device,),
        endpoints=endpoints,
        outputs={"attention": tuple(outputs)},
        c2_reuse_mla=c2_reuse_mla,
    )


def _attention_layout(row, child, count, page_sites):
    """Keep FA rows in their requested order and choose each primary by page locality."""
    assigned = tuple(row)
    primary = {
        lane: int((child, assigned[lane]) not in page_sites and (child, assigned[5 + lane]) in page_sites)
        for lane in range(1, (count + 127) // 128 + 1)
    }
    return assigned, primary


def _window(visible, remote):
    if not remote:
        return visible, np.empty(0, "<i4")
    return compact_rows(visible)


def _require_worker(worker):
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed DSv4.1 device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", None):
        raise RuntimeError("unconfirmed DSv4.1 registration requires Worker teardown")
