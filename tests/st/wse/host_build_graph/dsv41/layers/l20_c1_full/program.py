# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One native C1 cache writer, index projection, selection, attention and expert chain."""

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, DataType, TaskArgs, TensorArgType
from simpler.worker import RunHandle
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ...operators.c1_compressor import program as compressor
from ...operators.ffn import program as ffn
from ...operators.indexer_k import program as key
from ...operators.indexer_qw import program as index
from ...operators.mla_prolog import program as mla
from ...operators.retrieval import program as retrieval
from ...operators.sparse_attn import program as attention
from ..l0_swa.program import checked_children

# ── Program Build ─────────────────────


def children(root, *, keep=False, compiled=None):
    return [
        *mla.mla_children(build_dir=root / "front", compensated=True, compiled=compiled),
        *compressor.c1_children(build_dir=root / "cache", compiled=compiled),
        *index.index_children(build_dir=root / "index", compiled=compiled),
        *retrieval.scan_children(build_dir=root / "scan", c1=True),
        *attention.fa_children(build_dir=root / "fa", c2_reuse=False, c1=True, compiled=compiled),
        *ffn.local_tail_children(
            build_dir=root, compensated_wo_a=True, compensated_projection=True, keep=keep, compiled=compiled
        ),
    ]


def build(*, build_dir):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    leaves = checked_children(children(root))
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration("host_build_graph", str(source), build_dir=str(root))
    return binary, leaves


# ── Resource Planning ─────────────────

CORES = tuple(30 * r + c for r in range(4) for c in range(30))


@dataclass(frozen=True)
class Layout:
    start: int
    sites: tuple
    rows: tuple
    merges: tuple
    cache_sites: frozenset
    rescan: bool

    @property
    def slots(self):
        return self.sites


def positions(inputs, *, rescan=False):
    opts = inputs["options"]
    start = opts["index_start"]
    if opts["index_ratio"] != 1 or type(start) is not int or not 0 <= start <= 131064:
        raise ValueError("invalid C1 history position")
    sites = tuple(
        tuple((0, 30 * (t // 2) + 3 * (t % 2) + col + 6 * lane) for col in range(3) for lane in range(5))
        for t in range(8)
    )
    rows = tuple(tuple(f.rows for f in retrieval.partition(start + t + 1, rescan=rescan)) for t in range(8))
    return Layout(start, sites, rows, tuple(group[0] for group in sites), frozenset((0, i) for i in range(8)), rescan)


def projection(placement, inputs):
    """Keep the fourteen fixed FA matches, then minimize remote QB and pack reads."""
    active = set()
    if placement is not None:
        active = {
            core
            for sites, rows in zip(placement.sites, placement.rows, strict=True)
            for (_, core), count in zip(sites, rows, strict=True)
            if count
        }
    heads = set(inputs.get("pack_cores", ()))

    def region(r):
        local = {c - 30 * r for c in active if c // 30 == r}
        target = {c - 30 * r for c in heads if c // 30 == r}

        def candidates():
            for a, b in combinations(range(2, 20, 3), 2):
                q = (*range(0, 20, 3), a, *range(1, 20, 3), b)
                for pair in combinations(range(20, 30, 3), 2):
                    cache = (21, 22, 24, 25, 27, 28, *pair)
                    cost = (
                        len(local.difference(q)),
                        len(target.difference(q, cache)),
                        len({8, 17, 26, 29}.difference(q, cache)),
                    )
                    yield cost, q, (*cache, *(c for c in range(20, 30, 3) if c not in pair))

        return min(candidates())[1:]

    return tuple(zip(*(region(r) for r in range(4)), strict=True))


@dataclass
class Binding:
    worker: object
    batch: object
    args: object
    stages: dict
    layout: dict | list[tuple[int, str, int, bool, int]]
    built: tuple
    layers: dict[int, "Binding"] = field(default_factory=dict, init=False)
    completion: RunHandle | None = None
    outputs: dict = field(default_factory=dict)
    handle: object = None
    program: object = None

    resident_inputs: dict = field(default_factory=dict)
    layer_contract: dict = field(default_factory=dict)
    capture_prefix: str = ""
    next_global_offset: int = 0
    pool: Endpoint | None = None

    @property
    def headers(self):
        return self.stages["scan"]["headers"]

    @property
    def device_ids(self):
        return (self.worker._config.get("device_id", 0),)

    @property
    def runs(self):
        return (self.completion,) if self.completion is not None else ()

    def close(self):
        try:
            self.batch.close()
        except BaseException:
            self.worker._dsv41_pending = (self, self.handle)
            raise


def require_available(worker):
    if vars(worker).get("_dsv41_pending") is not None:
        raise RuntimeError("unconfirmed C1 reclamation requires Worker teardown")
    if vars(worker).get("_dsv41_lost_registration"):
        raise RuntimeError("unconfirmed C1 registration requires Worker teardown")


def validate_request(worker, device_ids, inputs, number, offset):
    require_available(worker)
    actual = worker._config.get("device_id", 0)
    if worker.level != 2 or device_ids is not None and tuple(device_ids) != (actual,):
        raise ValueError("C1 requires one selected L2 Device")
    options = inputs["options"]
    if options["layer"] != number or options["index_ratio"] != 1 or options["index_start"] not in (8, 131064):
        raise ValueError("invalid standalone C1 layer or context")
    capacity = 256 if options["index_start"] == 8 else 131072
    source = inputs["attention"] if number == 20 else inputs["incoming"]
    pool = source["pool"]
    if pool.dtype != np.uint8 or pool.shape != (capacity, 320):
        raise ValueError("invalid C1 compressed pool extent")
    if not np.array_equal(source["table"], inputs["attention"]["table"]):
        raise ValueError("C1 main page order differs from the producer")
    return pool_address(worker, offset, pool.nbytes)


def pool_address(worker, offset, size):
    """Check the GM write before a new SRAM batch retires the producer."""
    if type(offset) is not int or offset < 0 or offset % 64:
        raise ValueError("C1 pool requires a nonnegative 64-byte-aligned offset")
    home = worker.device_memory().get_base_addr(memory="global")
    if offset + size > home.nbytes:
        raise ValueError("C1 pool exceeds GM")
    address = home + offset
    require_available(worker)
    if size <= 0:
        raise ValueError("empty C1 pool")
    key.check_retained_write(worker, address.base, size)
    return address


def reserve_pool(batch, home, size):
    target = key.region("C1 pool", home, size)
    return key.CacheGeneration(batch.worker, (target,)).reserve(batch)


def upload_pool(batch, home, pool, *, owner=None):
    if owner is None:
        owner = reserve_pool(batch, home, pool.nbytes)
    key.upload(batch.worker, home, pool.tobytes(), owner=owner)


def plan_fields(inputs, placement, query, kv, pack):
    return dict(
        mla=mla.mla_plan(inputs, query, kv),
        cache=compressor.c1_plan(inputs),
        index=index.index_plan(inputs, placement, query),
        scan=retrieval.scan_plan(inputs, placement),
        fa=attention.fa_plan(inputs),
        **ffn.tail_plan(inputs, pack),
    )


# ── Request Preparation ───────────────


def bind_columns(batch, plans, stages, kind):
    """Allocate each requested physical Core once and keep stage slices 128-byte aligned."""
    tensors = []
    layout = {}
    owners = sorted(set().union(*(plan[kind] for plan in plans.values())))
    for core in owners:
        parts = []
        length = 0
        for stage, plan in plans.items():
            value = plan[kind].get(core)
            if value is None:
                continue
            size = len(value) if kind == 0 else value
            if type(size) is not int or size < 0:
                raise ValueError(f"invalid {stage} size for core {core}")
            if not size:
                continue
            offset = (length + 127) & ~127
            parts.append((stage, offset, size))
            length = offset + size
        if not length:
            continue
        payload = bytearray(length)
        for stage, offset, size in parts:
            data = plans[stage][0][core] if kind == 0 else stages[stage].get("init", {}).get(core)
            if data is not None:
                if len(data) != size:
                    raise ValueError(f"{stage} initializer length differs")
                payload[offset : offset + size] = data
        memory = batch.worker.device_memory()
        addresses = memory.alloc_local((core,), shape=(length,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, addresses)
        address = addresses[0]
        tensor = address.tensor((length,), DataType.UINT8)
        register = batch.input if kind == 0 else batch.workspace
        register(tensor, child=0, core=core, address=address, data=bytes(payload))
        tensors.append(tensor)
        layout[core] = tuple(parts)
    return tuple(tensors), layout


def bind_layer(batch, stages, plans, pool, *, writer, count):
    """The GM home at 360 separates slots and gather masks for each standalone layer."""
    weights, model_layout = bind_columns(batch, plans, stages, 0)
    workspace, ws_layout = bind_columns(batch, plans, stages, 1)
    if tuple(model_layout) != CORES or tuple(ws_layout) != CORES:
        raise ValueError("invalid C1 storage owners")
    args = TaskArgs()

    def append(part, first=0, end=None):
        if part.scalar_count():
            raise ValueError("unexpected scalar in C1 layer")
        for j in range(first, part.tensor_count() if end is None else end):
            args.add_tensor(part.tensor(j), part.tag(j))

    front = stages["mla"]["args"]
    if front.tensor_count() != 936:
        raise ValueError("invalid C1 MLA signature")
    append(front, 0, 80)
    for t in workspace:
        args.add_tensor(t, TensorArgType.INOUT)
    append(front, 80, 240)
    args.add_tensor(pool, TensorArgType.INOUT if writer else TensorArgType.INPUT)
    append(front, 240, 680)
    append(stages["wo"]["args"])
    append(front, 680)
    for t in weights:
        args.add_tensor(t, TensorArgType.INPUT)
    append(stages["experts"]["args"])
    if args.tensor_count() != 1771:
        raise ValueError("invalid C1 tail signature")
    for name in ("index", "cache", "host_split", "fa", "scan"):
        if name in stages:
            append(stages[name]["args"])
    if args.tensor_count() != count:
        raise ValueError(f"expected {count} C1 fields, got {args.tensor_count()}")
    # A fixed transform lives in each reader's model. An explicit transform has a typed request column.
    if "index" in stages:
        mode = stages["index"].get("transform", 0)
        matrices = stages["index"].get("matrices", ())
        if mode not in (0, 1, 2) or bool(matrices) != (mode == 2):
            raise ValueError("invalid C1 transform signature")
        short = pool.shapes[0] == 256
        if mode == 2 and len(matrices) != (16 + int(writer) if short else 120):
            raise ValueError("C1 transform reader count differs")
        for rank, matrix in enumerate(matrices):
            # In a short Post, the sender-only blocks have byte rows in this slot. K reads BF16.
            byte_row = short and (rank != 0 or not writer)
            dtype, shape = (DataType.UINT8, (32768,)) if byte_row else (DataType.BFLOAT16, (128, 128))
            if DataType(matrix.dtype) != dtype or tuple(matrix.shapes) != shape:
                raise ValueError("invalid C1 transform encoding")
            args.add_tensor(matrix, TensorArgType.INPUT)
        if mode:
            args.add_scalar(mode)
    return args, dict(ModelWeights=model_layout, layer_workspace=ws_layout)


def prepare_in_graph(batch, inputs, placement=None):
    """The graph owner allocates shared columns after all layer roles are known."""
    values = dict(inputs, compensated_wq_b=True, publish_layer_output=True)
    placement = placement or positions(values, rescan=False)
    query, kv = projection(placement, values)
    pack = values.get("pack_cores", mla.mla_pack_cores(query))
    fields = mla.graph_fields(values, query, kv)
    fields.update(compressor.graph_fields(values))
    fields.update(index.graph_fields(values, placement, query))
    fields.update(retrieval.graph_fields(values, placement))
    fields.update(attention.graph_fields(values, placement))
    fields.update(ffn.tail_graph_fields(values, pack))
    return fields, plan_fields(values, placement, query, kv, pack), query, kv


def prepare(worker, inputs, *, built, device_ids=None, global_offset=160 << 20):
    require_available(worker)
    values = dict(inputs if isinstance(inputs, dict) else vars(inputs), compensated_wq_b=True)
    opts = values["options"]
    if len(values["index"]["history"][-2]) or opts.get("index_history_basis") is not None:
        index.require_index_cache_basis(opts.get("index_history_basis"), opts)
    offset = values["attention"].get("pool_offset")
    if offset is None:
        offset = global_offset
    values["attention"] = dict(values["attention"], pool_offset=offset)
    home = validate_request(worker, device_ids, values, 20, offset)
    placement = positions(values, rescan=False)
    query, kv = projection(placement, values)
    with SramBinding(worker) as batch:
        stages = dict(mla=mla.bind_mla_fields(batch, values, query, kv))
        stages["cache"] = compressor.bind_c1_fields(batch, values)
        pool = stages["cache"]["pool"]
        table = values["attention"]["table"]
        stages["index"] = index.bind_index_fields(batch, values, placement, query)
        stages["scan"] = retrieval.bind_scan_fields(batch, values, placement)
        stages["fa"] = attention.bind_fa_fields(
            batch, values, c1=True, scan=stages["scan"]["headers"], main=dict(table=table, slots=pool.shapes[0])
        )
        pack = stages["mla"]["pack_cores"]
        stages.update(ffn.prepare_tail(batch, values, pack))
        plans = plan_fields(values, placement, query, kv, pack)
        count = 2364 if opts["index_start"] == 8 else 2740
        args, layout = bind_layer(batch, stages, plans, pool, writer=True, count=count)
    binding = Binding(worker, batch, args, stages, layout, built)
    binding.layer_contract = dict(index_cache_basis=index.index_cache_basis(opts))
    size = values["attention"]["pool"].nbytes
    binding.pool = Endpoint(home, size, 0, 0, binding.device_ids[0])
    binding.next_global_offset = offset + size
    return binding


# ── Execution ─────────────────────────


def _retire(binding, *, failed=False):
    worker = binding.worker
    handle = binding.handle
    if handle is None:
        return
    binding.handle = None
    try:
        worker.unregister(handle)
    except BaseException as error:
        lost = vars(worker).setdefault("_dsv41_lost_registration", [])
        lost.append((handle, type(error).__name__, str(error)))
        if not failed:
            raise


def execute(binding, config):
    """Retain the exact callable and its columns until the submitting batch confirms retirement."""
    require_available(binding.worker)
    binary, children = binding.built
    args = binding.args
    tags = {TensorArgType.INPUT: D.IN, TensorArgType.OUTPUT_EXISTING: D.OUT, TensorArgType.INOUT: D.INOUT}
    batch, worker = binding.batch, binding.worker
    config = config or CallConfig()
    binding.capture_prefix = config.output_prefix
    if binding.capture_prefix and "mla" in binding.stages:
        config.output_prefix = binding.capture_prefix + "-layer"
    cache = binding.stages.get("cache")
    try:
        if binding.pool is not None:
            key.check_retained_write(
                worker, binding.pool.address.base, binding.pool.nbytes, owner=cache["pool_generation"]
            )
        binding.program = ChipCallable.build(
            platform="wsesim",
            signature=[tags[args.tag(i)] for i in range(args.tensor_count())] + [D.SCALAR] * args.scalar_count(),
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=binary,
            children=children,
        )
        binding.handle = worker.register(binding.program)
        if cache:
            cache["publish"]()
            cache["begin_updates"]()
    except BaseException as error:
        try:
            binding.close()
        except BaseException as cleanup:
            raise error from cleanup
        _retire(binding, failed=True)
        raise
    run = None
    try:
        run = batch.launch(binding.handle, args, config)
        if cache:
            cache["submitted"](run)
        try:
            batch.wait(run, timeout=1200)
        except TimeoutError:
            if run.finalized:
                raise
            batch.wait(run, timeout=1200)
    except BaseException as error:
        # A lost launch acknowledgement can leave the worker quarantined even without a Run.
        try:
            binding.close()
        except BaseException as cleanup:
            if cache:
                cache["finish_updates"](run, error, confirmed=False)
            raise error from cleanup
        if cache:
            cache["finish_updates"](run, error, confirmed=True)
        _retire(binding, failed=True)
        raise
    try:
        if cache:
            cache["finish_updates"](run)
        _retire(binding)
    except BaseException as error:
        try:
            binding.close()
        except BaseException as cleanup:
            raise error from cleanup
        _retire(binding, failed=True)
        raise
    binding.completion = run


def deploy(worker, inputs, *, built, device_ids=None, config=None, global_offset=160 << 20):
    binding = prepare(worker, inputs, built=built, device_ids=device_ids, global_offset=global_offset)
    execute(binding, config)
    try:
        binding.stages.update(placements={}, projection_group=6)
        binding.outputs = resident_outputs(binding)
        return binding
    except BaseException:
        binding.close()
        raise


# ── Results ───────────────────────────


def resident_outputs(binding):
    if binding.completion is None or not binding.completion.finalized:
        raise ValueError("C1 requires a completed layer Run")
    stages = binding.stages
    result = ffn.expert_outputs(stages["experts"])
    result["window"] = tuple(sorted(stages["mla"]["window"], key=lambda ep: ep.core))
    result["selected_records"] = binding.headers[::10]
    result["selection_fa"] = {(b // 10, (b % 10) // 5, b % 5): ep for b, ep in enumerate(binding.headers)}
    result["cand_pool"] = stages["scan"]["candidate"]
    result["candidate_blocks"] = tuple(result["cand_pool"][30 * (t // 2) + 3 * (t % 2)] for t in range(8))
    result["compressed_pool"] = (binding.pool,)
    for name in ("split_k", "split_s", "combined_k", "combined_pages", "main_pages"):
        result[name] = stages["cache"][name]
    return result
