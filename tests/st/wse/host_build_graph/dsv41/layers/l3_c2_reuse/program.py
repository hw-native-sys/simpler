# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile and launch a layer whose attention reuses an accepted selection."""

import hashlib
from pathlib import Path
from types import MappingProxyType

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...operators.ffn import program as ffn
from ...operators.indexer_k import program as key
from ...operators.mla_prolog import program as mla
from ...operators.sparse_attn import program as attention
from ..l0_swa.program import checked_children
from ..l2_c2_full import program as full
from ..l2_c2_full.program import LI_GROUPS, SOURCE_REVISION, create_binding

ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
# ── Program Build ─────────────────────


def build_reuse(*, build_dir):
    """Build one Reuse entry with the shared WO through local expert kernels."""
    directory = Path(build_dir)
    directory.mkdir(parents=True, exist_ok=True)
    children = checked_children(
        [
            *mla.mla_children(build_dir=directory / "front", c2_reuse=True),
            *attention.fa_children(build_dir=directory / "fa", c2_reuse=True),
            *ffn.local_tail_children(build_dir=directory),
        ]
    )
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(ORCHESTRATION), build_dir=str(directory)
    )
    return binary, children


# ── Resource Planning ─────────────────


def plan_fields(inputs):
    query, kv = _projection(inputs.get("pack_cores", ()) if inputs.get("graph_inputs") else ())
    pack = inputs["pack_cores"] if "pack_cores" in inputs else mla.mla_pack_cores(query)
    return dict(mla=mla.mla_plan(inputs, query, kv), fa=attention.fa_plan(inputs), **ffn.tail_plan(inputs, pack))


def register_c2(binding, tasks):
    """Register the sealed roots once. Batch cleanup also covers an unlaunched reader."""
    full.preflight(binding.worker, ())
    if tasks is not binding.tasks or full.arguments(tasks[0]) != binding.snapshot:
        raise ValueError("C2 Reuse roots changed before registration")
    binary, children = binding.built
    directions = {TensorArgType.INPUT: D.IN, TensorArgType.OUTPUT_EXISTING: D.OUT, TensorArgType.INOUT: D.INOUT}
    binding.layer_program = ChipCallable.build(
        platform="wsesim",
        signature=[directions[tag] for tag, _, _ in binding.snapshot[0]],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )
    handle = binding.worker.register(binding.layer_program)
    binding.batch.callback(binding.retire, False)
    binding.handle = handle
    return handle


# ── Request Preparation ───────────────


def graph_fields(inputs):
    """The parent graph supplies the exact selection and pool produced by Full."""
    query, kv = _projection(inputs.get("pack_cores", ()) if inputs.get("graph_inputs") else ())
    fields = mla.graph_fields(inputs, query, kv)
    fields.update(attention.graph_fields(inputs))
    fields.update(ffn.tail_graph_fields(inputs, inputs["pack_cores"]))
    return fields, plan_fields(inputs), query, kv


def prepare_c2(binding, inputs, scan=None, main=None):
    """Prepare a private window and tail against an independent or borrowed read-only cache."""
    batch = binding.batch
    full.preflight(binding.worker, ())
    if binding.worker is not batch.worker or inputs["options"]["layer"] != 3 or (scan is None) != (main is None):
        raise ValueError("C2 Reuse requires one Worker and a complete predecessor")
    if main is None:
        pool = _independent_pool(binding, inputs["incoming"])
        pages, source = None, None
    else:
        # The pair holds L2 pool, pages and FA headers through L3 readback. No cache upload is due.
        pool, pages = main["pool"], main["pages"]
        if len(scan) != (80 if pages else 8) or not np.array_equal(main["table"], inputs["attention"]["table"]):
            raise ValueError("C2 Reuse requires the original page mapping and matching selection sources")
        source = dict(table=main["table"], slots=pool.shapes[0])
        binding.upload = None

    # MLA fixes the pack placement. Each batch loads its own weights once and zeros its workspace.
    query_cores, kv_cores = _projection()
    pack = mla.mla_pack_cores(query_cores)
    plans = plan_fields(dict(inputs, pack_cores=pack))
    stages = binding.stages
    stages["mla"] = mla.bind_mla_fields(batch, inputs, query_cores, kv_cores)
    stages["fa"] = attention.bind_fa_fields(batch, inputs, scan=scan, main=source)
    stages.update(ffn.prepare_tail(batch, inputs, pack))
    models, model_layout = full._allocate_columns(batch, plans, stages, 0)
    workspaces, ws_layout = full._allocate_columns(batch, plans, stages, 1)
    binding.layout = dict(ModelWeights=model_layout, layer_workspace=ws_layout)
    return _ordered_roots(
        binding,
        pool,
        pages,
        models,
        workspaces,
        inputs["options"]["index_start"],
        cross=scan is not None and len(scan) == 8,
    )


def predecessor(worker, inputs, device_ids):
    incoming = inputs["incoming"]
    native = incoming.get("resident")
    if native is not None:
        native["lease"].verify(worker, native)
        if (
            native["worker"] is not worker
            or native["layer"] != 2
            or native["source_revision"] != SOURCE_REVISION
            or native["completion"] is not native["storage"].completion
        ):
            raise ValueError("L3 resident input requires this Worker's actual source L2 outputs")
        if tuple(native["device_ids"]) != tuple(device_ids) or native["storage"].worker is not worker:
            raise ValueError("L3 resident predecessor storage belongs to another placement or Worker")
        if not np.array_equal(native["table"], incoming["table"]):
            raise ValueError("L3 resident pool page table differs from the golden-bound predecessor")
        if native["selection_run_id"] != native["pool_run_id"]:
            raise ValueError("L3 selection and main cache originate from different L2 runs")
    elif incoming.get("cpu_fixture") is True:
        if incoming.get("provenance"):
            raise ValueError("L3 CPU fixtures cannot claim native provenance")
    elif not incoming.get("provenance"):
        raise ValueError("L3 file-backed inputs require verified predecessor provenance")
    else:
        _verify_archive(incoming)
    return native


# ── Execution ─────────────────────────


def deploy_reuse(worker, inputs, *, built, build_dir, device_ids=None, global_offset=160 << 20, config=None):
    """Run standalone Reuse once. The caller retains the batch through readback."""
    values = inputs if isinstance(inputs, dict) else vars(inputs)

    binding = create_binding(
        worker, built=built, build_dir=build_dir, device_ids=device_ids, global_offset=global_offset, config=config
    )
    native = predecessor(worker, values, binding.device_ids)
    lease = None
    scan = main = None
    if native is not None:
        # Transfer ownership before entering a new SRAM batch releases all other L2 allocations.
        lease = native["lease"]
        lease.producer.require_live()
        scan = lease.roots
        main = dict(pool=lease.pool, pages=(), table=native["table"])
        lease.state = "reading"
    else:
        home = worker.device_memory().get_base_addr(memory="global") + global_offset
        full.preflight(worker, ((home, values["incoming"]["pool"].nbytes),))
    batch = SramBinding(worker)
    try:
        with batch:
            binding.batch = batch
            tasks = prepare_c2(binding, values, scan, main)
            handle = register_c2(binding, tasks)
        submit_reuse(binding, tasks, handle)
        binding.predecessor = tuple(values["incoming"].get("provenance", ()))
        return binding
    except BaseException:
        binding.abort()
        raise
    finally:
        if lease is not None and not full.reclamation_pending(worker):
            lease.state = "consumed"
            lease.release()


def submit_reuse(binding, tasks, handle):
    """The pair submits only after L2 acceptance. Standalone uploads its own pool once."""

    full.preflight(binding.worker, ())
    if tasks is not binding.tasks or handle is not binding.handle or full.arguments(tasks[0]) != binding.snapshot:
        raise ValueError("C2 Reuse requires the sealed inputs and registration")
    if binding.upload is not None:
        home, payload, generation = binding.upload
        full.upload(binding.worker, home, payload, owner=generation)
        binding.upload = None
    run = binding.batch.launch(handle, tasks[0], binding.config)
    binding.wait(run)
    binding.retire()
    binding.outputs.update(ffn.expert_outputs(binding.stages["experts"]))
    binding.outputs["window"] = tuple(sorted(binding.stages["mla"]["window"], key=lambda ep: ep.core))


# ── Private Implementation ────────────


def _projection(pack=()):
    return tuple(
        zip(*(full._projection_rows(set(), {c % 30 for c in pack if c // 30 == r}) for r in range(4)), strict=True)
    )


def _ordered_roots(binding, pool, pages, models, workspaces, start, *, cross):
    """Splice direct child fields into the C2 Reuse signature in deployment order."""
    front, wo, experts, fa = (binding.stages[name]["args"] for name in ("mla", "wo", "experts", "fa"))
    root = TaskArgs()
    columns = {}
    indices = {id(args): 0 for args in (front, wo, experts, fa)}
    read, write, mutable = TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT

    def add(name, values, tag):
        columns[name] = tuple(values)
        for value in columns[name]:
            root.add_tensor(value, tag)

    def take(args, name, count, tag):
        start = indices[id(args)]
        stop = start + count
        if stop > args.tensor_count() or any(args.tag(i) != tag for i in range(start, stop)):
            raise ValueError(f"invalid C2 Reuse child direction or count for {name}")
        add(name, (args.tensor(i) for i in range(start, stop)), tag)
        indices[id(args)] = stop

    take(front, "Window", 80, mutable)
    add("layer_workspace", workspaces, mutable)
    take(front, "compact", 80, write)
    take(front, "slot_storage", 80, read)
    add("L2.compressed_pool", (pool,), read)
    take(front, "K221.gather_mask", 40, mutable)
    take(front, "HCQA.work", 80, mutable)
    take(front, "QANorm.packet", 80, write)
    take(front, "QKV.query", 64, write)
    take(front, "QKV.kv", 40, mutable)
    take(front, "Window.shard", 32, write)
    take(front, "MLA.hidden", 40, write)
    take(front, "MLA.qr", 64, write)
    take(wo, "WO.pack", 64, write)
    take(wo, "WO.local", 64, mutable)
    take(wo, "WO.reduce", 16, mutable)
    for field in ("WO.attention", "HCFFN.post_z", "HCFFN.xffn", "HCFFN.ffn_coeff"):
        take(wo, field, 80, write)
    take(front, "first.x", 80, read)
    take(front, "first.pre_mix", 80, read)
    take(front, "rotation", 96, read)
    add("ModelWeights", models, read)
    for slot in range(3):
        take(experts, f"Gate.requests[{slot}]", 1, read)
        if slot < 2:
            take(experts, f"Gate.external_q[{slot}]", 1, read)
            take(experts, f"Gate.external_s[{slot}]", 1, read)
    take(experts, "Gate.selection", 8, write)
    take(experts, "Gate.pair", 3, write)
    take(experts, "Gate.dispatch.routed", 72, write)
    take(experts, "Gate.dispatch.shared", 36, mutable)
    take(experts, "FFN.output.routed", 3, write)
    take(experts, "FFN.output.shared", 1, mutable)

    # The context fixes the number of K134 readers independently of the supplied pool.
    segments = 8 if start == 1 else 32
    take(fa, "fa_result", 16, write)
    if pages is None:
        take(fa, "fa_records", 2 * segments, write)
    take(fa, "fa_meta", 80, read)
    take(fa, "fa_mask", 80, read)
    take(fa, "page_pos", 16, read)
    if pages is None:
        take(fa, "FA.pages.CPU", segments, read)
        take(fa, "Reuse.ids", segments, read)
    elif cross:
        if segments != 8:
            raise ValueError("cross-batch C2 requires short roots")
        take(fa, "FA.pages.C2", segments, read)
        take(fa, "Reuse.roots", 8, read)
    else:
        if len(pages) != 4:
            raise ValueError("C2 Reuse requires all four producer page copies")
        add("Cache.main_pages", pages, read)
        take(fa, "FA.pages.C2", segments, read)
        take(fa, "Reuse.headers", segments, read)
    for args in (front, wo, experts, fa):
        if indices[id(args)] != args.tensor_count() or args.scalar_count():
            raise ValueError("unexpected C2 Reuse child arguments")
    _validate_ranges(root, start, resident=pages is not None, cross=cross)

    memory = binding.worker.device_memory()
    window = memory.get_base_addr(memory="global")
    address = int.from_bytes(pool.buffer.body, "little") + pool.byte_offset
    if not window.base <= address < address + pool.shapes[0] * 320 <= window.base + window.nbytes:
        raise ValueError("C2 Reuse requires a home GM pool")
    binding.roots = MappingProxyType(columns)
    binding.tasks = (root,)
    binding.snapshot = full.arguments(root)
    return binding.tasks


def _validate_ranges(root, start, *, resident, cross):
    """Validate the read-only L2 pool and the K134 page and selection columns before registration."""
    if start not in (1, 131064):
        raise ValueError("unexpected C2 Reuse context")
    slots, segments = (256, 8) if start == 1 else (65536, 32)
    # The resident source borrows four main tables. CPU input reserves two record buffers per reader.
    first = 1771 + 192 + (0 if cross else 4 if resident else 2 * segments)
    end = first + 2 * segments
    if (root.tensor_count(), root.scalar_count()) != (end, 0):
        raise ValueError("unexpected C2 Reuse field count")
    pool = root.tensor(360)
    if (
        root.tag(360) != TensorArgType.INPUT
        or DataType(pool.dtype) != DataType.UINT8
        or tuple(pool.shapes) != (slots, 320)
        or tuple(pool.strides) != (320, 1)
    ):
        raise ValueError("invalid C2 Reuse pool")
    if resident and not cross:
        for i in range(first - 4, first):
            table = root.tensor(i)
            if (
                root.tag(i) != TensorArgType.INPUT
                or DataType(table.dtype) != DataType.UINT32
                or tuple(table.shapes) != (slots // 128,)
                or tuple(table.strides) != (1,)
            ):
                raise ValueError("invalid C2 Reuse main page table")
    for i in range(first, end):
        field = root.tensor(i)
        if (
            root.tag(i) != TensorArgType.INPUT
            or DataType(field.dtype) != DataType.UINT8
            or tuple(field.strides) != (1,)
            or field.shapes[0] % 4
        ):
            raise ValueError("expected UINT8 C2 Reuse pages and selections")


def _independent_pool(binding, incoming):
    pool = incoming["pool"]
    worker = binding.worker
    memory = worker.device_memory()
    offset = binding.next_global_offset
    if offset % 64 or pool.dtype != np.uint8 or pool.shape not in ((256, 320), (65536, 320)):
        raise ValueError("invalid C2 Reuse compressed pool")

    window = memory.get_base_addr(memory="global")
    if offset < 0 or offset + pool.nbytes > window.nbytes:
        raise ValueError("invalid C2 Reuse pool interval")
    home = window + offset
    target = key.region("C2 Reuse pool", home, pool.nbytes)
    generation = key.CacheGeneration(binding.worker, (target,)).reserve(binding.batch)
    binding.upload = (home, pool.tobytes(), generation)
    binding.next_global_offset = offset + pool.nbytes
    return home.tensor(pool.shape, DataType.UINT8)


def _verify_archive(incoming):
    reads = incoming["provenance"]
    owners = [(item["tensor"], item["owner"]) for item in reads]
    expected = [("compressed_pool", 2**32 - 1), ("compressed_pages", 0)]
    expected.extend(("selected_positions", group[0]) for group in LI_GROUPS)
    if owners != expected or any(item["layer"] != 2 for item in reads):
        raise ValueError("L3 requires the ordered L2 pool, pages and eight selection roots")
    generations = {(item["run_id"], item["execution_sha256"]) for item in reads}
    if len(generations) != 1 or not all(next(iter(generations))):
        raise ValueError("L3 file inputs must share one completed L2 generation")

    def verify(item, array):
        if array.nbytes != item["bytes"] or hashlib.sha256(array).hexdigest() != item["sha256"]:
            raise ValueError(f"L3 predecessor payload changed for {item['tensor']}")

    verify(reads[0], incoming["pool"])
    verify(reads[1], incoming["table"])
    for item, ids in zip(reads[2:], incoming["ids"], strict=True):
        if ids.dtype != np.dtype("<i4") or ids.ndim != 1 or len(ids) > 512:
            raise ValueError("invalid L3 selection payload")
        record = np.full(513, -1, dtype="<i4")
        record[0] = len(ids)
        record[1 : 1 + len(ids)] = ids
        verify(item, record)
