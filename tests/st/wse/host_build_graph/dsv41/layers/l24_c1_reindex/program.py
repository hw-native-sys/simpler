# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One C1 projection, candidate rescore and paged attention layer."""

from pathlib import Path

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...operators.ffn import program as ffn
from ...operators.indexer_qw import program as index
from ...operators.mla_prolog import program as mla
from ...operators.retrieval import program as retrieval
from ...operators.sparse_attn import program as attention
from ..l0_swa.program import checked_children
from ..l20_c1_full import program as c1

# ── Program Build ─────────────────────


def children(root, *, keep=False):
    return [
        *mla.mla_children(build_dir=root / "front", compensated=True),
        *index.index_children(build_dir=root / "index"),
        *retrieval.scan_children(build_dir=root / "scan", c1=True),
        *attention.fa_children(build_dir=root / "fa", c2_reuse=False, c1=True),
        *ffn.local_tail_children(build_dir=root, compensated_wo_a=False, compensated_projection=True, keep=keep),
    ]


def build(*, build_dir):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    leaves = checked_children(children(root))
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler("wsesim").compile_orchestration("host_build_graph", str(source), build_dir=str(root))
    return binary, leaves


# ── Resource Planning ─────────────────


def plan_fields(inputs, placement, query, kv, pack):
    return dict(
        mla=mla.mla_plan(inputs, query, kv),
        index=index.index_plan(inputs, placement, query),
        scan=retrieval.scan_plan(inputs, placement),
        fa=attention.fa_plan(inputs),
        **ffn.tail_plan(inputs, pack),
    )


# ── Request Preparation ───────────────


def prepare_in_graph(batch, inputs, placement=None):
    """The graph owner allocates shared columns after all layer roles are known."""
    values = dict(inputs, compensated_wq_b=True, publish_layer_output=True)
    placement = placement or c1.positions(values, rescan=True)
    query, kv = c1.projection(placement, values)
    pack = values.get("pack_cores", mla.mla_pack_cores(query))
    fields = mla.graph_fields(values, query, kv)
    fields.update(index.graph_fields(values, placement, query))
    fields.update(retrieval.graph_fields(values, placement))
    fields.update(attention.graph_fields(values, placement))
    fields.update(ffn.tail_graph_fields(values, pack))
    return fields, plan_fields(values, placement, query, kv, pack), query, kv


def validate_split(source, capacity):
    replicas = []
    for name, width in (("split_k", 64), ("split_s", 4)):
        data = np.asarray(source[name])
        if data.dtype != np.uint8 or data.shape != (capacity, width):
            raise ValueError(f"invalid L20 {name} replica")
        replicas.append(data)
    return replicas


def bind_host_split(batch, replicas):
    args = TaskArgs()
    memory = batch.worker.device_memory()
    for data in replicas:
        addresses = memory.alloc_local(tuple(range(8)), shape=data.shape, dtype=DataType.UINT8)
        batch.callback(memory.free_local, addresses)
        payload = data.tobytes()
        for core, address in enumerate(addresses):
            tensor = address.tensor(data.shape, DataType.UINT8)
            batch.input(tensor, child=0, core=core, address=address, data=payload)
            args.add_tensor(tensor, TensorArgType.INPUT)
    return dict(args=args)


def prepare(worker, inputs, *, built, device_ids=None, global_offset=160 << 20):
    c1.require_available(worker)
    values = dict(inputs if isinstance(inputs, dict) else vars(inputs), compensated_wq_b=True)
    opts = values["options"]
    incoming = values["incoming"]
    index.require_index_cache_basis(incoming.get("index_cache_basis"), opts)
    home = c1.validate_request(worker, device_ids, values, 24, global_offset)
    replicas = validate_split(incoming["read_only_cache"], 128 if opts["index_start"] == 8 else 131072)
    placement = c1.positions(values, rescan=True)
    query, kv = c1.projection(placement, values)
    with SramBinding(worker) as batch:
        stages = dict(mla=mla.bind_mla_fields(batch, values, query, kv))
        pool = home.tensor(incoming["pool"].shape, DataType.UINT8)
        table = incoming["table"]
        stages["host_split"] = bind_host_split(batch, replicas)
        stages["index"] = index.bind_index_fields(batch, values, placement, query)
        stages["scan"] = retrieval.bind_scan_fields(batch, values, placement)
        stages["fa"] = attention.bind_fa_fields(
            batch, values, c1=True, scan=stages["scan"]["headers"], main=dict(table=table, slots=pool.shapes[0])
        )
        pack = stages["mla"]["pack_cores"]
        stages.update(ffn.prepare_tail(batch, values, pack))
        plans = plan_fields(values, placement, query, kv, pack)
        count = 2315 if opts["index_start"] == 8 else 2699
        args, layout = c1.bind_layer(batch, stages, plans, pool, writer=False, count=count)
        owner = c1.reserve_pool(batch, home, incoming["pool"].nbytes)
    try:
        c1.upload_pool(batch, home, incoming["pool"], owner=owner)
    except BaseException:
        batch.close()
        raise
    binding = c1.Binding(worker, batch, args, stages, layout, built)
    binding.resident_inputs = incoming
    binding.next_global_offset = global_offset + incoming["pool"].nbytes
    return binding


# ── Execution ─────────────────────────
def deploy(worker, inputs, *, built, device_ids=None, config=None, global_offset=160 << 20):
    binding = prepare(worker, inputs, built=built, device_ids=device_ids, global_offset=global_offset)
    c1.execute(binding, config)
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
    return result
