# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One native C1 cache writer, index projection, selection, attention and expert chain."""

from contextlib import ExitStack, nullcontext
from pathlib import Path

from simpler.wse import SramBinding

from ...common import fixed_global_regions as storage
from ...common.candidate_pool import Publication, Selection
from ...common.deployment import LI_GROUPS
from ...common.indexer_build import qw_children
from ...common.indexer_qw import index_cache_basis, require_index_cache_basis
from ...operators.c1_compressor import program as compressor
from ...operators.k import program as key
from ...operators.retrieval import program as retrieval
from ...operators.sparse_attn import program as attention
from ..l0_swa.kernels.orchestration.deploy import output_bindings
from ..l0_swa.program import build_backbone, compile_children, create_binding
from ..l2_c2_full.kernels.orchestration import cache_producers
from ..l2_c2_full.program import _abort_updates
from ..l3_c2_reuse.kernels.orchestration.deploy import admit_host_pool
from ..l3_c2_reuse.program import register_layer
from ..retirement import deployment
from .kernels.orchestration import deploy as planner
from .kernels.orchestration.deploy import MIB

ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
__all__ = ["build", "deploy", "resident_outputs"]


def indexed_children(built, root):
    descriptor = built["_layer"]
    options = dict(platform=descriptor.platform, pto_isa_root=descriptor.pto_isa_root)
    return [
        *compile_children(descriptor, include_front=True),
        *qw_children(build_dir=root / "index", **options),
        *retrieval.children(build_dir=root / "scan", pto_isa_root=descriptor.pto_isa_root),
    ]


def build(
    platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False, k_postprocess="single_pe_sram"
):
    root = Path(build_dir)
    programs = build_backbone(
        platform,
        build_dir=root / "output_ffn",
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        flash_norm=True,
        recipes_dispatch=True,
        recipes_bf16=True,
        compensated_wo_a=True,
        compensated_projection=True,
    )
    options = dict(platform=platform, pto_isa_root=pto_isa_root)
    programs["children"] = [
        *indexed_children(programs, root),
        *compressor.children(build_dir=root / "compressor", **options),
        *key.children(build_dir=root / "key", k_postprocess=k_postprocess, **options),
    ]
    return programs


def prepare_publication(binding, prepared, inputs, *, shared=False, source=None):
    cache, scan = prepared.cache, prepared.scan
    if cache is not None:
        cache_producers.publish_static(cache)
    attention.publish_pool(prepared.attention)
    if cache is not None:
        publication = Publication(binding, scan, cache.main_cache, cache.index_cache, inputs["options"]["index_start"])
        if not shared:
            publication.stack.callback(cache.sources.stack.pop_all().close)
            publication.stack.callback(prepared.destinations.pop_all().close)
        return publication
    for image, _ in scan.images:
        image.retire_with(binding.batch)
    if source is not None:
        return Selection(binding, scan, source=source)
    if scan.candidate_publication is not None:
        selection = Selection(binding, scan)
        selection.stack.callback(prepared.destinations.pop_all().close)
        return selection
    return None


def _submit(binding, prepared, handle, permit):
    worker, batch = binding.worker, binding.batch
    scan, cache, tasks = prepared.scan, prepared.cache, prepared.tasks
    binding.bindings.require_live(batch, tasks)
    prepared.index.validate()
    prepared.attention.validate()
    scan.validate(permit=permit)
    config = binding.config_for("layer")

    def root(orch, _args, _config):
        spans = storage.begin_writes(worker, scan.fixed_writes, permit=permit)
        orch.submit_next_level_group(handle, tasks, config, workers=list(range(4)))
        if permit is not None:
            storage.written(permit, spans)

    if cache is not None:
        cache_producers.begin_updates(cache)
    run = None
    try:
        run = batch.launch(root)
        if cache is not None:
            cache_producers.submitted(cache, run)
        binding.complete(run, retry_timeout=True)
        if binding.calls.completed[-1] is not run:
            raise ValueError("C1 requires the completed layer submission")
    except BaseException as error:
        if cache is not None:
            _abort_updates(binding, cache, run, error)
        raise
    if cache is not None:
        binding.outputs.update(cache_producers.finish_updates(cache, run))
    binding.calls.retire(handle)


def run_indexed(binding, inputs, source, prepare, **kwargs):
    """Hold the candidate and cache writers until the entire device chain has retired."""
    if "pool_offset" in kwargs:
        admit_host_pool(binding.worker, binding.device_ids, kwargs["pool_offset"], inputs["attention"]["pool"])
    else:
        admit_host_pool(binding.worker, binding.device_ids, binding.next_global_offset, inputs["incoming"]["pool"])
    retirement = ExitStack()
    with SramBinding(binding.worker) as batch:
        batch.callback(retirement.close)
        binding.batch = batch
        prepared = binding.indexed = prepare(binding, inputs, **kwargs)
        handle = register_layer(binding, prepared.tasks, source, children=binding.built["children"])
    publication = prepare_publication(binding, prepared, inputs)
    if prepared.cache is not None:
        retirement.callback(publication.retire_batch)
    scan = prepared.scan
    with publication.held.writer(scan.fixed_writes) if publication else nullcontext() as permit:
        _submit(binding, prepared, handle, permit)
    if publication is not None:
        publication.seal()
        if prepared.cache is not None:
            prepared.cache.sources.main.replaceable = True
    indexed_outputs(binding, inputs)


def indexed_outputs(binding, inputs):
    scan = binding.indexed.scan
    output_bindings(binding)
    binding.outputs.update(scan.outputs)
    binding.outputs["selected_records"] = tuple(scan.output_addresses["selected_positions"][g[0]] for g in LI_GROUPS)
    binding.outputs["provenance"] = inputs.get("incoming", {}).get("provenance", [])


def deploy(  # noqa: PLR0913
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    stage_placements=None,
    pto_isa_root=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    binding = create_binding(
        worker,
        stage_placements=stage_placements,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
    )
    offset = prepare_contract(binding, inputs)
    with deployment(binding):
        run_indexed(
            binding,
            inputs,
            ORCHESTRATION,
            planner.prepare,
            pool_offset=offset,
        )
        return binding


def prepare_contract(binding, inputs):
    opts = inputs["options"]
    history_basis = opts.get("index_history_basis")
    if len(inputs["index"]["history"][-2]) or history_basis is not None:
        require_index_cache_basis(history_basis, opts)
    binding.layer_contract = dict(
        index_cache_basis=index_cache_basis(opts),
        dsv41_layer=inputs["options"]["layer"],
        predecessor_outputs=inputs.get("incoming", {}).get("provenance", []),
        task_traffic_peer_bytes=True,
        max_steps=inputs["options"].get("step_budget", 2_000_000_000),
    )
    return pool_offset(inputs, binding.next_global_offset)


def pool_offset(inputs, default):
    offset = inputs["attention"].get("pool_offset")
    if offset is None:
        offset = default
    if type(offset) is not int or offset < 0 or offset % 64:
        raise ValueError("L20 pool_offset must be a nonnegative GM byte offset aligned to 64")
    return offset


def resident_outputs(binding):
    """Expose the same live L20 cache and candidate records without Host round trips."""
    main, index = binding.outputs["main_cache"], binding.outputs["index_cache"]
    pool = main["pool"]
    pool_end = pool["global_offset"] + pool["nbytes"]
    high_watermark = (max(binding.next_global_offset, pool_end) + 63) // 64 * 64
    return dict(
        pool=main["pool"],
        table=main["table"],
        pool_binding=main["pool"]["home_tensors"],
        pool_slots=main["pool"]["shape"][0],
        index_cache=index,
        index_cache_basis=binding.layer_contract["index_cache_basis"],
        cand_pool=binding.outputs["cand_pool"],
        completion=binding.completion,
        global_high_watermark=high_watermark,
        provenance=binding.outputs["provenance"],
    )
