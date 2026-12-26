# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the L2 C2 decode layer and issue one native four-Device invocation."""

import logging
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ChipCallable
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions, indexer_qw
from ...common.deployment import require_die
from ...common.indexer_build import qw_children
from ...operators.c2_compressor import program as compressor
from ...operators.k import program as index_key
from ...operators.mla_prolog import program as mla_program
from ...operators.retrieval import program as retrieval
from ...operators.sparse_attn import program as attention
from .. import index_project as index_qw
from ..l0_swa.kernels.orchestration.deploy import index_projection, output_bindings
from ..l0_swa.program import (
    _validate_attention_residual,
    build_backbone,
    checked_children,
    compile_children,
    create_binding,
    layer_children,
)
from ..retirement import deployment
from .kernels.orchestration import cache_producers
from .kernels.orchestration import deploy as edge
from .kernels.orchestration.backbone import prepare_front, prepare_tail
from .kernels.orchestration.deploy import MIB
from .kernels.orchestration.publication import resident_outputs

__all__ = ["build", "prepare", "deploy", "resident_outputs"]

_LOG = logging.getLogger(__name__)


def build(
    platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False, k_postprocess="single_pe_sram"
):
    """Build each Core implementation once. The placement-specific root is generated at binding."""
    root = Path(build_dir)
    programs = build_backbone(
        platform,
        build_dir=root,
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        compensated_wo_a=True,
        recipes_bf16=True,
        flash_norm=True,
    )
    options = dict(platform=platform, pto_isa_root=pto_isa_root)
    programs["children"] = checked_children(
        [
            *mla_program.children(build_dir=root / "front", flash_norm=True, **options),
            *compressor.children(build_dir=root / "compressor", flash_norm=True, **options),
            *index_key.children(build_dir=root / "key", k_postprocess=k_postprocess, fused_k=True, **options),
            *qw_children(build_dir=root / "index_project", fused_q=True, **options),
            *retrieval.children(build_dir=root / "scan", pto_isa_root=pto_isa_root),
            *attention.children(build_dir=root / "attention", **options),
            *compile_children(programs["_layer"], include_front=False),
        ]
    )
    return programs


def _compile(binding):
    root = binding.build_dir
    descriptor = binding.built["_layer"]
    header = binding.bindings.generate(root, namespace="l2_bindings")
    front = mla_program.binding_header(binding.stages["front"], header.parent / "front_bindings")
    children = layer_children(descriptor, binding.bindings, header, binding.built["children"])
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(descriptor.platform).compile_orchestration(
        "host_build_graph",
        str(source),
        build_dir=str(header.parent),
        extra_include_dirs=[str(header.parent), str(front.parent)],
    )
    return ChipCallable.build(
        platform=descriptor.platform,
        signature=binding.bindings.signature(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )


def _prepare(binding, inputs, sources, placement):
    batch = binding.batch
    front = prepare_front(binding, dict(inputs, compensated_wq_b=True), scan_plan=placement)

    def cache_frames(binding, inputs, child, core):
        if child == 0:
            window = binding.worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            for name, fields in sources.fields.items():
                if core in fields:
                    address = fields[core]
                    yield name, address.base - window.base, address.nbytes

    _validate_attention_residual(binding, inputs, front.outputs, cache_frames)
    cache = cache_producers.prepare(
        batch,
        inputs,
        device_ids=binding.device_ids,
        front=front,
        projection=index_projection(inputs),
        sources=sources,
        pool_offset=edge.pool_offset(inputs),
        groups=(3, 0),
    )
    index = index_qw.prepare(
        batch,
        inputs,
        front,
        scan_plan=placement,
        device_ids=binding.device_ids,
        q_placement=placement.q_placement,
        fused_q=True,
        group_ids=(3, 4),
    )
    binding.stages.update(
        main_cache=cache.main_cache,
        index_cache=cache.index_cache,
        compressor=cache.compressor,
        key=cache.key,
        index_project=index.projection,
        scan_inputs=index.delivery,
    )
    _, attended = edge.prepare_attention(binding, inputs, cache, index, placement)
    prepare_tail(binding, inputs, front, attended)
    cache.validate()
    index.validate()
    return edge.seal(binding, sources, cache, index, placement, inputs["options"])


def _abort_updates(binding, cache, run, error):
    """Only the native batch can establish whether the Run resources are safe to release."""
    try:
        binding.batch.close()
    except BaseException:
        binding.calls.quarantined = True
        fixed_global_regions.quarantine(binding.worker)
        confirmed = False
    else:
        confirmed = True
    try:
        cache_producers.finish_updates(cache, run, error=error, confirmed=confirmed)
        if confirmed and cache.phase == "aborted":
            cache.sources.release()
    except BaseException:
        binding.calls.quarantined = True
        fixed_global_regions.quarantine(binding.worker)
        _LOG.exception("Could not settle the failed L2 publication")


def _execute(binding, prepared, handle, *, config=None):
    """Submit this layer exactly once, then finish the two writes at its actual fence."""
    worker = binding.worker
    prepared.require_live(worker, handle)
    producer = prepared.producer
    cache = producer.cache
    if prepared.submitted is not None:
        producer.ownership.authorize_replay(prepared.submitted)
    if config is None:
        config = binding.config_for("layer")

    def root(orch, _args, _config):
        orch.submit_next_level_group(handle, prepared.tasks, config, workers=list(range(4)))

    cache_producers.begin_updates(cache)
    run = None
    try:
        run = prepared.batch.launch(root)
        prepared.submitted = run
        cache_producers.submitted(cache, run)
        binding.complete(run, retry_timeout=True)
        if binding.calls.completed[-1] is not run:
            raise ValueError("L2 cache publication requires the actual successful layer wait")
    except BaseException as error:
        _abort_updates(binding, cache, run, error)
        raise
    result = cache_producers.finish_updates(cache, run)
    producer.published(run)
    binding.outputs.update(result)
    binding.outputs["selected_positions"] = prepared.scan.output_addresses["selected_positions"]
    output_bindings(binding)
    return run


@dataclass
class Replay:
    """One registered layer with fixed inputs, valid inside prepare()."""

    binding: object
    prepared: edge.PreparedLayer
    handle: object

    def launch(self, *, config=None):
        return _execute(self.binding, self.prepared, self.handle, config=config)

    def close(self):
        """Retire the registration and retain successful outputs for a successor."""
        if self.prepared.completed:
            return
        if self.prepared.submitted is None:
            self.binding.calls.rollback(self.binding)
            return
        self.binding.calls.retire(self.handle)
        self.prepared.finish(self.binding)


def admit_pool(binding, inputs):
    memories = require_die(binding.worker, binding.device_ids)
    region = edge.pool_region(binding, inputs, memories)
    fixed_global_regions.preflight(binding.worker, (region,), replacing=True)
    return memories


def plan(batch, binding, inputs, placement, memories):
    binding.batch = batch
    sources = edge.reserve_sources(binding, inputs, memories)
    batch.callback(sources.release)
    prepared = _prepare(binding, inputs, sources, placement)
    registration = ExitStack()
    batch.callback(registration.close)
    return prepared, registration


def _register(binding, inputs, placement):
    memories = admit_pool(binding, inputs)
    with SramBinding(binding.worker) as batch:
        prepared, registration = plan(batch, binding, inputs, placement, memories)
    return activate(binding, prepared, registration)


def activate(binding, prepared, registration):
    worker, batch = binding.worker, binding.batch
    binding.layer_program = _compile(binding)
    handle = worker.register(binding.layer_program)
    binding.calls.batch_registration(registration, handle)
    prepared.handle = handle
    binding.bindings.require_live(batch, prepared.tasks)
    cache_producers.publish_static(prepared.producer.cache)
    prepared.producer.published()
    return Replay(binding, prepared, handle)


def plan_layout(inputs, stage_placements=None):
    """Validate the historical index basis and resolve all Core roles before allocation."""
    options = inputs["options"]
    if len(inputs["index"]["history"][-2]):
        indexer_qw.require_index_cache_basis(options.get("index_history_basis"), options)
    if stage_placements is not None and not isinstance(stage_placements, dict):
        raise ValueError("stage_placements must be a dictionary")
    placements = stage_placements or {}
    placement = edge.plan_layout(options, placements)
    stages = {k: v for k, v in placements.items() if k not in ("scan", "q", "attention")}
    return placement, stages, indexer_qw.index_cache_basis(options)


@contextmanager
def prepare(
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
    """Yield a session for repeated launch() calls on the same operands.

    Leaving the context closes the registration. A successful session retains
    its final outputs in session.binding for the next layer.
    """
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    placement, stages, basis = plan_layout(inputs, stage_placements)
    binding = create_binding(
        worker,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
        stage_placements=stages,
    )
    binding.layer_contract = dict(index_cache_basis=basis)
    with deployment(binding):
        replay = _register(binding, inputs, placement)
        yield replay
        replay.close()


def deploy(worker, inputs, **options):
    """Run once and return the resident outputs."""
    with prepare(worker, inputs, **options) as replay:
        replay.launch()
        return replay.binding
