# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile and launch a layer whose attention reuses an accepted selection."""

from pathlib import Path

from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.topology import device_id
from ...operators.mla_prolog import program as mla
from ...operators.sparse_attn import program as attention
from ..l0_swa.kernels.orchestration.deploy import output_bindings
from ..l0_swa.program import build_backbone, compile_children, create_binding, layer_children
from ..l2_c2_full.kernels.orchestration.publication import borrow_selection
from ..retirement import deployment
from .kernels.orchestration import deploy as planner

ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
__all__ = ["build", "deploy"]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, publish_layer_output=False):
    return build_backbone(
        platform,
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
        publish_layer_output=publish_layer_output,
        compensated_wo_a=True,
        flash_norm=True,
        c2_reuse_mla=True,
    )


def compile_layer(binding, source, *, children=None):
    """Emit one sealed window list and the exact child ABI for the selected layer."""
    descriptor, abi = binding.built["_layer"], binding.bindings
    header = abi.generate(binding.build_dir, namespace="paged_bindings")
    front = mla.binding_header(binding.stages["front"], header.parent / "front_bindings")
    if children is None:
        children = compile_children(descriptor, include_front=True)
    children = layer_children(descriptor, abi, header, children)
    binary = KernelCompiler(descriptor.platform).compile_orchestration(
        "host_build_graph",
        str(source),
        build_dir=str(header.parent),
        extra_include_dirs=[str(header.parent), str(front.parent)],
    )
    return abi.build_callable(binary, children, platform=descriptor.platform)


def register_layer(binding, tasks, source, *, children=None):
    binding.layer_program = compile_layer(binding, source, children=children)
    handle = binding.worker.register(binding.layer_program)
    binding.calls.batch_registration(binding.batch, handle)
    binding.bindings.require_live(binding.batch, tasks)
    return handle


def execute_reuse(binding, inputs, sources, *, observe_dispatch=False):
    worker = binding.worker
    with SramBinding(worker) as batch:
        binding.batch = batch
        tasks = planner.prepare(binding, inputs, sources)
        handle = register_layer(binding, tasks, ORCHESTRATION)
    submit_reuse(binding, tasks, handle, observe_dispatch=observe_dispatch)


def submit_reuse(binding, tasks, handle, *, observe_dispatch=False):
    batch = binding.batch
    fa = binding.stages["attention"]
    if "source" in fa:
        attention.publish_pool(fa)
    else:
        fa.validate()
    binding.bindings.require_live(batch, tasks)
    binding.bindings.require_callable(handle)
    config = binding.config_for("layer")

    run = batch.launch(handle, tasks[0], config)
    binding.complete(run, registrations=(handle,), retry_timeout=True)
    output_bindings(binding, observe_dispatch=observe_dispatch)


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=None,
    global_offset=160 * 1024 * 1024,
    config=None,
    stage_placements=None,
    pto_isa_root=None,
):
    values = vars(inputs) if not isinstance(inputs, dict) else inputs
    device_ids = (device_id(worker, device_ids),)
    native = planner.predecessor(worker, values, device_ids)
    binding = create_binding(
        worker,
        built=built,
        stage_placements=stage_placements,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
    )
    with borrow_selection(binding, native) as source, deployment(binding):
        execute_reuse(binding, values, planner.selection(values["incoming"], source))
        binding.predecessor = native if native is not None else tuple(values["incoming"].get("provenance", ()))
        return binding
