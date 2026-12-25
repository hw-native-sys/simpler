# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the same rank-ordered weight projection for a root or a caller."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import host_binding, indexer_exchange, indexer_runtime
from ...common.topology import CORES, device_id, physical_core_id, placement_override
from .kernels.orchestration import deploy
from .kernels.orchestration.upstream_input import validate_source

__all__ = ["build", "prepare"]


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels/incore/kernel.cpp"
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.INOUT, D.IN, D.SCALAR, D.SCALAR],
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    root = Path(build_dir)
    options = dict(platform=platform, pto_isa_root=pto_isa_root)
    return indexer_runtime.Program(
        platform,
        root,
        Path(__file__).parent / "kernels/orchestration/orchestration.cpp",
        dict(
            weights=build_core(build_dir=root / "weights", **options),
            exchange=indexer_exchange.build_core(build_dir=root / "exchange", **options),
        ),
    )


class Deployment(deploy.Prepared):
    def launch(self, entry, *, config=None):
        return entry.launch(self, config)


def prepare(worker, inputs, *, device_ids=None, placement=None, arena_offset=16 * 1024 * 1024, upstream=None):
    device_ids = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    physical = tuple(physical_core_id(owner, placement) for owner in range(CORES))
    source = validate_source(worker, inputs["input_source"]) if "input_source" in inputs else None
    if source is not None and "producer_stage" in source:
        raise ValueError("a pending norm requires the producing graph and its real dependency")
    publication = source["publication"] if source is not None else None
    if publication is not None:
        if upstream is not None and upstream is not publication.producer:
            raise ValueError("weights requires the actual HC norm producer")
        upstream = publication.producer
    elif upstream is not None and "norm_publication" in upstream:
        raise ValueError("resident HC norm requires its published generation")
    with host_binding.preparation(worker, None, upstream) as batch:
        binding = deploy.prepare(
            worker,
            inputs,
            device_ids=device_ids,
            placement=placement,
            arena_offset=arena_offset,
            batch=batch,
            source=source,
            binding_type=Deployment,
        )
        stages = dict(weights=binding.arguments, norm=indexer_runtime.arguments(binding.transfers, len(device_ids)))
        kernels = dict(weights=inputs.get("kernel_id", 0))
        if binding.transfers is not None:
            kernels["exchange"] = binding.transfers.kernel
        binding.root = indexer_runtime.Root(
            batch,
            binding.device_ids,
            stages,
            kernels,
            children=tuple(range(len(device_ids))),
            core_ids=physical,
            exchanges=(binding.transfers,),
            images=(binding.image,),
            dependencies=binding.input_dependencies,
            operands=(indexer_exchange.operand(batch, e) for e in (*binding.allocations, *binding.inputs)),
        )
    return binding
