# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable
from simpler.wse import SramBinding

from ...common import indexer_exchange, indexer_runtime
from ...common.compiler import compiler_with_flags
from ...common.topology import CORES, device_id, physical_core_id, placement_override
from ..qa_norm import program as qa_norm
from .kernels.orchestration import deploy
from .kernels.orchestration.qa_norm_input import pending_source, wait_for_source

__all__ = ["prepare", "build"]


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None, fused_q=False):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = compiler_with_flags(platform, "-ffp-contract=off", *(["-DDSV41_C2_FUSED_Q"] if fused_q else []))
    return CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.SCALAR],
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir, pto_isa_root=None, with_qa=False):
    root = Path(build_dir)
    options = dict(platform=platform, pto_isa_root=pto_isa_root)
    exchange = indexer_exchange.build_core(build_dir=root / "exchange", **options)
    cores = dict(q=build_core(build_dir=root / "q", **options), exchange=exchange, producer=exchange)
    if with_qa:
        cores["qa"] = qa_norm.build_core(build_dir=root / "qa", **options)
    folder = Path(__file__).parent / "kernels/orchestration"
    return indexer_runtime.Program(platform, root, folder / "orchestration.cpp", cores)


def prepare(
    worker,
    inputs,
    *,
    device_ids=None,
    arena_offset=0x10000,
    placement=None,
    producer=(),
    qa_inputs=None,
    token_count=8,
):
    source = inputs.get("qr_source")
    if source is not None:
        wait_for_source(source)
    devices = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    physical = tuple(physical_core_id(owner, placement) for owner in range(CORES))
    with SramBinding(worker) as batch:
        qa = None
        if qa_inputs is not None:
            if source is not None or producer:
                raise ValueError("Indexer Q requires exactly one QR producer")
            qa = qa_norm.prepare(
                worker,
                qa_inputs,
                batch=batch,
                device_ids=devices,
                cores=(placement),
                token_count=token_count,
            )
            inputs = dict(inputs, qr_source=pending_source(qa))
        if producer:

            def key(e):
                return e.address.identity, e.address.base, e.nbytes, e.child, e.core

            if source is None or {key(e.target) for e in producer} != {
                key(r[name]) for r in source["shards"] for name in ("payload", "scale")
            }:
                raise ValueError("Q fixture must produce exactly the declared QR shards")
        fixture = indexer_exchange.prepare(
            batch, ((e.source, e.target) for e in producer), device_ids=devices, kernel=120, group=1
        )
        binding = deploy.prepare(
            batch,
            inputs,
            device_ids=devices,
            placement=placement,
            arena_offset=arena_offset,
            qa=qa,
            producer=fixture,
        )
        binding.qa = qa
        binding.fixture = fixture
        kernels = dict(exchange=inputs.get("gather_kernel_id", 1))
        if inputs["mode"]:
            kernels["q"] = inputs.get("kernel_id", 0)
        if qa is not None:
            kernels["qa"] = qa_norm.KERNEL_ID
        if fixture is not None:
            kernels["producer"] = fixture.kernel
        stages = binding.stages()
        stages["producer"] = indexer_runtime.arguments(fixture, 1)
        stages["qa"] = (qa_norm.arguments(qa, 0),) if qa is not None else indexer_runtime.empty(1)
        binding.root = indexer_runtime.Root(
            batch,
            devices,
            stages,
            kernels,
            children=(0,),
            core_ids=physical,
            exchanges=(fixture, *binding.transfers),
            images=(binding.image,),
            operands=(indexer_exchange.operand(batch, e) for e in binding.arenas),
            dependencies=binding.input_dependencies,
        )
    return binding
