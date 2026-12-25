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
from simpler.worker import RunHandle
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common import indexer_exchange, indexer_runtime
from ...common.host_binding import resident_dependencies
from ...common.topology import CORES, device_id, physical_core_id, placement_override
from .kernels.orchestration import deploy
from .kernels.orchestration.deploy import index_key_arguments
from .kernels.orchestration.latent_binding import validate_latent_k64, validate_latent_source

__all__ = ["prepare", "build", "children", "index_key_arguments"]


class Binding(deploy.Binding):
    """Hold a pending cache update through the matching successful fence."""

    _run = None
    _revision = None

    def launch(self, entry, config=None):
        self.validate()
        if self._run is not None:
            raise RuntimeError("K requires its last confirmed fence before replay")

        def begin():
            if self.generation is not None:
                revision = self.revision
                storage.begin_writes(self.worker, self.writeback.targets, update=(self.generation, revision))
                self._revision = revision

        try:
            self._run = entry.launch(self, config, before_submit=begin)
            self._entry = entry
        except BaseException:
            if self._revision is not None:
                storage.quarantine(self.worker)
            raise
        return self._run

    def finish(self, run, timeout=None):
        if run is None or run is not self._run:
            raise ValueError("K requires the original issued RunHandle")
        try:
            self._entry.wait(run, timeout=timeout)
        except BaseException as error:
            if run.finalized and self._revision is not None:
                self.generation.complete(self.worker, revision=self._revision, error=error)
                self._revision = None
            raise
        if self._revision is not None:
            self.generation.complete(self.worker, revision=self._revision)
            self.revision = self.generation.revision
            self._revision = None
        self._run = None


def prepare(
    worker,
    inputs,
    *,
    memories=None,
    device_ids=None,
    workspace_offset=0x10000,
    live_endpoints=(),
    placement=None,
    producer=(),
):
    """Prepare a standalone program. External completions precede the exclusive SRAM batch."""
    devices = (device_id(worker, device_ids),)
    placement = placement_override(placement)
    physical = tuple(physical_core_id(owner, placement) for owner in range(CORES))
    if "prefix_rows" in inputs:
        raise ValueError("pending K prefixes require a producer in the same native graph")
    if inputs.get("latent_k64") is not None:
        validate_latent_k64(worker, inputs["latent_k64"], inputs.get("resident_cores", 120), devices)
    dependencies = resident_dependencies({"latent_k64": inputs.get("latent_k64")})
    if inputs.get("latent_source") is not None:
        records = validate_latent_source(inputs["latent_source"], len(inputs["x"]))
        for handle in dict.fromkeys(
            r["ready_after_task"] for r in records if isinstance(r["ready_after_task"], RunHandle)
        ):
            handle.wait()
        if producer:
            if len(producer) != 1 or any(
                record["endpoint"] != producer[0].target.slice(i * 1024, 1024) for i, record in enumerate(records)
            ):
                raise ValueError("K producer does not write the requested latent rows")
    elif producer:
        raise ValueError("K producer requires a matching latent source")
    with SramBinding(worker) as batch:
        fixture = indexer_exchange.prepare(
            batch, ((e.source, e.target) for e in producer), device_ids=devices, kernel=120, group=1
        )
        binding = deploy.prepare(
            batch,
            inputs,
            memories=memories,
            device_ids=devices,
            workspace_offset=workspace_offset,
            live_endpoints=live_endpoints,
            placement=placement,
            producer=fixture,
            dependencies=dependencies,
            binding_type=Binding,
        )
        kernels = dict(pipeline=inputs.get("kernel_id", 4)) if binding.pipeline else dict(post=0)
        workers = {0}
        for role, step in (("producer", fixture), ("exchange", binding.delivery), ("exchange", binding.writeback)):
            if step is not None:
                kernels[role] = step.kernel
                workers.update(c for c, row in enumerate(step.rows) if row)
        stages = dict(
            producer=indexer_runtime.arguments(fixture, len(devices)),
            deliver=indexer_runtime.arguments(binding.delivery, len(devices)),
            key=indexer_runtime.local(binding.arguments, len(devices)),
            publish=indexer_runtime.arguments(binding.writeback, len(devices)),
        )
        binding.root = indexer_runtime.Root(
            batch,
            devices,
            stages,
            kernels,
            images=(binding.image,),
            operands=(indexer_exchange.operand(batch, e) for e in (*binding.frames, *binding.fields.values())),
            dependencies=binding.input_dependencies,
            children=tuple(sorted(workers)),
            core_ids=(*physical, *binding.cores),
            exchanges=(fixture, binding.delivery, binding.writeback),
        )
    return binding


class Compiler(KernelCompiler):
    def __init__(self, platform, *, k_postprocess="single_pe_sram", fused_k=False):
        super().__init__(platform)
        if k_postprocess not in ("single_pe_sram", "four_pe"):
            raise ValueError("K postprocess must be single_pe_sram or four_pe")
        self.k_postprocess = k_postprocess
        self.fused_k = fused_k

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
            *(["-DDSV41_C2_FUSED_K"] if self.fused_k else []),
            *(["-DDSV41_K_SINGLE_PE_SRAM"] if self.k_postprocess == "single_pe_sram" else []),
        ]


def _kernel(compiler, name, signature, build_dir, pto_isa_root):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels" / "incore" / name
    return CoreCallable.build(
        signature=signature,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def children(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram", fused_k=False):
    compiler = Compiler(platform, k_postprocess=k_postprocess, fused_k=fused_k)
    pipeline = _kernel(compiler, "pipeline.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 11, build_dir, pto_isa_root)
    return [(132, pipeline)]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    root = Path(build_dir)
    compiler = Compiler(platform, k_postprocess=k_postprocess)
    post = _kernel(compiler, "kernel.cpp", [D.IN] * 5 + [D.INOUT] * 5 + [D.SCALAR], root / "post", pto_isa_root)
    pipeline = children(platform, build_dir=root / "pipeline", pto_isa_root=pto_isa_root, k_postprocess=k_postprocess)[
        0
    ][1]
    exchange = indexer_exchange.build_core(platform, build_dir=root / "exchange", pto_isa_root=pto_isa_root)
    return indexer_runtime.Program(
        platform,
        root,
        Path(__file__).parent / "kernels/orchestration/orchestration.cpp",
        dict(post=post, pipeline=pipeline, exchange=exchange, producer=exchange),
    )
