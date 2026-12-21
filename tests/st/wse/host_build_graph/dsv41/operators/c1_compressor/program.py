# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone C1 preparation and launch with the shared native compression kernel."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable
from simpler.worker import RunHandle

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import compressor_binding, host_binding
from ...common import fixed_global_regions as storage
from .kernels.orchestration import deploy, layout

__all__ = ["Program", "build", "children", "prepare"]


@dataclass
class Program:
    core: object
    orchestration: bytes

    def chip(self, batches):
        if batches not in (1, 2):
            raise ValueError("expected one or two C1 batches")
        return ChipCallable.build(
            signature=[D.INOUT, D.IN] * deploy.BLOCKS
            + [D.IN] * (deploy.BLOCKS * (batches - 1))
            + [D.SCALAR] * deploy.SCALARS,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=self.orchestration,
            children=[(60, self.core)],
        )

    def register(self, worker, *, batches=1):
        return worker.register(self.chip(batches))


def children(platform="wsesim", *, build_dir, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    source = Path(__file__).parent / "kernels/incore/kernel.cpp"
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN] + [D.SCALAR] * 8,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(60, core)]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    core = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)[0][1]
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return Program(
        core, KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    )


class Deployment(deploy.Binding):
    _output_run: RunHandle | None = None
    _confirmed: RunHandle | None = None

    def launch(self, entry, *, config=None):
        self.validate()
        config = config or CallConfig()

        def root(orch, _args, _config):
            storage.begin_writes(self.worker, self.writes)
            orch.submit_next_level_group(entry, list(self.arguments), config, workers=list(range(4)))

        completion = self.batch.launch(root)
        self._output_run = self.metadata["completion"] = completion
        self._confirmed = None
        return completion

    def wait(self, completion, *, timeout=None):
        """Confirm one invocation before making any of its batches available."""
        if (
            not isinstance(completion, RunHandle)
            or completion is not self._output_run
            or completion is not self.metadata.get("completion")
        ):
            raise ValueError("expected the actual C1 producing Run")
        if completion is not self._confirmed:
            completion.wait(timeout=timeout)
            self._confirmed = completion

    def output_bindings(self, batch):
        run = self.metadata.get("completion")
        if not isinstance(run, RunHandle) or not run.finalized or not 0 <= batch < self.batches:
            raise ValueError("expected a completed C1 batch")
        self.wait(run)
        self.validate()
        rows = [self.fields[r, f"partial{batch}"].slice(2048 * t, 2048) for t, r in enumerate(self.roots)]
        result = {"latent": rows}
        if self.mode == layout.COLLECT:
            result["latent_out"] = [self.fields[r, f"latent{batch}"] for r in range(80)]
            result["q_gather"] = [self.fields[r, f"query{batch}"] for r in range(80)]
        return result


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), placement=None, arena_offset=16 * 1024**2):
    """Adopt completed standalone HC outputs before the next binding retires their producer."""
    _, sources, _ = deploy.inputs_for_batches(inputs)
    upstream = []
    for source in sources:
        if isinstance(source, dict):
            compressor_binding.activation(source, worker, None)
            publication = source["publication"]
            publication.completion.wait()
            if all(producer is not publication.producer for producer in upstream):
                upstream.append(publication.producer)
    with host_binding.preparation(worker, None, *upstream) as batch:
        return deploy.prepare(
            batch,
            inputs,
            device_ids=device_ids,
            placement=placement,
            arena_offset=arena_offset,
            binding_type=Deployment,
        )
