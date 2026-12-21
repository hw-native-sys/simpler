# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common.deployment import CORE_LIST_WORDS
from ...common.host_binding import encode_bf16, preparation
from .kernels.orchestration import deploy


class Compiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
        ]


@dataclass
class Program:
    cores: tuple
    orchestration: bytes

    def register(self, worker, counts):
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=SIGNATURE(count),
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=CHILDREN(self.cores),
                )
            )
            for count in sorted(set(counts))
        }


@dataclass(frozen=True)
class Binding:
    batch: object
    arguments: tuple
    fields: dict
    placement: tuple
    images: tuple
    original: tuple
    widths = deploy.WIDTHS

    def launch(self, handles, config):
        worker = self.batch.worker
        for image in self.images:
            image.require(worker, 0)
        if tuple(storage.arguments(args) for args in self.arguments) != self.original:
            raise ValueError("LM operands changed after preparation")

        def root(orch, _args, _config):
            orch.submit_next_level_group(handles[30], list(self.arguments), config, workers=list(range(4)))

        return self.batch.launch(root)


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), placement=None):
    memories, sites = deploy.positions(worker, device_ids, placement)
    source = deploy.weight_source(worker, inputs, sites)
    if np.asarray(inputs["x"]).shape != (8, deploy.HIDDEN):
        raise ValueError("expected X[8,5120]")
    x = encode_bf16(inputs["x"])
    payloads = ()
    if source is None:
        weight = np.asarray(inputs["w"])
        if weight.shape != (deploy.VOCAB, deploy.HIDDEN):
            raise ValueError("expected BF16 [vocab,hidden] weight")
        boundaries = deploy.BOUNDARIES
        payloads = (encode_bf16(weight[a:b]) for a, b in zip(boundaries[:-1], boundaries[1:], strict=True))
    with ExitStack() as pending:
        if source is not None:
            # An initialized but unlaunched batch cannot be replaced implicitly.
            # Retire its temporary frame while transferring just the W allocation.
            weights = source["cleanup"].pop_all()
            try:
                source["batch"].close()
            except BaseException:
                source["cleanup"].callback(weights.close)
                raise
            source["cleanup"] = weights
            pending.callback(weights.close)
        with preparation(worker, None, source) as batch:
            pending.pop_all()
            fields, arguments, images = deploy.prepare(batch, memories, sites, x, payloads, source)
            original = tuple(storage.arguments(args) for args in arguments)
    return Binding(batch, arguments, fields, sites, images, original)


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform)
    binaries = []
    binaries.append(
        CoreCallable.build(
            signature=[D.IN, D.INOUT, D.IN, D.IN] + [D.SCALAR] * 2,
            binary=compiler.compile_incore(
                str(root / "incore/kernel.cpp"),
                core_type="",
                build_dir=str(build_dir),
                pto_isa_root=pto_isa_root,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )
    )
    return Program(
        tuple(binaries),
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=str(build_dir)
        ),
    )


def SIGNATURE(count):
    return [d for _ in range(count) for d in (D.IN, D.INOUT, D.IN, D.IN)] + [D.SCALAR] * (2 + CORE_LIST_WORDS)


def CHILDREN(cores):
    return [(2, cores[0])]


__all__ = ["prepare", "build"]
