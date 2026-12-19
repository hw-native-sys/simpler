# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build WO Input with tagged DMA collectives."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.collective_build import compile_core, orchestration
from ...common.deployment import CORE_LIST_WORDS
from .kernels.orchestration.deploy import prepare

__all__ = ["build", "prepare"]

HERE = Path(__file__).parent


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * 16 + [D.SCALAR] * (2 + CORE_LIST_WORDS),
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=[(i, self.core) for i in [27, 28]],
            )
        )


def build(platform="wsesim", *, build_dir, plan=0, pto_isa_root=None):
    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), f"-DWoPlan={plan}"]

    compiler = Compiler(platform)
    core = compile_core(
        compiler, HERE / "kernels/incore/kernel.cpp", [D.INOUT, D.SCALAR, D.SCALAR], build_dir, pto_isa_root
    )
    return Program(core, orchestration(compiler, "wo_input_collective", build_dir))
