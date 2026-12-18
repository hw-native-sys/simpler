# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native compiler and public registration for the original operator."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS
from .kernels.orchestration.deploy import prepare

__all__ = ["Program", "build", "prepare"]


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * 20 + [D.IN, D.INOUT, D.INOUT] + [D.SCALAR] * (9 + CORE_LIST_WORDS),
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=[(0, self.core)],
            )
        )


def build(platform="wsesim", *, flash_norm=False, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent

    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), "-DDSV41_LAYER_RMS_NORM_EPS=1e-20f"]

    compiler = (Compiler if flash_norm else KernelCompiler)(platform)
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.INOUT, D.INOUT] + [D.SCALAR] * 7,
        binary=compiler.compile_incore(
            str(here / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    orch = compiler.compile_orchestration(
        "host_build_graph", str(here / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
    )
    return Program(core, orch)
