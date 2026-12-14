# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native index Q/W entry registration and reusable resident interface."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from .kernels.orchestration.cache_writeback import run_cache_writeback
from .kernels.orchestration.deploy import deploy, launch, prepare_resident

__all__ = ["build", "register", "deploy", "launch", "prepare_resident", "run_cache_writeback"]


class _IndexCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = _IndexCompiler(platform)
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    directory = Path(__file__).parent / "kernels"
    core = CoreCallable.build(
        signature=[D.INOUT, D.INOUT] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(directory / "incore/kernel.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )
    prepare_core = CoreCallable.build(
        signature=[D.INOUT, D.INOUT] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(directory / "incore/prepare.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 31 + [D.SCALAR] * 3,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(directory / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        children=[(65, core), (68, core), (168, prepare_core)],
    )


def register(worker, platform="wsesim", *, build_dir=None, pto_isa_root=None):
    return worker.register(build(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))
