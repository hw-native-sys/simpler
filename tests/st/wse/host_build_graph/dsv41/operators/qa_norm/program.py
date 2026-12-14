# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native build, registration and launch interface for qa_norm."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from .kernels.orchestration.deploy import deploy, launch, prepare_resident

__all__ = ["build", "register", "deploy", "launch", "prepare_resident"]


def build(platform="wsesim", *, build_dir=None):
    compiler = KernelCompiler(platform)
    directory = Path(__file__).parent / "kernels"
    includes = compiler.get_orchestration_include_dirs("host_build_graph")
    child = CoreCallable.build(
        signature=[D.INOUT, D.SCALAR],
        binary=compiler.compile_incore(
            str(directory / "incore/kernel.cpp"), core_type="", extra_include_dirs=includes, build_dir=build_dir
        ),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 20 + [D.SCALAR],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(directory / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        children=[(14, child)],
    )


def register(worker, platform="wsesim", *, build_dir=None):
    return worker.register(build(platform, build_dir=build_dir))
