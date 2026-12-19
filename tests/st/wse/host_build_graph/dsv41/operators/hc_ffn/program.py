# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation, registration and resident deployment interface."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from .kernels.orchestration.deploy import prepare

__all__ = ["Program", "build", "prepare"]


@dataclass
class Program:
    core: object
    platform: str
    pto_isa_root: object


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.INOUT, D.IN] + [D.IN, D.IN] + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(root / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return Program(core, platform, pto_isa_root)
