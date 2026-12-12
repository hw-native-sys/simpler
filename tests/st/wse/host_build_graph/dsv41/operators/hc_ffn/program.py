# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native HC-FFN compilation and registration interface."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    directory = Path(__file__).parent / "kernels"
    compiler = KernelCompiler(platform)
    includes = compiler.get_orchestration_include_dirs("host_build_graph")
    binary = compiler.compile_incore(
        str(directory / "incore/kernel.cpp"),
        core_type="",
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
        extra_include_dirs=includes,
    )
    child = CoreCallable.build(signature=[D.INOUT] + [D.IN] * 7 + [D.INOUT] * 5 + [D.SCALAR] * 3, binary=binary)
    return ChipCallable.build(
        signature=[D.INOUT] * 21 + [D.SCALAR] * 2,
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration(
            "host_build_graph",
            str(directory / "orchestration/orchestration.cpp"),
            build_dir=build_dir,
        ),
        children=[(0, child)],
    )


def register(worker, platform="wsesim", **kwargs):
    return worker.register(build(platform, **kwargs))
