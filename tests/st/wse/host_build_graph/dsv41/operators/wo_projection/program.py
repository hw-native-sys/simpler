# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile and register the native WO entries; deployment lives in orchestration."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

HERE = Path(__file__).parent


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    includes = compiler.get_orchestration_include_dirs("host_build_graph")
    source = HERE / "kernels/incore/kernel.cpp"
    binary = compiler.compile_incore(
        str(source), core_type="", pto_isa_root=pto_isa_root, extra_include_dirs=includes, build_dir=build_dir
    )
    producer = CoreCallable.build(signature=[D.INOUT, D.OUT, D.SCALAR, D.SCALAR], binary=binary)
    consumer = CoreCallable.build(signature=[D.INOUT, D.IN, D.SCALAR, D.SCALAR], binary=binary)
    host = compiler.compile_orchestration(
        "host_build_graph", str(HERE / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
    )
    return tuple(
        ChipCallable.build(
            signature=[D.INOUT] * 20 + [direction, D.SCALAR, D.SCALAR],
            binary=host,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            children=[(101, producer), (201, consumer)],
        )
        for direction in (D.OUT, D.IN)
    )


def register(worker, programs):
    return tuple(worker.register(program) for program in programs)
