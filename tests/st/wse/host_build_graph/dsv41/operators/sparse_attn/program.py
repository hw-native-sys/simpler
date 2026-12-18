# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile and register the native source sparse-attention entries."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS

HERE = Path(__file__).parent


def build_program(work_dir, *, pto_isa_root=None, chained=True, c2_reuse_mla=False):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), "-DDSV41_C2_REUSE_MLA"]

    compiler = (Compiler if c2_reuse_mla else KernelCompiler)("wsesim")
    incore = compiler.compile_incore(
        str(HERE / "kernels/incore/kernel.cpp"),
        core_type="",
        pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        build_dir=str(work_dir),
    )
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(HERE / "kernels/orchestration/orchestration.cpp"),
        build_dir=str(work_dir),
    )
    return ChipCallable.build(
        signature=([D.INOUT] + [D.IN] * 10) * 20 + [D.SCALAR] * CORE_LIST_WORDS,
        func_name="aicpu_orchestration_entry" if chained else "standalone_attention",
        config_name="aicpu_orchestration_config",
        binary=orch,
        children=[
            (
                134 if chained else 1,
                CoreCallable.build(signature=[D.INOUT] + [D.IN] * 10 + [D.SCALAR] * 7, binary=incore),
            )
        ],
    )
