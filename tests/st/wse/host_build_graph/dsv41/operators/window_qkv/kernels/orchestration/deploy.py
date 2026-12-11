# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

SOURCE_DIR = Path(__file__).resolve().parents[2]

KV_PHASES = ("project_window_kv", "sum_window_kv", "gather_window_kv")


def phases(stage):
    return range(len(KV_PHASES) if stage == "project_window_kv" else 1)


class ExactKernelCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build(build_dir):
    compiler = ExactKernelCompiler("wsesim")
    includes = compiler.get_orchestration_include_dirs("host_build_graph") + [str(SOURCE_DIR / "kernels" / "incore")]
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/orchestration.cpp"),
        build_dir=str(build_dir),
    )
    callables = {}
    for stage, index, count in [("project_window_q", 17, 16), ("project_window_kv", 18, 10)]:
        children = []
        for phase, source in enumerate(KV_PHASES if index == 18 else (stage,)):
            binary = compiler.compile_incore(
                str(SOURCE_DIR / "kernels" / "incore" / f"{source}.cpp"),
                core_type="",
                extra_include_dirs=includes,
                build_dir=str(build_dir),
            )
            (build_dir / f"{source}.so").write_bytes(binary)
            child = CoreCallable.build(
                signature=[D.INOUT, D.SCALAR] if index == 17 else [D.INOUT, D.INOUT, D.SCALAR], binary=binary
            )
            children.append((index + phase, child))
        signature = [D.INOUT] * (count + (index == 18)) + ([D.SCALAR] if index == 18 else [])
        callables[stage] = ChipCallable.build(
            signature=signature, func_name=stage, config_name=stage + "_config", binary=orch, children=children
        )
    return callables
