# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.deployment import CORE_LIST_WORDS
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import prepare  # noqa: E402


class Compiler(KernelCompiler):
    def __init__(self, platform, *, fused_q=False):
        super().__init__(platform)
        self.fused_q = fused_q

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
            *(["-DDSV41_C2_FUSED_Q"] if self.fused_q else []),
        ]


@dataclass
class Program:
    cores: tuple
    orchestration: bytes

    def register(self, worker, counts, *, kernel_id=0):
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=SIGNATURE(count),
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=CHILDREN(self.cores, kernel_id),
                )
            )
            for count in sorted(set(counts))
        }


def build(platform="wsesim", *, build_dir, pto_isa_root=None, fused_q=False):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform, fused_q=fused_q)
    binaries = []
    binaries.append(
        CoreCallable.build(
            signature=[D.INOUT, D.IN, D.SCALAR],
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
    return [d for _ in range(count) for d in (D.INOUT, D.IN)] + [D.SCALAR] * (3 + CORE_LIST_WORDS)


def CHILDREN(cores, kernel_id=0):
    return [(kernel_id, cores[0])]


__all__ = ["prepare", "build"]
