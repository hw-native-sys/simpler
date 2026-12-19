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
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.deploy import index_key_arguments, prepare


class Compiler(KernelCompiler):
    def __init__(self, platform, *, k_postprocess="single_pe_sram", fused_k=False):
        super().__init__(platform)
        if k_postprocess not in ("single_pe_sram", "four_pe"):
            raise ValueError("K postprocess must be single_pe_sram or four_pe")
        self.k_postprocess = k_postprocess
        self.fused_k = fused_k

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
            *(["-DDSV41_K_SINGLE_PE_SRAM"] if self.k_postprocess == "single_pe_sram" else []),
            *(["-DDSV41_C2_FUSED_K"] if self.fused_k else []),
        ]


@dataclass
class Program:
    cores: tuple
    orchestration: bytes

    def register(self, worker, counts, *, kernel_id=4):
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=SIGNATURE(count),
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=[(0, self.cores[0])] if count == 1 else [(kernel_id, self.cores[1])],
                )
            )
            for count in sorted(set(counts))
        }


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram", fused_k=False):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform, k_postprocess=k_postprocess, fused_k=fused_k)
    binaries = []
    binaries.append(
        CoreCallable.build(
            signature=[D.IN] * 5 + [D.INOUT] * 5 + [D.SCALAR],
            binary=compiler.compile_incore(
                str(root / "incore/kernel.cpp"),
                core_type="",
                build_dir=str(build_dir),
                pto_isa_root=pto_isa_root,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )
    )
    binaries.append(
        CoreCallable.build(
            signature=[D.IN if i in (0, 1, 3, 4, 5, 6, 10) else D.INOUT for i in range(11)] + [D.SCALAR] * 6,
            binary=compiler.compile_incore(
                str(root / "incore/pipeline.cpp"),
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
    return [
        D.IN if i in ((0, 1, 2, 3, 4, 10) if count == 1 else (0, 1, 3, 4, 5, 6, 10)) else D.INOUT
        for _ in range(count)
        for i in range(11)
    ] + [D.SCALAR] * (7 + CORE_LIST_WORDS)


__all__ = ["prepare", "build", "index_key_arguments"]
