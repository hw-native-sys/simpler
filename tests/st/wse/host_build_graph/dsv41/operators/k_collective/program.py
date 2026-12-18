# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build Indexer K with tagged DMA collectives."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable

from ...common.collective_build import compile_core, orchestration
from ...common.deployment import CORE_LIST_WORDS
from ..k import program as k
from .kernels.orchestration.deploy import prepare

HERE = Path(__file__).parent


__all__ = ["prepare", "build"]


def signature(count):
    inputs = (0, 1, 2, 3, 4) if count == 1 else (0, 1, 3, 4, 5, 6)
    return [D.IN if i in inputs else D.INOUT for _ in range(count) for i in range(10)] + [D.SCALAR] * (
        7 + CORE_LIST_WORDS
    )


@dataclass
class Program:
    cores: tuple
    orchestration: bytes

    def register(self, worker, counts, *, kernel_id=4):
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=signature(count),
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=[(0, self.cores[0])] if count == 1 else [(kernel_id, self.cores[1])],
                )
            )
            for count in sorted(set(counts))
        }


def build(platform="wsesim", *, build_dir, split=False, pto_isa_root=None, k_postprocess="single_pe_sram"):
    class Compiler(k.Compiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), f"-DSplitRows={int(split)}"]

    compiler = Compiler(platform, k_postprocess=k_postprocess)
    post = compile_core(
        compiler,
        HERE.parent / "k/kernels/incore/kernel.cpp",
        [D.IN] * 5 + [D.INOUT] * 5 + [D.SCALAR],
        build_dir,
        pto_isa_root,
    )
    pipeline = compile_core(
        compiler,
        HERE / "kernels/incore/pipeline.cpp",
        [D.IN if i in (0, 1, 3, 4, 5, 6) else D.INOUT for i in range(10)] + [D.SCALAR] * 5,
        build_dir,
        pto_isa_root,
    )
    return Program((post, pipeline), orchestration(compiler, "k_collective", build_dir))
