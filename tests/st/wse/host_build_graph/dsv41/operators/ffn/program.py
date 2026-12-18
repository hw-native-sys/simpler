# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native reusable compilation/registration interface; Worker ownership stays with the caller."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.exchange import native
from .kernels.orchestration.combine import prepare as prepare_combine
from .kernels.orchestration.deploy import ROUTED_DOWN_OWNERS, prepare

__all__ = ["Program", "build", "build_combine", "prepare", "prepare_combine"]


class Compiler(KernelCompiler):
    def __init__(self, platform, *, recipes_bf16):
        super().__init__(platform)
        self.recipes_bf16 = recipes_bf16

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            *(["-DDSV41_FFN_RECIPES_BF16"] if self.recipes_bf16 else []),
        ]


@dataclass
class Program:
    core: object
    orchestration: bytes
    exchange: object
    entries: tuple

    def register(self, worker, counts):
        return {
            count: worker.register(
                ChipCallable.build(
                    signature=[direction for _ in range(count) for direction in (D.INOUT, D.IN, D.IN)]
                    + [D.IN]
                    + [D.SCALAR] * 8,
                    func_name="aicpu_orchestration_entry",
                    config_name="aicpu_orchestration_config",
                    binary=self.orchestration,
                    children=[(entry, self.core) for entry in self.entries],
                )
            )
            for count in sorted(set(counts))
        }


def build(platform="wsesim", *, build_dir, pto_isa_root=None, recipes_bf16=True, compensated_projection=False):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = Compiler(platform, recipes_bf16=recipes_bf16)
    root = Path(__file__).parent / "kernels"
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.IN] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(root / "incore" / ("compensated.cpp" if compensated_projection else "standard.cpp")),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return Program(
        core,
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        native.build(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
        (44, 46, 47, 48, 144),
    )


def build_combine(platform="wsesim", *, build_dir, pto_isa_root=None):
    """Build separate GM publication and Combine callables."""
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    orchestration = compiler.compile_orchestration(
        "host_build_graph", str(root / "orchestration/combine.cpp"), build_dir=build_dir
    )

    def build_core(source, signature):
        return CoreCallable.build(
            signature=signature,
            binary=compiler.compile_incore(
                str(root / "incore" / source),
                core_type="",
                build_dir=build_dir,
                pto_isa_root=pto_isa_root,
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            ),
        )

    publish_args = [D.IN, D.INOUT]
    combine_block = [D.INOUT, D.IN, D.IN]
    combine_shared = [D.IN, D.IN]
    return dict(
        publish=ChipCallable.build(
            signature=[*publish_args, D.SCALAR],
            func_name="publish_inputs",
            config_name="publish_config",
            binary=orchestration,
            children=[(120, build_core("publish.cpp", [*publish_args, D.SCALAR, D.SCALAR]))],
        ),
        combine=ChipCallable.build(
            signature=combine_block * (ROUTED_DOWN_OWNERS // 4) + combine_shared,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=orchestration,
            children=[(136, build_core("combine.cpp", [*combine_block, *combine_shared, D.SCALAR]))],
        ),
    )
