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

from ...common.deployment import CORE_LIST_WORDS
from .kernels.orchestration.deploy import deploy, launch, prepare_resident
from .kernels.orchestration.layout import OWNERS

__all__ = ["build", "build_core", "register", "deploy", "launch", "prepare_resident"]
KERNEL_ID = 14
CORES_PER_DEVICE = OWNERS // 4
TENSOR_SIGNATURE = (D.IN, D.INOUT)


def build_core(platform="wsesim", *, flash_norm=False, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)

    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), "-DDSV41_LAYER_RMS_NORM_EPS=1e-20f"]

    compiler = (Compiler if flash_norm else KernelCompiler)(platform)
    return CoreCallable.build(
        signature=[*TENSOR_SIGNATURE, D.SCALAR, D.SCALAR],
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/kernel.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )


def build(platform="wsesim", *, counts=(CORES_PER_DEVICE,), build_dir=None, pto_isa_root=None):
    """Share one compiled producer across the requested per-Device Core counts."""
    counts = tuple(counts)
    if not counts or any(type(count) is not int or not 1 <= count <= CORES_PER_DEVICE for count in counts):
        raise ValueError("QA normalization requires 1 to 20 owners per participating Device")
    child = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    orchestration = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return {
        count: ChipCallable.build(
            signature=list(TENSOR_SIGNATURE * count) + [D.SCALAR] * (3 + CORE_LIST_WORDS),
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=orchestration,
            children=[(KERNEL_ID, child)],
        )
        for count in sorted(set(counts))
    }


def register(worker, platform="wsesim", *, counts=(CORES_PER_DEVICE,), build_dir=None, pto_isa_root=None):
    programs = build(platform, counts=counts, build_dir=build_dir, pto_isa_root=pto_isa_root)
    return {count: worker.register(callable) for count, callable in programs.items()}
