# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native build, registration and resident deployment interface."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS
from .kernels.orchestration.deploy import capture_projection_inputs, deploy, launch, prepare_resident

__all__ = ["build", "register", "deploy", "launch", "prepare_resident", "capture_projection_inputs"]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"

    def build_core(directory, source, signature):
        return CoreCallable.build(
            signature=signature,
            binary=compiler.compile_incore(
                str(directory / "incore" / source),
                core_type="",
                extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
                build_dir=build_dir,
                pto_isa_root=pto_isa_root,
            ),
        )

    compensated_core = build_core(root, "compensated.cpp", [D.INOUT])
    query_core = build_core(root, "standard.cpp", [D.INOUT])
    kv_core = build_core(root, "kernel.cpp", [D.INOUT] * 2 + [D.SCALAR])
    orchestration = compiler.compile_orchestration(
        "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
    )
    modes = (
        (17, query_core, [D.INOUT] * 16),
        (18, kv_core, [D.INOUT] * 20),
        (137, compensated_core, [D.INOUT] * 16),
    )
    return {
        mode: ChipCallable.build(
            signature=signature + [D.SCALAR] * (3 + CORE_LIST_WORDS + (8 if mode == 18 else 0)),
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=orchestration,
            children=[(mode, core)],
        )
        for mode, core, signature in modes
    }


def register(worker, platform="wsesim", *, build_dir=None, pto_isa_root=None):
    return {
        mode: worker.register(callable)
        for mode, callable in build(platform, build_dir=build_dir, pto_isa_root=pto_isa_root).items()
    }
