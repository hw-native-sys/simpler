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
from .kernels.orchestration.deploy import (
    bind_resident_inputs,
    deploy,
    launch,
    prepare_resident,
    resident_endpoints,
)

__all__ = [
    "build",
    "build_core",
    "register",
    "bind_resident_inputs",
    "deploy",
    "launch",
    "prepare_resident",
    "resident_endpoints",
]


def build_core(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    return CoreCallable.build(
        signature=[D.INOUT, D.IN, D.INOUT, D.IN, D.IN] + [D.SCALAR] * 4,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    core = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    orchestration = compiler.compile_orchestration(
        "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
    )
    return ChipCallable.build(
        signature=[D.INOUT, D.IN, D.IN] * 20 + [D.IN, D.INOUT] + [D.SCALAR] * (3 + CORE_LIST_WORDS),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=orchestration,
        children=[(1, core)],
    )


def register(worker, platform="wsesim", *, build_dir=None, pto_isa_root=None):
    return worker.register(build(platform, build_dir=build_dir, pto_isa_root=pto_isa_root))
