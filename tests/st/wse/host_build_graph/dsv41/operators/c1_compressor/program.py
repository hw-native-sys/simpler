# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native compilation, registration and launch interface for C1 compressor."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from .kernels.orchestration.deploy import deploy

ROOT = Path(__file__).parent


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir:
        for name in ("incore", "orchestration"):
            (Path(build_dir) / name).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    includes = compiler.get_orchestration_include_dirs("host_build_graph")
    kernel = compiler.compile_incore(
        str(ROOT / "kernels/incore/kernel.cpp"),
        core_type="",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=includes,
        build_dir=str(Path(build_dir) / "incore") if build_dir else None,
    )
    orchestration = compiler.compile_orchestration(
        "host_build_graph",
        str(ROOT / "kernels/orchestration/orchestration.cpp"),
        build_dir=str(Path(build_dir) / "orchestration") if build_dir else None,
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 31 + [D.SCALAR] * 32,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=orchestration,
        children=[
            (
                phase,
                CoreCallable.build(
                    signature=[D.INOUT, D.OUT if phase == 0 else D.INOUT] + [D.SCALAR] * 3, binary=kernel
                ),
            )
            for phase in range(4)
        ],
    )


def register(worker, **kwargs):
    return worker.register(build(**kwargs))


def launch(worker, handle, inputs, config=None, device_ids=(0, 1, 2, 3)):
    return deploy(worker, handle, inputs, config=config, device_ids=device_ids)
