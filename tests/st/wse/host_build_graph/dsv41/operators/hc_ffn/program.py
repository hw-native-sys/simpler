# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native HC_FFN build and launch interface."""
# ruff: noqa: PLC0415 -- Compilation and native ABI imports are explicit launch work.
from pathlib import Path

from .kernels.orchestration.deploy import EXCHANGE, PHASES, STAGES, bind, launch, pack_inputs, phases, upload_inputs

__all__ = ["bind", "launch", "upload_inputs", "build_spec", "build", "pack_inputs", "EXCHANGE", "STAGES", "PHASES", "phases"]

SOURCE_DIR = Path(__file__).resolve().parent


def build_spec(config=None):
    config = {} if config is None else config
    kernels = SOURCE_DIR / "kernels"
    return dict(
        platform="wsesim",
        runtime="host_build_graph",
        incore=[kernels / "incore" / f"{name}.cpp" for name in STAGES],
        orchestration=kernels / "orchestration/orchestration.cpp",
        pto_isa_root=config.get("pto_isa_root"),
    )


def build(build_root, *, pto_isa_root=None):
    from simpler.task_interface import ArgDirection as D
    from simpler.task_interface import ChipCallable, CoreCallable
    from simpler_setup.kernel_compiler import KernelCompiler

    class ExactCompiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]

    spec = build_spec(dict(pto_isa_root=pto_isa_root))
    compiler = ExactCompiler(spec["platform"])
    include = compiler.get_orchestration_include_dirs(spec["runtime"])
    build_root = Path(build_root)
    for kind in ("incore", "orchestration"):
        (build_root / kind).mkdir(parents=True, exist_ok=True)
    children = []
    for i, source in enumerate(spec["incore"]):
        binary = compiler.compile_incore(
            str(source), core_type="", pto_isa_root=spec["pto_isa_root"],
            extra_include_dirs=include, build_dir=str(build_root / "incore"),
        )
        children.append((i, CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR, D.SCALAR], binary=binary)))
    orch = compiler.compile_orchestration(
        spec["runtime"], str(spec["orchestration"]), build_dir=str(build_root / "orchestration"),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 21 + [D.SCALAR],
        func_name="aicpu_orchestration_entry", config_name="aicpu_orchestration_config",
        binary=orch, children=children,
    )
