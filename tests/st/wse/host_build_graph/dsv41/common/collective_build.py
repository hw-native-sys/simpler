# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile the tagged collective kernels with the host graph orchestration headers."""

from pathlib import Path

from simpler.task_interface import CoreCallable


def compile_core(compiler, source, signature, build_dir, pto_isa_root, *, includes=()):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return CoreCallable.build(
        signature=signature,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph") + list(includes),
        ),
    )


def orchestration(compiler, name, build_dir):
    source = Path(__file__).resolve().parents[1] / "operators" / name / "kernels/orchestration/orchestration.cpp"
    return compiler.compile_orchestration("host_build_graph", str(source), build_dir=str(build_dir))
