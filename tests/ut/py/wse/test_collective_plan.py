# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check C++ orchestration with reordered Cores and nonuniform frame offsets."""

import subprocess
from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler


def test_collective_plan(tmp_path):
    compiler = KernelCompiler("wsesim")
    binary = tmp_path / "plan"
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            *["-I" + path for path in compiler.get_orchestration_include_dirs("host_build_graph")],
            "-I" + str(compiler.project_root / "tests/st/wse/host_build_graph/dsv41"),
            str(Path(__file__).with_name("collective_plan_check.cpp")),
            str(compiler.project_root / "src/common/host_build_graph/host/orchestration/orch_binding.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=10)
