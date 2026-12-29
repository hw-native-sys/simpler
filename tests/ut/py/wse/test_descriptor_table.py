# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the shared Host/PE descriptor table bounds, including empty tables."""

import subprocess
from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler


def test_descriptor_table_bounds(tmp_path):
    compiler = KernelCompiler("wsesim")
    host = compiler.project_root / "src/wse/platform/sim/host"
    includes = compiler.get_orchestration_include_dirs("host_build_graph") + [str(host)]
    binary = tmp_path / "descriptor_table_check"
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            "-O2",
            *["-I" + path for path in includes],
            str(host / "ordinary_boundary_access.cpp"),
            str(Path(__file__).with_name("descriptor_table_check.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=10)
