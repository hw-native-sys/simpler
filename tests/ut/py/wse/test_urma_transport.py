# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check independent URMA request and progress queues across a group."""

import subprocess
from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler


def test_urma_transport_fifo(tmp_path):
    compiler = KernelCompiler("wsesim")
    platform = compiler.project_root / "src/wse/platform"
    binary = tmp_path / "urma_transport_check"
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            "-O2",
            "-pthread",
            "-I" + str(platform / "include"),
            "-I" + str(platform / "sim/host"),
            "-I" + str(platform.parent / "runtime/host_build_graph/runtime"),
            "-I" + str(platform.parent / "runtime/host_build_graph/common"),
            "-I" + str(compiler.project_root / "src/common/platform/include"),
            "-I" + str(compiler.project_root / "src/common"),
            "-I" + str(compiler.project_root / "src/common/task_interface"),
            "-I" + str(compiler.project_root / "src/common/worker"),
            str(platform / "sim/host/group_service.cpp"),
            str(platform / "sim/host/urma_transport.cpp"),
            str(Path(__file__).with_name("urma_transport_check.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary), str(tmp_path / "session")], check=True, timeout=10)
