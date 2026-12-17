# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the A2/A3 host build with an isolated include search path."""

import json
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]


def test_host_configures_rdma_with_only_pinned_isa_and_cann(tmp_path):
    # Restrict header discovery so installed development packages cannot hide a dependency.
    cann = tmp_path / "cann"
    isa = tmp_path / "pto-isa"
    build = tmp_path / "build"
    (cann / "lib64").mkdir(parents=True)
    (cann / "lib64/libhcomm.so").touch()
    subprocess.run(
        [
            "cmake",
            "-S",
            str(_ROOT / "src/a2a3/platform/onboard/host"),
            "-B",
            str(build),
            f"-DSIMPLER_CMAKE_DIR={_ROOT / 'cmake'}",
            "-DSIMPLER_RUNTIME_NAME=tensormap_and_ringbuffer",
            "-DCUSTOM_INCLUDE_DIRS=",
            f"-DPTO_ISA_ROOT={isa}",
            f"-DASCEND_HOME_PATH={cann}",
            f"-DCMAKE_FIND_ROOT_PATH={tmp_path}",
            "-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        ],
        check=True,
        timeout=30,
    )
    commands = json.loads((build / "compile_commands.json").read_text())
    host = next(entry["command"] for entry in commands if Path(entry["file"]).name == "comm_hccl.cpp")
    assert "-DPTO_COMM_WORKSPACE_RDMA_SUPPORTED=1" in host
    assert "-DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED" in host
    assert str(isa / "pkg_inc") in host
