# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CMake compile command for the A2/A3 onboard communication backend."""

import json
import subprocess
from pathlib import Path

from simpler_setup.platform_info import load_build_config

_ROOT = Path(__file__).resolve().parents[4]


def host_compile_command(tmp_path, runtime, cann, isa):
    build = tmp_path / "build"
    runtime_dir = _ROOT / "src/a2a3/runtime" / runtime
    host = load_build_config(runtime_dir / "build_config.py")["host"]
    includes = ";".join(str((runtime_dir / path).resolve()) for path in host["include_dirs"])
    subprocess.run(
        [
            "cmake",
            "-S",
            str(_ROOT / "src/a2a3/platform/onboard/host"),
            "-B",
            str(build),
            f"-DSIMPLER_CMAKE_DIR={_ROOT / 'cmake'}",
            f"-DSIMPLER_RUNTIME_NAME={runtime}",
            f"-DCUSTOM_INCLUDE_DIRS={includes}",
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
    return next(entry for entry in commands if Path(entry["file"]).name == "comm_hccl.cpp")
