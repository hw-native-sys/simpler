# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""TMR and HBG deferred completion errors with the real A2/A3 kernel API and PTO CPU headers."""

import shutil
import subprocess
from pathlib import Path

import pytest

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root


@pytest.mark.parametrize(
    "runtime,task_id",
    [("host_build_graph", "TaskId::make_global(42)"), ("tensormap_and_ringbuffer", "TaskId::make(0, 42)")],
)
def test_deferred_completion_preserves_first_error(tmp_path, runtime, task_id):
    compiler = shutil.which("g++-15")
    if compiler is None:
        pytest.skip("Kernel context fixture requires the PTO CPU compiler g++-15")
    includes = KernelCompiler("a2a3sim").get_orchestration_include_dirs(runtime)
    binary = tmp_path / "async_context"
    subprocess.run(
        [
            compiler,
            "-std=c++23",
            "-D__CPU_SIM",
            f"-DTEST_TASK_ID={task_id}",
            "-DPTO_CPU_MAX_THREADS=1",
            *[f"-I{path}" for path in includes],
            f"-I{ensure_pto_isa_root()}/include",
            str(Path(__file__).with_name("a2a3_async_context.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([str(binary)], check=True, timeout=10)
