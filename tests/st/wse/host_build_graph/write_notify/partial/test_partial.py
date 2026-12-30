# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Abort an independent communication row with a live prefix of DMA descriptors."""

import subprocess
from pathlib import Path

import pytest

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.runtime_builder import RuntimeBuilder

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _run_native(tmp_path, st_platform, name):
    compiler = KernelCompiler(st_platform)
    binaries = RuntimeBuilder(st_platform).get_binaries("host_build_graph")
    root = compiler.project_root / "src"
    libraries = (binaries.aicore_path, binaries.host_path, binaries.sim_context_path)
    binary = tmp_path / name
    subprocess.run(
        [
            compiler.host_gxx.cxx_path,
            "-std=c++17",
            "-pthread",
            "-D__CPU_SIM",
            *(f"-I{path}" for path in compiler.get_orchestration_include_dirs("host_build_graph")),
            f"-I{root / 'wse/runtime/host_build_graph/pe'}",
            f"-I{root / 'common/platform/sim/sim_context'}",
            f"-I{root / 'wse/platform/sim/host'}",
            str(Path(__file__).with_name(f"{name}.cpp")),
            *(str(path) for path in libraries),
            *(f"-Wl,-rpath,{path.parent}" for path in libraries),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=45, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stderr


def test_partial_delivery(tmp_path, st_platform):
    stderr = _run_native(tmp_path, st_platform, "partial")
    assert "injected DMA submission failure" in stderr
    assert "peer cancelled" in stderr


def test_move_progress(tmp_path, st_platform):
    assert "peer cancelled" in _run_native(tmp_path, st_platform, "move_progress")
