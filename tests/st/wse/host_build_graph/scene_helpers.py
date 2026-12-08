# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Helpers for WSE scene execution and capture verification."""

import json
import subprocess
import sys

from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.environment import PROJECT_ROOT
from simpler_setup.kernel_compiler import KernelCompiler

_HARDWARE = json.loads((PROJECT_ROOT / "src/wse/platform/config/default_simulation.json").read_text())["hardware"]
DEFAULT_CORES = _HARDWARE["core_count"]
DEFAULT_PES_PER_CORE = _HARDWARE["pe_per_core"]
DEFAULT_TOTAL_PES = DEFAULT_CORES * DEFAULT_PES_PER_CORE


def build_callable(platform, directory, orchestration, signature, kernels, extra_include_dirs=()):
    compiler = KernelCompiler(platform)
    includes = compiler.get_orchestration_include_dirs("host_build_graph") + list(extra_include_dirs)
    children = []
    for index, (source, arguments) in enumerate(kernels):
        binary = compiler.compile_incore(str(directory / source), core_type="", extra_include_dirs=includes)
        children.append((index, CoreCallable.build(signature=arguments, binary=binary)))
    return ChipCallable.build(
        signature=signature,
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration("host_build_graph", str(directory / orchestration)),
        children=children,
    )


def convert_swimlane(directory):
    subprocess.run(
        [sys.executable, "-m", "simpler_setup.tools.swimlane_converter", str(directory / "chip_swimlane_records.json")],
        check=True,
        timeout=60,
    )
    return json.loads((directory / "merged_swimlane.json").read_text())


def requested_chip_level(request, default=0):
    """Honor an explicit level, including zero. An access-only run collects no chip lanes."""
    level = request.config.getoption("--enable-chip-swimlane")
    if level is not None:
        return level
    if request.config.getoption("--enable-memory-trace") or request.config.getoption("--enable-sync-trace"):
        return 0
    return default
