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
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse._arena import build_hbg_callable

from simpler_setup.environment import PROJECT_ROOT
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.runtime_builder import RuntimeBuilder

_HARDWARE = json.loads((PROJECT_ROOT / "src/wse/platform/config/default_simulation.json").read_text())["hardware"]
DEFAULT_CORES = _HARDWARE["core_count"]
DEFAULT_PES_PER_CORE = _HARDWARE["pe_per_core"]
DEFAULT_TOTAL_PES = DEFAULT_CORES * DEFAULT_PES_PER_CORE


def build_callable(
    platform, directory, orchestration, signature, kernels, extra_include_dirs=(), *, pools=(), entry_prefix=None
):
    compiler = KernelCompiler(platform)
    includes = compiler.get_orchestration_include_dirs("host_build_graph") + list(extra_include_dirs)
    children = []
    for index, (source, arguments) in enumerate(kernels):
        binary = compiler.compile_incore(str(directory / source), core_type="", extra_include_dirs=includes)
        children.append((index, CoreCallable.build(signature=arguments, binary=binary)))
    program = dict(
        signature=signature,
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration("host_build_graph", str(directory / orchestration)),
        children=children,
    )
    if entry_prefix is not None:
        program.update(func_name=f"{entry_prefix}_entry", config_name=f"{entry_prefix}_config")
    if pools:
        return build_hbg_callable(**program, pools=pools)
    return ChipCallable.build(**program, platform=platform)


def byte_args(buffers, *scalars, inputs=1):
    """Pass whole UINT8 allocations in input, output, scalar order."""
    args = TaskArgs()
    for index, buffer in enumerate(buffers):
        tag = TensorArgType.INPUT if index < inputs else TensorArgType.OUTPUT_EXISTING
        args.add_tensor(buffer.tensor((buffer.nbytes,), DataType.UINT8), tag)
    for value in scalars:
        args.add_scalar(value)
    return args


def capture_config(directory, level=2):
    config = CallConfig()
    config.output_prefix = str(directory)
    config.enable_chip_swimlane = level
    return config


@contextmanager
def dma_worker(platform, device, *, gated=True):
    """Release the blocked DMA thread before closing the worker, even on failure."""
    with ExitStack() as stack:
        release = None
        if gated:
            gate, release = os.pipe()
            stack.callback(os.close, gate)
            stack.callback(os.close, release)
            stack.enter_context(patch.dict(os.environ, {"SIMPLER_DMA_TEST_GATE_FD": str(gate)}))
        worker = stack.enter_context(
            Worker(WorkerSpec(2, device_id=device), platform=platform, runtime="host_build_graph")
        )
        if gated:
            stack.callback(os.write, release, b"x")
        worker.init()
        yield worker, release


def dma_scene_args():
    _, platform, lib, device, output, *extra = sys.argv
    RuntimeBuilder._LIB_DIR = Path(lib)
    return platform, int(device), Path(output), *extra


def run_with_dma_gate(module, root, tmp_path, platform, device, *extra):
    """Run the scene in a fresh process with the DMA copy gate installed."""
    gate = tmp_path / "copy_gate.so"
    subprocess.run(
        [
            KernelCompiler(platform).gxx15.cxx_path,
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(Path(__file__).parent / "dma/copy_gate.cpp"),
            "-ldl",
            "-o",
            str(gate),
        ],
        check=True,
        timeout=90,
    )
    env = os.environ.copy()
    # ASan must remain first in the loader's list.
    env["LD_PRELOAD"] = os.pathsep.join(filter(None, (env.get("LD_PRELOAD"), str(gate))))
    result = subprocess.run(
        [sys.executable, "-m", module, platform, str(RuntimeBuilder._LIB_DIR), str(device), str(tmp_path), *extra],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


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
