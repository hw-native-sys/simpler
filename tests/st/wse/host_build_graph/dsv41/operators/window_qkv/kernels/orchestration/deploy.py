# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable
from simpler_setup.kernel_compiler import KernelCompiler

from ...layout import read_layout

SOURCE_DIR = Path(__file__).resolve().parents[2]
LAYOUT = read_layout(SOURCE_DIR / "kernels/incore/layout.h")

QUERY = "project_window_q"
PROJECT_KV = "project_window_kv"
SUM_KV = "sum_window_kv"
GATHER_KV = "gather_window_kv"

DEVICES = LAYOUT["Devices"]
QUERY_CORES = LAYOUT["QueryOwners"] // DEVICES
KV_CORES = LAYOUT["KvOwners"] // DEVICES


def owner_location(rank):
    core, device = divmod(rank, DEVICES)
    return device, core


class WindowQkvCompiler(KernelCompiler):
    def __init__(self, entry_define):
        super().__init__("wsesim")
        self.entry_define = entry_define

    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off", f"-D{self.entry_define}"]


def build(build_dir):
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    runtime = "host_build_graph"
    compiler = KernelCompiler("wsesim")
    orchestration = compiler.compile_orchestration(
        runtime, str(SOURCE_DIR / "kernels/orchestration/orchestration.cpp"), build_dir=str(build_dir)
    )
    stages = (
        (QUERY, 17, "WINDOW_QKV_QUERY", [D.INOUT] * QUERY_CORES, [D.INOUT]),
        (
            PROJECT_KV,
            18,
            "WINDOW_QKV_PROJECT_KV",
            [D.INOUT] * (KV_CORES + 1) + [D.SCALAR],
            [D.INOUT, D.INOUT, D.SCALAR],
        ),
        (SUM_KV, 19, "WINDOW_QKV_SUM", [D.IN, D.INOUT, D.SCALAR], [D.IN, D.INOUT, D.SCALAR]),
        (GATHER_KV, 20, "WINDOW_QKV_GATHER", [D.INOUT] * KV_CORES + [D.IN], [D.INOUT, D.IN]),
    )
    callables = {}
    for name, entry, entry_define, chip_signature, core_signature in stages:
        entry_dir = build_dir / name
        entry_dir.mkdir(exist_ok=True)
        binary = WindowQkvCompiler(entry_define).compile_incore(
            str(SOURCE_DIR / "kernels/incore/kernel.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs(runtime),
            build_dir=str(entry_dir),
        )
        child = CoreCallable.build(signature=core_signature, binary=binary)
        callables[name] = ChipCallable.build(
            signature=chip_signature,
            func_name=name,
            config_name=name + "_config",
            binary=orchestration,
            children=[(entry, child)],
        )
    return callables
