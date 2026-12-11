# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...layout import read_layout

SOURCE_DIR = Path(__file__).resolve().parents[2]
LAYOUT = read_layout(SOURCE_DIR / "kernels/incore/layout.h")

PREPARE = "prepare_cache_shard"
GATHER = "gather_segments"


def producer_core(index):
    return 6 * (index // 2) + 3 * (index % 2) + 2


def receiver_core(index):
    return 3 * (index // 2) + index % 2


def slot_plan(slots):
    if slots.shape != (LAYOUT["Tokens"],) or slots.dtype != np.dtype("<u4"):
        raise ValueError("window cache requires the eight host slot IDs as uint32")
    if np.any(slots >= LAYOUT["WindowSlots"]):
        raise ValueError("window cache slot out of range")
    latest = {int(slot): token for token, slot in enumerate(slots)}
    table = np.empty((LAYOUT["Tokens"], 2), dtype="<u4")
    table[:, 0] = LAYOUT["WindowSlots"]
    table[:, 1] = 0
    table[: len(latest)] = list(latest.items())
    return table


class WindowCacheCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build(build_dir):
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    compiler = WindowCacheCompiler("wsesim")
    runtime = "host_build_graph"
    orch = compiler.compile_orchestration(
        runtime, str(SOURCE_DIR / "kernels/orchestration/orchestration.cpp"), build_dir=str(build_dir)
    )
    callables = {}
    stages = (
        (
            PREPARE,
            20,
            "kernel.cpp",
            [D.INOUT] * (LAYOUT["ProducerCores"] + 1) + [D.SCALAR],
            [D.INOUT, D.INOUT, D.SCALAR],
        ),
        (
            GATHER,
            120,
            "gather_segments.cpp",
            [D.INOUT] * LAYOUT["ReceiverCores"] + [D.IN, D.IN],
            [D.INOUT, D.IN, D.IN],
        ),
    )
    for stage, entry, source, chip_signature, core_signature in stages:
        binary = compiler.compile_incore(
            str(SOURCE_DIR / "kernels/incore" / source),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs(runtime),
            build_dir=str(build_dir),
        )
        child = CoreCallable.build(signature=core_signature, binary=binary)
        callables[stage] = ChipCallable.build(
            signature=chip_signature,
            func_name=stage,
            config_name=stage + "_config",
            binary=orch,
            children=[(entry, child)],
        )
    return callables
