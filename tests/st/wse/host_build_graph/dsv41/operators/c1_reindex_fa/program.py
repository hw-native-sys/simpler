# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native fetch and public sparse-attention compilation/registration."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.exchange import native as exchange
from ..sparse_attn.program import build_program as build_attention


@dataclass
class Program:
    fetch: object
    attention: object
    exchange: object
    scan: object

    def register(self, worker, deployment):
        return dict(
            fetch=worker.register(self.fetch),
            attention=worker.register(self.attention),
            exchange=self.exchange.register(worker, deployment.counts),
            scan=worker.register(self.scan),
        )


def build_program(work_dir, *, pto_isa_root=None):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    compiler = KernelCompiler("wsesim")
    core = CoreCallable.build(
        signature=[D.IN] * 3 + [D.INOUT] * 3 + [D.IN] * 2 + [D.SCALAR] * 2,
        binary=compiler.compile_incore(
            str(here / "kernels/incore/sparse_fetch.cpp"),
            core_type="",
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=str(work_dir),
        ),
    )
    fetch = ChipCallable.build(
        signature=([D.IN] * 3 + [D.INOUT] * 3 + [D.IN] * 2) * 20 + [D.SCALAR] * 2,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(here / "kernels/orchestration/fetch.cpp"), build_dir=str(work_dir)
        ),
        children=[(56, core)],
    )
    scan_core = CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 6 + [D.INOUT, D.SCALAR],
        binary=compiler.compile_incore(
            str(here / "kernels/incore/kernel.cpp"),
            core_type="",
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=str(work_dir),
        ),
    )
    scan = ChipCallable.build(
        signature=([D.INOUT] + [D.IN] * 6 + [D.INOUT]) * 30,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(here / "kernels/orchestration/orchestration.cpp"), build_dir=str(work_dir)
        ),
        children=[(75, scan_core)],
    )
    return Program(
        fetch,
        build_attention(work_dir / "attention", pto_isa_root=pto_isa_root),
        exchange.build(build_dir=str(work_dir / "exchange"), pto_isa_root=str(pto_isa_root) if pto_isa_root else None),
        scan,
    )
