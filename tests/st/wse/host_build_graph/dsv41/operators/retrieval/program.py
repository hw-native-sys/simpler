# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native source index scan and common cache-publication registration."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.exchange import native as exchange


@dataclass
class Program:
    scan: object
    exchange: object

    def register(self, worker, deployment):
        return dict(scan=worker.register(self.scan), exchange=self.exchange.register(worker, deployment.counts))


def _compile_scan(work_dir, pto_isa_root, incore, orch, signature, block_signature):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    compiler = KernelCompiler("wsesim")
    core = CoreCallable.build(
        signature=block_signature,
        binary=compiler.compile_incore(
            str(here / "kernels/incore" / incore),
            core_type="",
            build_dir=str(work_dir),
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return ChipCallable.build(
        signature=signature,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=compiler.compile_orchestration(
            "host_build_graph", str(here / "kernels/orchestration" / orch), build_dir=str(work_dir)
        ),
        children=[(138, core)],
    )


def build_device_program(work_dir, *, pto_isa_root=None):
    """One Chip call covers all eight tokens on the executing Device."""
    return _compile_scan(
        work_dir,
        pto_isa_root,
        "single_device.cpp",
        "single_device.cpp",
        [D.INOUT] * 120 + [D.IN] * 16 + [D.SCALAR] * 15,
        [D.INOUT, D.IN, D.IN, D.SCALAR],
    )


def build_program(work_dir, *, pto_isa_root=None):
    work_dir = Path(work_dir)
    scan = _compile_scan(
        work_dir,
        pto_isa_root,
        "kernel.cpp",
        "orchestration.cpp",
        ([D.INOUT] + [D.IN] * 4) * 30 + [D.IN] * 4 + [D.SCALAR] * 3,
        [D.INOUT] + [D.IN] * 8 + [D.SCALAR],
    )
    return Program(
        scan,
        exchange.build(build_dir=str(work_dir / "exchange"), pto_isa_root=str(pto_isa_root) if pto_isa_root else None),
    )
