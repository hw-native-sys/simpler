# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native compilation and registration for C1 fetch and its sparse-attention dependency."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.program import build_program as build_attention

HERE = Path(__file__).parent


@dataclass
class Program:
    gather: object
    fetch: object
    attention: object

    def register(self, worker):
        return Program(*(worker.register(program) for program in (self.gather, self.fetch, self.attention)))


def build_program(work_dir, *, pto_isa_root=None):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler("wsesim")
    children = []
    for source, signature in (
        ("gather_segments.cpp", [D.INOUT, D.SCALAR]),
        ("sparse_fetch.cpp", [D.INOUT, D.IN]),
    ):
        binary = compiler.compile_incore(
            str(HERE / "kernels/incore" / source),
            core_type="",
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=str(work_dir),
        )
        children.append((len(children), CoreCallable.build(signature=signature, binary=binary)))
    orchestration = compiler.compile_orchestration(
        "host_build_graph",
        str(HERE / "kernels/orchestration/orchestration.cpp"),
        build_dir=str(work_dir),
    )
    native = [
        ChipCallable.build(
            signature=[D.INOUT, D.IN] * 30,
            func_name=f"{phase}_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=orchestration,
            children=children,
        )
        for phase in ("gather", "fetch")
    ]
    return Program(*native, build_attention(work_dir / "sparse_attn", online=True, pto_isa_root=pto_isa_root))
