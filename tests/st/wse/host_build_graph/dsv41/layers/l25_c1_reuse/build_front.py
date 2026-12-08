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
from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path

SOURCE_DIR = Path(__file__).resolve().parent


FRONT_PHASES = (
    (
        "hc_qa",
        32,
        3,
        (
            "prepare_stats",
            "sum_stats",
            "gather_stats_publish_norm",
            "gather_norm_project_qa",
            "sum_qa",
            "gather_qa_finalize",
        ),
    ),
    ("window_q", 48, 2, ("prepare_publish_packet", "gather_packet_project_q")),
    ("window_kv", 64, 2, ("project_window_kv", "sum_window_kv", "gather_window_kv_prepare_cache")),
)


class ExactCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build():
    c = ExactCompiler("wsesim")
    inc = c.get_orchestration_include_dirs("host_build_graph")
    orch = c.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/front.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    result = {}
    for name, first_id, nt, phases in FRONT_PHASES:
        children = []
        for part, semantic_name in enumerate(phases):
            binary = c.compile_incore(
                str(SOURCE_DIR / "kernels" / "incore" / f"{name}_{semantic_name}.cpp"),
                core_type="",
                extra_include_dirs=inc,
                build_dir=str(artifact_path(__file__, "build")),
            )
            core = CoreCallable.build(signature=[D.INOUT] * nt + [D.SCALAR], binary=binary)
            children.append((first_id + part, core))
        result[name] = ChipCallable.build(
            signature=[D.INOUT] * (32 if name == "hc_qa" else 31) + [D.SCALAR],
            func_name=name,
            config_name=name + "_config",
            binary=orch,
            children=children,
        )
    return result
