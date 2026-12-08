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

from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path

from .build_front import ExactCompiler

SOURCE_DIR = Path(__file__).resolve().parent


def build():
    c = ExactCompiler("wsesim")
    inc = c.get_orchestration_include_dirs("host_build_graph")
    binary = c.compile_incore(
        str(SOURCE_DIR / "kernels" / "incore/bridge.cpp"),
        core_type="",
        extra_include_dirs=inc,
        build_dir=str(artifact_path(__file__, "build")),
    )
    core = CoreCallable.build(signature=[D.INOUT, D.INOUT, D.IN, D.SCALAR, D.SCALAR, D.SCALAR], binary=binary)
    orch = c.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/bridge.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 31 + [D.IN, D.SCALAR, D.SCALAR],
        func_name="bridge_entry",
        config_name="bridge_config",
        binary=orch,
        children=[(0, core)],
    )
