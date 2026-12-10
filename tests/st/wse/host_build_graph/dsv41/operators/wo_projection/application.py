# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original WO cases and final checks with native Simpler build sources."""

from pathlib import Path

from . import golden

INTERFACE_VERSION = 2
cases = ("fixed_batch", "native_grouped_projection")
final_checks = {"operator_precision": golden.check_precision}


def example(case, run, compare):
    actual = run(golden.make_inputs(case))
    compare(actual["attention_out"], final_check="operator_precision")


def build_spec(config):
    device = Path(__file__).parent / "kernels"
    return dict(
        platform="wsesim",
        runtime="host_build_graph",
        incore=device / "incore/kernel.cpp",
        orchestration=device / "orchestration/project_wo.cpp",
        pto_isa_root=config.get("pto_isa_root"),
        build_root=config.get("build_root"),
    )
