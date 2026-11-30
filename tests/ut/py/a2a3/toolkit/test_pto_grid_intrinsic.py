# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the existing A3 Grid include and coordinate contract with the pinned ISA; no device."""

import pytest

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

pytestmark = [pytest.mark.requires_toolkit, pytest.mark.platforms(["a2a3"])]


def test_pinned_pto_keeps_grid_intrinsic_compilable(tmp_path):
    source = tmp_path / "grid_coordinate.cpp"
    source.write_text(
        "#include <pto/pto-inst.hpp>\n"
        "#include <pto/npu/a2a3/grid_intrinsic.hpp>\n"
        'extern "C" AICORE void kernel_entry(__gm__ uint64_t *args) {\n'
        "    auto coord = pto::GetGridCoord(pto::GridShape{1, 2});\n"
        "    auto *output = reinterpret_cast<__gm__ uint32_t *>(args[0]);\n"
        "    output[0] = coord.row; output[1] = coord.col;\n"
        "}\n"
    )
    image = KernelCompiler("a2a3").compile_incore(str(source), "aiv", ensure_pto_isa_root(), build_dir=str(tmp_path))
    assert len(image) > 0
