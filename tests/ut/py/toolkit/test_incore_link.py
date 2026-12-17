# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the loader contract on images produced by the CANN linker."""

import pytest

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler


@pytest.mark.requires_toolkit
@pytest.mark.parametrize(
    "platform", [pytest.param(arch, marks=pytest.mark.platforms([arch])) for arch in ("a2a3", "a5")]
)
def test_incore_entry_precedes_out_of_line_helpers(tmp_path, platform):
    # Two helpers and a large entry exercise LLD's placement of ordered sections
    # between other functions. The padding is only for this link-only test.
    source = tmp_path / "kernel.cpp"
    source.write_text(
        """
        #include "task_interface/data_type.h"

        extern "C" __aicore__ __attribute__((noinline)) void init(__gm__ int *p) { *p = 1; }
        extern "C" __aicore__ __attribute__((noinline)) void scale(__gm__ int *p) { *p *= 2; }
        extern "C" __aicore__ void kernel_entry(__gm__ int *p) {
            init(p);
            scale(p);
            __asm__ volatile(".space 0x80000");
        }
        """
    )
    image = KernelCompiler(platform).compile_incore(str(source), pto_isa_root=str(tmp_path))
    assert extract_text_section(image)
