# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the loader contract on images produced by the CANN linker."""

import struct
from typing import NamedTuple

import pytest

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler


class _Section(NamedTuple):
    name: int
    type: int
    addr: int
    offset: int
    size: int
    link: int

    def data(self, image: bytes) -> bytes:
        return image[self.offset : self.offset + self.size]


def _assert_kernel_entry_first(image: bytes) -> None:
    # The SDK link must retain kernel_entry even though the loader accepts stripped images.
    assert image[:6] == b"\x7fELF\x02\x01"  # Little-endian ELF64
    shoff, shentsize, shnum, shstrndx = struct.unpack_from("<Q10xHHH", image, 40)
    sections = [_Section(*struct.unpack_from("<II8xQQQI", image, shoff + i * shentsize)) for i in range(shnum)]
    names = sections[shstrndx].data(image)
    for text_index, text in enumerate(sections):
        if names.startswith(b".text\0", text.name):
            break
    else:
        pytest.fail("Linked ELF has no .text section")

    for section in sections:
        if section.type != 2:  # SHT_SYMTAB
            continue
        strings = sections[section.link].data(image)
        for name, _, _, shndx, value, _ in struct.iter_unpack("<IBBHQQ", section.data(image)):
            if strings.startswith(b"kernel_entry\0", name):
                assert shndx != 0, "kernel_entry is undefined"
                assert shndx == text_index
                assert value == text.addr
                return
    pytest.fail("Linked ELF has no kernel_entry in its symbol table")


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
    _assert_kernel_entry_first(image)
    assert extract_text_section(image)
