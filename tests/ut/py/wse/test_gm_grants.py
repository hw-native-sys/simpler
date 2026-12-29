# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit native GM grants preserve permissions, source data and domain isolation."""

import subprocess
from pathlib import Path

import pytest

from simpler_setup.kernel_compiler import KernelCompiler


@pytest.mark.parametrize("domain_width,global_bytes", [(1, 16384), (4, 16384), (2, 16384), (4, 0)])
def test_page_grant_is_read_only_revocable_and_has_no_implicit_foreign_mapping(tmp_path, domain_width, global_bytes):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    (tmp_path / "hardware_defaults.h").write_text(f"""
#pragma once
#include <cstdint>
namespace wse {{
constexpr unsigned DEFAULT_CORES = 2, DEFAULT_PES = 4;
constexpr uint32_t DEVICES_PER_GM_DOMAIN = {domain_width};
constexpr uint64_t DEFAULT_KERNEL_SYNC_BYTES = 4096, DEFAULT_CALENDAR_SYNC_BYTES = 4096;
constexpr uint64_t DEFAULT_GLOBAL_MEMORY_BYTES = {global_bytes}, DEFAULT_BATCHER_GM_BYTES = 0;
constexpr uint64_t DEFAULT_CAPACITIES[] = {{8192, 12288}}, DEFAULT_RESERVES[] = {{4096, 4096}};
}}
""")
    binary = tmp_path / "gm_grants"
    includes = [
        tmp_path,
        root / "src/wse/platform/include",
        root / "src/wse/platform/sim/host",
        root / "src/common/platform/include",
    ]
    subprocess.run(
        [compiler.gxx15.cxx_path, "-std=c++17", "-O2", "-pthread"]
        + [f"-I{directory}" for directory in includes]
        + [
            str(Path(__file__).with_name("gm_grants_check.cpp")),
            str(root / "src/wse/platform/sim/host/sram_storage.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    directory = tmp_path / "session"
    directory.mkdir()
    subprocess.run([str(binary), str(directory)], check=True, timeout=30)
