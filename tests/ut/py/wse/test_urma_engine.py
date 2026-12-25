# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise WSE URMA windows, peer ordering and ticket reuse with real DMA."""

import subprocess
from pathlib import Path

from simpler_setup.kernel_compiler import KernelCompiler


def test_urma_native(tmp_path):
    compiler = KernelCompiler("wsesim")
    src = compiler.project_root / "src"
    host = src / "wse/platform/sim/host"
    (tmp_path / "hardware_defaults.h").write_text("""
#pragma once
#include <cstdint>
namespace wse {
constexpr unsigned DEFAULT_CORES = 1, DEFAULT_PES = 4;
constexpr uint64_t DEFAULT_KERNEL_SYNC_BYTES = 65536, DEFAULT_CALENDAR_SYNC_BYTES = 65536;
constexpr uint64_t DEFAULT_GLOBAL_MEMORY_BYTES = 65536, DEFAULT_BATCHER_GM_BYTES = 8192;
constexpr uint64_t DEFAULT_CAPACITIES[] = {131072}, DEFAULT_RESERVES[] = {65536};
}
""")
    binary = tmp_path / "urma_engine_check"
    includes = [tmp_path, host, src / "common/worker", *compiler.get_orchestration_include_dirs("host_build_graph")]
    sources = ["group_service", "urma_transport", "sram_storage", "dma_engine", "urma_engine"]
    subprocess.run(
        [
            compiler.gxx15.cxx_path,
            "-std=c++17",
            "-O2",
            "-pthread",
            *(f"-I{path}" for path in includes),
            *(str(host / f"{name}.cpp") for name in sources),
            str(Path(__file__).with_name(f"{binary.name}.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary), str(tmp_path / "session")], check=True, timeout=30)
