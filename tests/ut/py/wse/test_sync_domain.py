# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device-private application SRAM, Kernel Sync and Calendar Sync mappings."""

import subprocess

from simpler_setup.kernel_compiler import KernelCompiler


def test_device_sram_and_sync_pages_are_private(tmp_path):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    (tmp_path / "hardware_defaults.h").write_text("""
#pragma once
#include <cstdint>
namespace wse {
constexpr unsigned DEFAULT_CORES = 2, DEFAULT_PES = 4;
constexpr uint64_t DEFAULT_KERNEL_SYNC_BYTES = 4096, DEFAULT_CALENDAR_SYNC_BYTES = 4096;
constexpr uint64_t DEFAULT_GLOBAL_MEMORY_BYTES = 16384, DEFAULT_BATCHER_GM_BYTES = 0;
constexpr uint64_t DEFAULT_CAPACITIES[] = {8192, 12288}, DEFAULT_RESERVES[] = {4096, 4096};
}
""")
    source = tmp_path / "sync_domain.cpp"
    source.write_text(r"""
#include "sram_storage.h"
#include "dma_engine.h"
#include <cassert>
#include <stdexcept>

template <class F> void rejected(F call) {
    bool caught = false;
    try { call(); } catch (const std::exception &) { caught = true; }
    assert(caught);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::vector<int32_t> devices{3, 0, 4};
    wse::SramStorage producer({argv[1], devices, 0});
    producer.bind_group_memory(0);
    producer.initialize(0);
    assert(producer.allocations().size() == 2);
    assert(producer.regions().size() == 2);
    const auto sync = producer.kernel_sync_window();
    assert(sync.base == producer.sync_region().base && sync.bytes == 4096);
    assert(producer.sync_region().runtime_base == sync.base + 4096);
    const auto source = producer.window(0);
    const auto peer = producer.window(1);
    const auto gm = producer.window(wse::GLOBAL_MEMORY);
    {
        const auto allocations = producer.allocations();
        wse::DmaDescriptor slots[wse::DmaSlotsPerCore]{};
        wse::DmaCompletionWord done[wse::DmaSlotsPerCore]{};
        wse::DmaEngine engine(0, allocations, gm, 0);
        engine.bind(slots, done, sync);
        auto port = engine.port();
        rejected([&] { port.submit(port.engine, 0, {source.base, gm.base, 1, 4, 4, 4, sync.base}); });
        auto *local = reinterpret_cast<uint32_t *>(source.base);
        auto *other = reinterpret_cast<uint32_t *>(peer.base);
        *local = 711;
        *other = 0;
        auto push = port.submit(port.engine, 0, {peer.base, source.base, 1, 4, 4, 4});
        port.wait_source(port.engine, push);
        assert(*other == 711);
        *other = 117;
        // Only the producer may read its SRAM. A peer pull is rejected before reserving a ticket.
        rejected([&] { port.submit(port.engine, 0, {source.base, peer.base, 1, 4, 4, 4}); });
        assert(*local == 711 && !port.has_tickets(port.engine, 0));
        engine.unbind();
    }
    wse::SramStorage separate({argv[1], devices, 3});
    separate.bind_group_memory(3);
    separate.initialize(3);
    assert(separate.kernel_sync_window().base != sync.base);
    assert(separate.window(0).base != source.base);
    assert(separate.window(wse::GLOBAL_MEMORY).base != gm.base);
    assert(producer.committed_bytes() == separate.committed_bytes());
}
""")
    binary = tmp_path / "sync_domain"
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
            str(source),
            str(root / "src/wse/platform/sim/host/sram_storage.cpp"),
            str(root / "src/wse/platform/sim/host/dma_engine.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    directory = tmp_path / "session"
    directory.mkdir()
    subprocess.run([str(binary), str(directory)], check=True, timeout=20)
