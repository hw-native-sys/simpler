# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared application synchronization and private runtime pages in native contexts."""

import subprocess

from simpler_setup.kernel_compiler import KernelCompiler


def test_same_domain_kernel_sync_is_shared_but_calendar_is_private(tmp_path):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    (tmp_path / "hardware_defaults.h").write_text("""
#pragma once
#include <cstdint>
namespace wse {
constexpr unsigned DEFAULT_CORES = 2, DEFAULT_PES = 4;
constexpr uint32_t DEVICES_PER_GM_DOMAIN = 4;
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
#include <csignal>
#include <filesystem>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

template <class F> void rejected(F call) {
    bool caught = false;
    try { call(); } catch (const std::exception &) { caught = true; }
    assert(caught);
}
void inaccessible(uint64_t address) {
    const auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
        rlimit limit{0, 0};
        assert(setrlimit(RLIMIT_CORE, &limit) == 0);
        const auto value = *reinterpret_cast<volatile uint64_t *>(address);
        (void)value;
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV);
}
int main(int argc, char **argv) {
    assert(argc == 2);
    const std::vector<int32_t> devices{3, 0, 4};
    wse::SramStorage producer({argv[1], devices, 0});
    producer.bind_group_memory(0);
    producer.initialize(0);
    const auto windows = producer.kernel_sync_windows();
    assert(windows.size() == 2);
    for (const auto &window : windows) {
        assert(window.device_id == 0 || window.device_id == 3);
        assert(window.window.base == producer.kernel_sync_window(window.device_id).base);
        assert(window.window.bytes == 4096);
    }
    for (uint32_t missing : {1u, 2u}) {
        rejected([&] { producer.window(0, missing); });
        rejected([&] { producer.kernel_sync_window(missing); });
        inaccessible(producer.window(0).base + missing * (8192 + 12288));
        inaccessible(producer.kernel_sync_window(0).base + missing * 8192);
    }
    assert(producer.allocations().size() == 4);
    assert(producer.regions().size() == 4);
    for (const auto &allocation : producer.allocations())
        assert(allocation.device_id == 0 || allocation.device_id == 3);
    const auto sync = producer.kernel_sync_window(0);
    assert(sync.base == producer.sync_region().base && sync.bytes == 4096);
    auto *ready = reinterpret_cast<uint64_t *>(sync.base + 64);
    const auto source = producer.window(0);
    const auto gm = producer.window(wse::GLOBAL_MEMORY);
    {
        const auto allocations = producer.allocations();
        wse::DmaDescriptor slots[wse::DmaSlotsPerCore]{};
        wse::DmaCompletionWord done[wse::DmaSlotsPerCore]{};
        wse::DmaEngine engine(0, allocations, gm, 4);
        engine.bind(slots, done, sync);
        auto port = engine.port();
        rejected([&] { port.submit(port.engine, 0, {source.base, gm.base, 1, 4, 4, 4, sync.base}); });
        // Mapped application windows in this domain support DMA both ways.
        for (const auto &peer : allocations) {
            if (peer.device_id != 3) continue;
            auto *local = reinterpret_cast<uint32_t *>(source.base);
            auto *remote = reinterpret_cast<uint32_t *>(peer.base);
            *local = 711;
            *remote = 0;
            auto push = port.submit(port.engine, 0, {peer.base, source.base, 1, 4, 4, 4});
            port.wait_source(port.engine, push);
            assert(*remote == 711);
            *remote = 117;
            auto pull = port.submit(port.engine, 0, {source.base, peer.base, 1, 4, 4, 4});
            port.wait_source(port.engine, pull);
            assert(*local == 117);
        }
        for (uint32_t missing : {1u, 2u}) {
            const auto hole = source.base + missing * (8192 + 12288);
            rejected([&] { producer.check_application(hole, 4, false); });
            rejected([&] { port.submit(port.engine, 0, {source.base, hole, 1, 4, 4, 4}); });
        }
        engine.unbind();
    }
    *reinterpret_cast<uint64_t *>(source.base) = 711;
    *reinterpret_cast<uint64_t *>(gm.base) = 117;
    assert(*ready == 0);
    __atomic_store_n(ready, uint64_t{17}, __ATOMIC_RELEASE);
    const auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
        wse::SramStorage consumer({argv[1], devices, 3});
        consumer.bind_group_memory(3);
        consumer.initialize(3);
        const auto peer = consumer.kernel_sync_window(0);
        const auto own = consumer.kernel_sync_window(3);
        assert(peer.base == sync.base && own.base != peer.base);
        assert(own.base == consumer.sync_region().base);
        assert(consumer.window(0, 0).base == source.base);
        assert(*reinterpret_cast<uint64_t *>(source.base) == 711);
        assert(consumer.window(wse::GLOBAL_MEMORY).base == gm.base);
        assert(*reinterpret_cast<uint64_t *>(gm.base) == 117);
        assert(producer.committed_bytes() == consumer.committed_bytes() + gm.bytes);
        assert(__atomic_load_n(reinterpret_cast<uint64_t *>(peer.base + 64), __ATOMIC_ACQUIRE) == 17);
        *reinterpret_cast<uint64_t *>(consumer.sync_region().runtime_base) = 919;
        inaccessible(peer.base + peer.bytes);
        const auto remote = consumer.window(0, 0);
        inaccessible(remote.base + remote.bytes);
        rejected([&] { consumer.kernel_sync_window(4); });
        rejected([&] { consumer.kernel_sync_window(-2); });
        __atomic_store_n(reinterpret_cast<uint64_t *>(peer.base + 64), uint64_t{31}, __ATOMIC_RELEASE);
        consumer.clear();
        consumer.initialize(3);
        assert(__atomic_load_n(reinterpret_cast<uint64_t *>(peer.base + 64), __ATOMIC_ACQUIRE) == 31);
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(__atomic_load_n(ready, __ATOMIC_ACQUIRE) == 31);
    wse::SramStorage later({argv[1], devices, 0});
    later.bind_group_memory(0);
    later.initialize(0);
    assert(later.kernel_sync_window(0).base == sync.base);
    assert(*reinterpret_cast<uint64_t *>(sync.base + 64) == 31);
    wse::SramStorage foreign({argv[1], devices, 4});
    foreign.bind_group_memory(4);
    foreign.initialize(4);
    rejected([&] { foreign.kernel_sync_window(0); });
    assert(foreign.kernel_sync_window(4).bytes == 4096);
    assert(foreign.kernel_sync_windows().size() == 1);
    assert(foreign.kernel_sync_windows().front().device_id == 4);
    assert(foreign.window(wse::GLOBAL_MEMORY).base != gm.base);
    assert(*reinterpret_cast<uint64_t *>(foreign.window(wse::GLOBAL_MEMORY).base) == 0);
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
