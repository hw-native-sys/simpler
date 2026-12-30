# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed memory configuration, window ownership and access boundaries."""

import json
import mmap
import subprocess
import sys
import textwrap

import pytest

from simpler_setup.kernel_compiler import KernelCompiler


def test_fixed_window_reply_leaves_no_child_cleanup():
    script = textwrap.dedent(
        """
        import os
        from pathlib import Path
        from simpler import Worker, WorkerSpec

        with Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]),
                    platform="wsesim", runtime="host_build_graph", transport="mailbox") as worker:
            worker.init()
            memory = worker.device_memory(worker_id=0)
            window = memory.get_base_addr(memory="global")
            assert window.base and window.nbytes > 0
            assert not list(Path("/dev/shm").glob(f"simpler-cb-{os.getpid()}-*"))
        """
    )
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "resource_tracker" not in result.stderr, result.stderr


def test_sram_tensor_span_rejects_overflow(tmp_path):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    source = tmp_path / "span.cpp"
    source.write_text(r"""
#include "sram_access.h"
#include <cassert>
int main() {
    alignas(64) uint64_t data[16]{};
    Tensor tensor{};
    tensor.buffer.addr = reinterpret_cast<uint64_t>(data);
    tensor.buffer.size = sizeof(data);
    tensor.dtype = DataType::UINT64;
    tensor.ndims = 1;
    tensor.shapes[0] = 3;
    tensor.strides[0] = 2;
    tensor.start_offset = 1;
    uint64_t address = 0, bytes = 0;
    assert(wse::tensor_span(tensor, address, bytes));
    assert(address == reinterpret_cast<uint64_t>(data + 1));
    assert(bytes == 5 * sizeof(uint64_t));
    wse::TensorByteLayout layout{};
    wse::tensor_byte_layout(tensor, layout);
    assert(wse::valid_tensor_byte_layout(layout, bytes));
    assert(wse::occupied_bytes(layout, 2 * sizeof(uint64_t), sizeof(uint64_t)));
    assert(!wse::occupied_bytes(layout, sizeof(uint64_t), sizeof(uint64_t)));
    tensor.start_offset = 0;
    tensor.shapes[0] = 65537;
    tensor.strides[0] = 65536;
    assert(!wse::tensor_span(tensor, address, bytes));
    tensor.ndims = 2;
    tensor.shapes[0] = tensor.shapes[1] = UINT32_MAX;
    tensor.strides[0] = tensor.strides[1] = UINT32_MAX;
    assert(!wse::tensor_span(tensor, address, bytes));
    tensor.ndims = 1;
    tensor.shapes[0] = 2;
    tensor.strides[0] = 1;
    tensor.start_offset = UINT64_MAX;
    assert(!wse::tensor_span(tensor, address, bytes));
}
""")
    binary = tmp_path / "span"
    includes = [
        "src/common",
        "src/common/host_build_graph",
        "src/common/task_interface",
        "src/wse/platform/include",
        "src/wse/runtime/host_build_graph/runtime",
    ]
    subprocess.run(
        [compiler.gxx15.cxx_path, "-std=c++17", "-O2"]
        + ["-I" + str(root / path) for path in includes]
        + [str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=20)


@pytest.mark.parametrize("global_bytes", [0, mmap.PAGESIZE + 1])
def test_sram_native_contracts(tmp_path, global_bytes):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    cores = 40
    # Each shared region must start on a host page, including on 16 KiB systems.
    capacities = ",".join(str(v * mmap.PAGESIZE) for v in [4, 8] + [4] * 38)
    reserves = ",".join(str(v * mmap.PAGESIZE) for v in [1, 2] + [1] * 38)
    (tmp_path / "hardware_defaults.h").write_text(
        "#pragma once\n#include <cstdint>\nnamespace wse {\n"
        f"constexpr unsigned DEFAULT_CORES = {cores};\n"
        "constexpr unsigned DEFAULT_PES = 4;\n"
        "constexpr uint32_t DEVICES_PER_GM_DOMAIN = 3;\n"
        f"constexpr uint64_t DEFAULT_KERNEL_SYNC_BYTES = {mmap.PAGESIZE};\n"
        f"constexpr uint64_t DEFAULT_CALENDAR_SYNC_BYTES = {mmap.PAGESIZE};\n"
        f"constexpr uint64_t DEFAULT_GLOBAL_MEMORY_BYTES = {global_bytes}ULL, DEFAULT_BATCHER_GM_BYTES = 0;\n"
        f"constexpr uint64_t DEFAULT_CAPACITIES[] = {{{capacities}}};\n"
        f"constexpr uint64_t DEFAULT_RESERVES[] = {{{reserves}}};\n}}\n"
    )
    source = tmp_path / "contract.cpp"
    source.write_text(r"""
#include "sram_storage.h"
#include "hardware_defaults.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <stdexcept>
#include <limits>
template <class F> void rejected(F f) {
 bool caught=false; try { f(); } catch(const std::exception &) { caught=true; } assert(caught);
}
void check_group_memory(const char *directory) {
    // The test chip puts devices 3 and 4 in domain 1. The default four-wide chip splits them.
    const std::vector<int32_t> devices{4, 21, 3};
    wse::SramStorage reader({directory, devices, 4});
    wse::SramStorage writer({directory, devices, 3});
    wse::SramStorage separate({directory, devices, 21});
    rejected([&] { reader.bind_group_memory(3); });
    rejected([&] { wse::SramStorage({directory, {2, 3}, 4}).bind_group_memory(4); });
    rejected([&] { wse::SramStorage({directory, {4, 4}, 4}).bind_group_memory(4); });
    reader.bind_group_memory(4);
    reader.initialize(4);
    writer.bind_group_memory(3);
    writer.initialize(3);
    separate.bind_group_memory(21);
    separate.initialize(21);

    const auto shared = reader.global_memory_backing();
    assert(shared.domain_id == 1 && !shared.charge_capacity);
    const auto owner = writer.global_memory_backing();
    assert(owner.domain_id == 1 && owner.charge_capacity && owner.file_inode == shared.file_inode);
    const auto other = separate.global_memory_backing();
    assert(other.domain_id == 7 && other.charge_capacity && other.file_inode == shared.file_inode);
    const auto windows = reader.global_memory_windows();
    assert(windows.size() == 1 && windows[0].domain_id == 1 && windows[0].mapping_id == 0);
    assert(windows[0].file_offset == 0 && windows[0].window.base == reader.window(wse::GLOBAL_MEMORY).base);
    const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const auto stride = (wse::DEFAULT_GLOBAL_MEMORY_BYTES + page - 1) / page * page;
    assert(separate.global_memory_windows().size() == 1);
    assert(separate.global_memory_windows()[0].file_offset == stride);
    assert(separate.global_memory_windows()[0].window.base == separate.window(wse::GLOBAL_MEMORY).base);
    const auto charged = reader.committed_bytes();
    assert(writer.committed_bytes() == charged + wse::DEFAULT_GLOBAL_MEMORY_BYTES);

    const auto writer_window = writer.window(wse::GLOBAL_MEMORY);
    if (writer_window.bytes) {
        std::memcpy(reinterpret_cast<void *>(writer_window.base), "KV17", 4);
        assert(std::memcmp(reinterpret_cast<void *>(reader.window(wse::GLOBAL_MEMORY).base), "KV17", 4) == 0);
        const auto peer = reinterpret_cast<void *>(separate.window(wse::GLOBAL_MEMORY).base);
        assert(std::memcmp(peer, "KV17", 4) != 0);
        std::memcpy(peer, "PEER", 4);
        assert(std::memcmp(reinterpret_cast<void *>(separate.window(wse::GLOBAL_MEMORY).base), "PEER", 4) == 0);
        rejected([&] { reader.check_application(separate.window(wse::GLOBAL_MEMORY).base, 1); });
        const auto granted = reader.import_gm(17, 21, 0, page);
        reader.check_application(granted.base, page);
        rejected([&] { reader.check_application(granted.base, 1, true); });
        assert(std::memcmp(reinterpret_cast<void *>(granted.base), "PEER", 4) == 0);
        reader.unmap_gm(17);
        assert(reader.global_memory_windows().size() == 1);
        rejected([&] { reader.check_application(granted.base, 1); });
        reader.check_application(windows[0].window.base, wse::DEFAULT_GLOBAL_MEMORY_BYTES);
        rejected([&] { reader.check_application(windows[0].window.base + windows[0].window.bytes - 1, 2); });
    }
    const auto file = std::filesystem::path(directory) / "gm";
    assert(std::filesystem::file_size(file) == 2 * stride);
    std::filesystem::resize_file(file, 2 * stride + 1);
    rejected([&] { wse::SramStorage({directory, devices, 4}).bind_group_memory(4); });
    std::filesystem::remove_all(directory);
    reader.clear();
    assert(reader.global_memory_windows().empty());
    reader.bind_group_memory(4);
    reader.initialize(4);
    assert(reader.global_memory_backing().file_inode == shared.file_inode);
    assert(reader.committed_bytes() == charged);
    if (writer_window.bytes) {
        const auto base = reader.window(wse::GLOBAL_MEMORY).base;
        assert(std::memcmp(reinterpret_cast<void *>(base), "KV17", 4) == 0);
        assert(reader.global_memory_windows().size() == 1);
        rejected([&] { reader.import_gm(18, 21, 0, page); });
        assert(reader.global_memory_windows().size() == 1);
        const auto peer = separate.window(wse::GLOBAL_MEMORY).base;
        assert(std::memcmp(reinterpret_cast<void *>(peer), "PEER", 4) == 0);
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    check_group_memory(argv[1]);
    wse::SramStorage storage;
    assert(storage.core_count()==40 && storage.committed_bytes()==0);
    storage.initialize(6);
    assert(storage.global_memory_backing().domain_id==2);
    const auto regions=storage.regions();
    assert(regions.size()==40);
    const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    assert(regions[1].base==regions[0].base+4*page);
    assert(regions[2].base==regions[1].base+8*page);
    assert(regions[0].runtime_base==regions[0].base+3*page);
    assert(regions[1].runtime_base==regions[1].base+6*page);
    assert(storage.committed_bytes()==41*4*page+wse::DEFAULT_GLOBAL_MEMORY_BYTES+2*page);
    const auto local=storage.window(0);
    assert(local.base==regions[0].base && local.bytes==3*page);
    storage.check_application(local.base+local.bytes-1,1);
    rejected([&]{storage.check_application(local.base+local.bytes-1,2);});
    rejected([&]{storage.check_application(regions[0].runtime_base,1);});
    const auto chip=storage.sync_region();
    assert(chip.capacity==2*page && chip.runtime_base==chip.base+page && chip.reserve==page);
    rejected([&]{storage.window(-2);});
    rejected([&]{storage.check_application(chip.base,1);});
    rejected([&]{storage.check_application(chip.runtime_base,1);});
    const auto global=storage.window(wse::GLOBAL_MEMORY);
    assert(global.bytes==wse::DEFAULT_GLOBAL_MEMORY_BYTES);
    if (global.bytes) {
        assert(global.base);
        storage.check_application(global.base+global.bytes-1,1);
        rejected([&]{storage.check_application(global.base+global.bytes-1,2);});
    } else {
        assert(!global.base);
    }
    auto *data=reinterpret_cast<unsigned char *>(local.base);
    std::memset(data,37,3*page);
    std::memset(reinterpret_cast<void *>(regions[1].base),19,6*page);
    storage.initialize(6);
    assert(storage.window(0).base==local.base && data[0]==37);
    auto allocations=storage.allocations();
    assert(allocations.size()==40 && allocations[1].owner==1 && allocations[1].bytes==6*page);
    storage.set_runtime_used(std::vector<uint64_t>(40,2048));
    rejected([&]{storage.set_runtime_used({257,0});});
    auto excess=std::vector<uint64_t>(40,2048);excess[0]=page+1;
    rejected([&]{storage.set_runtime_used(excess);});
    assert(storage.info(0)[6]==2048);
    storage.reset_runtime_used();assert(storage.info(0)[6]==0);
    wse::SramStorage other;other.initialize(0);
    assert(other.window(0).base!=local.base);
    storage.clear();
    assert(storage.committed_bytes()==0 && storage.regions().empty() && storage.allocations().empty());

}
""")
    binary = tmp_path / "contract"
    host_cxx = ["clang++", "-Wno-c++11-narrowing"] if sys.platform == "darwin" else [compiler.gxx15.cxx_path]
    subprocess.run(
        [
            *host_cxx,
            "-std=c++17",
            "-O2",
            "-pthread",
            "-I" + str(tmp_path),
            "-I" + str(root / "src/wse/platform/include"),
            "-I" + str(root / "src/wse/platform/sim/host"),
            "-I" + str(root / "src/common/platform/include"),
            str(source),
            str(root / "src/wse/platform/sim/host/sram_storage.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    group = tmp_path / "worker"
    group.mkdir()
    subprocess.run([str(binary), str(group)], check=True, timeout=20)


def test_sram_default_config_generation(tmp_path):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    platform = tmp_path / "platform"
    source = platform / "sim/host"
    source.mkdir(parents=True)
    (platform / "config").mkdir()
    (platform / "include/common").mkdir(parents=True)
    (platform / "include/common/hardware_spec.h").write_bytes(
        (root / "src/wse/platform/include/common/hardware_spec.h").read_bytes()
    )
    (source / "dummy.cpp").write_text("int dummy;\n")
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.19)\nproject(defaults CXX)\n"
        "add_library(probe STATIC dummy.cpp)\n"
        f'include("{root / "src/wse/platform/sim/host/hardware_defaults.cmake"}")\n'
        "simpler_configure_wse_hardware(probe)\n"
    )
    config = {
        "hardware": {
            "core_count": 40,
            "pe_per_core": 4,
            "devices_per_gm_domain": 3,
            "sram_bytes_per_core": [4096, 8192] + [4096] * 38,
            "kernel_sync_sram_bytes": 96,
            "calendar_sync_sram_bytes": 32,
        },
        "runtime": {"sram_reserve_bytes_per_core": 1024},
    }
    path = platform / "config/default_simulation.json"
    path.write_text(json.dumps(config))
    command = ["cmake", "-S", str(source), "-B", str(tmp_path / "build")]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    header = (tmp_path / "build/generated/hardware_defaults.h").read_text()
    assert "4096ULL,8192ULL," in header and "1024ULL,1024ULL," in header
    assert "DEFAULT_GLOBAL_MEMORY_BYTES = 0ULL" in header
    assert "DEFAULT_BATCHER_GM_BYTES = 0ULL" in header
    assert "DEVICES_PER_GM_DOMAIN = 3" in header
    assert "DEFAULT_NOTIFY_COUNTERS[] = {4096ULL,4096ULL," in header
    config["hardware"]["notify_counters_per_core"] = [0, 1, 8] + [4096] * 37
    config["hardware"]["global_memory_bytes"] = 4096
    config["hardware"]["batcher_gm_bytes"] = 8192
    config["hardware"]["devices_per_gm_domain"] = 1
    path.write_text(json.dumps(config))
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    header = (tmp_path / "build/generated/hardware_defaults.h").read_text()
    assert "DEFAULT_GLOBAL_MEMORY_BYTES = 4096ULL" in header
    assert "DEFAULT_BATCHER_GM_BYTES = 8192ULL" in header
    del config["hardware"]["batcher_gm_bytes"]
    config["hardware"]["devices_per_gm_domain"] = 3
    assert "DEFAULT_KERNEL_SYNC_BYTES = 96ULL" in header
    assert "DEFAULT_CALENDAR_SYNC_BYTES = 32ULL" in header
    assert "DEFAULT_NOTIFY_COUNTERS[] = {0ULL,1ULL,8ULL,4096ULL," in header
    for invalid in (4097, -1, [1] * 39, [1] * 39 + [4097]):
        config["hardware"]["notify_counters_per_core"] = invalid
        path.write_text(json.dumps(config))
        rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0 and "notify_counters_per_core" in rejected.stderr
    config["hardware"]["notify_counters_per_core"] = 2
    for key in ("devices_per_gm_domain", "kernel_sync_sram_bytes", "calendar_sync_sram_bytes"):
        size = config["hardware"].pop(key)
        path.write_text(json.dumps(config))
        rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0 and f"Missing WSE hardware.{key}" in rejected.stderr
        config["hardware"][key] = size
    config["hardware"]["devices_per_gm_domain"] = 0
    path.write_text(json.dumps(config))
    rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0 and "devices_per_gm_domain" in rejected.stderr
    config["hardware"]["devices_per_gm_domain"] = 3
    config["hardware"]["unknown"] = 1
    path.write_text(json.dumps(config))
    rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0 and "Unknown WSE hardware field" in rejected.stderr
    del config["hardware"]["unknown"]
    config["hardware"]["sram_bytes_per_core"] = [4096]
    path.write_text(json.dumps(config))
    rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0 and "array must match core_count" in rejected.stderr

    config["hardware"].update(core_count=145, sram_bytes_per_core=4096)
    path.write_text(json.dumps(config))
    rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0 and "core_count exceeds compiled capability" in rejected.stderr
