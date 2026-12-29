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


@pytest.mark.parametrize("grouped", [False, True])
def test_native_memory_without_global_address_capability(grouped):
    script = textwrap.dedent(
        f"""
        from array import array
        from simpler import Worker, WorkerSpec
        from simpler.task_interface import DataType
        import pytest

        grouped = {grouped!r}
        spec = (WorkerSpec(3, children=[WorkerSpec(2, device_id=0), WorkerSpec(2, device_id=65536)])
                if grouped else WorkerSpec(2, device_id=65536))
        with Worker(
            spec, platform="wsesim", runtime="host_build_graph", transport="mailbox" if grouped else "auto"
        ) as worker:
            worker.init()
            for i in range(2 if grouped else 1):
                memory = worker.device_memory(worker_id=i)
                allocations = memory.alloc_local([1], shape=(1,), dtype=DataType.UINT32)
                try:
                    addresses = (memory.get_base_addr(coreid=0), memory.get_base_addr(memory="global"), allocations[0])
                    buffer = worker.create_buffer(4)
                    try:
                        for address in addresses:
                            with pytest.raises(NotImplementedError):
                                address.global_addr
                            buffer.shm.buf[:4] = array("I", [123 + i]).tobytes()
                            worker.copy_to(address, buffer)
                            buffer.shm.buf[:4] = array("I", [0]).tobytes()
                            worker.copy_from(buffer, address)
                            assert bytes(buffer.shm.buf[:4]) == array("I", [123 + i]).tobytes()
                        with pytest.raises((ValueError, NotImplementedError)):
                            memory.get_global_addr(coreid=0)
                    finally:
                        worker.release_buffer(buffer)
                finally:
                    memory.free_local(allocations)
        """
    )
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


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


def test_tensor_byte_layout_exact_occupied_ranges(tmp_path):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    source = tmp_path / "occupied.cpp"
    source.write_text(r"""
#include "sram_access.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    alignas(64) uint16_t data[128]{};
    Tensor tensor{};
    tensor.buffer.addr = reinterpret_cast<uint64_t>(data);
    tensor.buffer.size = sizeof(data);
    tensor.dtype = DataType::UINT16;
    tensor.ndims = 3;
    for (uint32_t a = 1; a <= 4; ++a)
        for (uint32_t b = 1; b <= 4; ++b)
            for (uint32_t c = 1; c <= 4; ++c)
                for (uint32_t stride = 1; stride <= 8; ++stride) {
                    tensor.shapes[0] = a;
                    tensor.shapes[1] = b;
                    tensor.shapes[2] = c;
                    tensor.strides[0] = stride;
                    tensor.strides[1] = 9 - stride;
                    tensor.strides[2] = 2;
                    uint64_t address = 0, bytes = 0;
                    assert(wse::tensor_span(tensor, address, bytes));

                    // The independent element-by-element reference includes
                    // sparse, transposed and overlapping physical views.
                    std::vector<bool> expected(bytes);
                    for (uint32_t i = 0; i < a; ++i)
                        for (uint32_t j = 0; j < b; ++j)
                            for (uint32_t k = 0; k < c; ++k) {
                                const uint64_t offset = 2 * (i * stride + j * (9 - stride) + k * 2);
                                expected[offset] = expected[offset + 1] = true;
                            }
                    wse::TensorByteLayout layout{};
                    wse::tensor_byte_layout(tensor, layout);
                    std::vector<bool> actual(bytes);
                    wse::for_each_occupied_range(layout, [&](uint64_t offset, uint64_t width) {
                        assert(offset <= bytes && width <= bytes - offset);
                        for (uint64_t i = offset; i < offset + width; ++i) actual[i] = true;
                    });
                    assert(actual == expected);
                    for (uint64_t offset = 0; offset < bytes; ++offset) {
                        bool covered = true;
                        for (uint64_t width = 1; width <= bytes - offset; ++width) {
                            covered = covered && expected[offset + width - 1];
                            assert(wse::occupied_bytes(layout, offset, width) == covered);
                        }
                    }
                    assert(!wse::occupied_bytes(layout, bytes, 1));
                }
}
""")
    binary = tmp_path / "occupied"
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
    config["hardware"]["batcher_gm_bytes"] = 104857601
    path.write_text(json.dumps(config))
    rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0 and "batcher_gm_bytes requires devices_per_gm_domain=1" in rejected.stderr
    config["hardware"]["devices_per_gm_domain"] = 1
    path.write_text(json.dumps(config))
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    header = (tmp_path / "build/generated/hardware_defaults.h").read_text()
    assert "DEFAULT_GLOBAL_MEMORY_BYTES = 4096ULL" in header
    assert "DEFAULT_BATCHER_GM_BYTES = 104857601ULL" in header
    for invalid in (-1, 0.5, "100", 1 << 48):
        config["hardware"]["batcher_gm_bytes"] = invalid
        path.write_text(json.dumps(config))
        rejected = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0 and "batcher_gm_bytes" in rejected.stderr
    config["hardware"]["batcher_gm_bytes"] = 0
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


@pytest.mark.parametrize("global_bytes", [0, mmap.PAGESIZE + 1])
@pytest.mark.parametrize("batcher_bytes", [0, 2 * mmap.PAGESIZE + 1])
def test_layered_addresses_and_independent_batcher(tmp_path, global_bytes, batcher_bytes):
    compiler = KernelCompiler("wsesim")
    root = compiler.project_root
    page = mmap.PAGESIZE
    (tmp_path / "hardware_defaults.h").write_text(f"""
#pragma once
#include <cstdint>
namespace wse {{
constexpr unsigned DEFAULT_CORES = 2, DEFAULT_PES = 4;
constexpr uint32_t DEVICES_PER_GM_DOMAIN = 1;
constexpr uint64_t DEFAULT_KERNEL_SYNC_BYTES = {page}, DEFAULT_CALENDAR_SYNC_BYTES = {page};
constexpr uint64_t DEFAULT_GLOBAL_MEMORY_BYTES = {global_bytes}, DEFAULT_BATCHER_GM_BYTES = {batcher_bytes};
constexpr uint64_t DEFAULT_CAPACITIES[] = {{{4 * page}, {5 * page}}}, DEFAULT_RESERVES[] = {{{page}, {2 * page}}};
}}
""")
    source = tmp_path / "batcher.cpp"
    source.write_text(r"""
#include "sram_storage.h"
#include "wse/global_address.h"
#include "hardware_defaults.h"
#include <cassert>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

template <class F> void refused(F fn) {
    bool failed = false;
    try { fn(); } catch (const std::exception &) { failed = true; }
    assert(failed);
}
int main(int argc, char **argv) {
    assert(argc == 2);
    const auto page = uint64_t(sysconf(_SC_PAGESIZE));
    const auto directory = std::filesystem::path(argv[1]);
    const auto gm_bytes = wse::DEFAULT_GLOBAL_MEMORY_BYTES;
    const auto gm_stride = (gm_bytes + page - 1) / page * page;
    const auto batcher = wse::DEFAULT_BATCHER_GM_BYTES;
    const std::vector<int32_t> devices{65535, 42, 0};
    using Role = wse::SramStorage::DeviceGroup::Role;
    wse::SramStorage a({argv[1], devices, 0, Role::Owner}), b({argv[1], devices, 42, Role::Owner}),
        c({argv[1], devices, 65535, Role::Owner});
    refused([&] { a.logical_window(0); });
    a.bind_group_memory(0);
    a.initialize(0);
    if (batcher) refused([&] { a.prepare_peer_batchers(); });
    b.bind_group_memory(42);
    b.initialize(42);
    c.bind_group_memory(65535);
    c.initialize(65535);
    for (auto *storage : {&a, &b, &c}) {
        const auto gm = storage->window(wse::GLOBAL_MEMORY);
        const auto lgm = storage->logical_window(wse::GLOBAL_MEMORY);
        assert(lgm.bytes == gm.bytes && lgm.base == (gm.bytes ? page : 0));
        const auto l0 = storage->logical_window(0);
        const auto l1 = storage->logical_window(1);
        const auto n0 = storage->window(0);
        const auto n1 = storage->window(1);
        assert(l0.base == page + gm_stride && l1.base == l0.base + 4 * page);
        assert(l0.bytes == 3 * page && l1.bytes == 3 * page);
        assert(n1.base == n0.base + 4 * page && n0.bytes == l0.bytes && n1.bytes == l1.bytes);
        assert(storage->sync_region().base == n0.base + 9 * page);
        const auto bn = storage->batcher_window();
        const auto bl = storage->batcher_logical_window();
        assert(bn.bytes == batcher && bl.bytes == batcher);
        assert(bl.base == (batcher ? page + gm_stride + 11 * page : 0));
        assert(storage->committed_bytes() == gm_bytes + 11 * page + batcher);
        assert(storage->global_memory_windows().size() == 1 && storage->allocations().size() == 2);
        refused([&] { storage->logical_window(-2); });
        refused([&] { storage->logical_window(2); });
        if (batcher) {
            assert(bn.base && bn.base != gm.base && bn.base != n0.base && bn.base != n1.base);
            refused([&] { storage->check_application(bn.base, 1); });
            refused([&] { storage->check_application(bn.base + batcher - 1, 1, true); });
        }
    }
    // An attachment can access existing ordinary memory without acquiring Batcher ownership.
    const auto local = a.window(0);
    *reinterpret_cast<uint8_t *>(local.base) = 97;
    wse::SramStorage attachment({argv[1], devices, 0});
    attachment.bind_group_memory(0);
    attachment.initialize(0);
    assert(attachment.window(0).base == local.base);
    assert(*reinterpret_cast<uint8_t *>(attachment.window(0).base) == 97);
    assert(!attachment.batcher_window().bytes && !attachment.batcher_logical_window().bytes);
    assert(attachment.committed_bytes() + batcher == a.committed_bytes());
    attachment.prepare_peer_batchers();
    refused([&] { attachment.peer_batcher_window(42); });
    if (batcher) {
        wse::SramStorage duplicate({argv[1], devices, 0, Role::Owner});
        duplicate.bind_group_memory(0);
        refused([&] { duplicate.initialize(0); });
        assert(a.batcher_window().bytes == batcher);
    }

    // Device IDs outside the logical address format remain valid native contexts.
    wse::SramStorage standalone_high;
    standalone_high.initialize(65536);
    standalone_high.check_application(standalone_high.window(0).base, 1, true);
    assert(!standalone_high.logical_window(0).bytes && !standalone_high.batcher_window().bytes);
    const auto mixed_dir = directory / "mixed";
    std::filesystem::create_directory(mixed_dir);
    const std::vector<int32_t> mixed{42, 65536};
    wse::SramStorage low({mixed_dir.string(), mixed, 42, Role::Owner}),
        high({mixed_dir.string(), mixed, 65536, Role::Owner});
    for (const auto [storage, device] : {std::make_pair(&low, 42), std::make_pair(&high, 65536)}) {
        storage->bind_group_memory(device);
        storage->initialize(device);
        storage->check_application(storage->window(0).base, 1, true);
        assert(!storage->logical_window(0).bytes && !storage->batcher_window().bytes);
        storage->prepare_peer_batchers();
    }
    assert(!std::filesystem::exists(mixed_dir / "batcher-space"));

    for (const auto device : {0u, 42u, 32768u, 65535u}) {
        const auto logical = a.logical_window(1).base;
        const auto addr = wse::global_address(device, logical);
        assert(wse::global_device(addr) == device);
        assert(wse::global_l2_address(addr) == logical);
        assert(wse::checked_add_global_offset(addr, 127) == addr + 127);
        refused([&] { wse::checked_add_global_offset(addr, wse::L2AddressMask); });
    }
    refused([&] { wse::global_address(65536, 1); });
    refused([&] { wse::global_address(0, 0); });
    refused([&] { wse::global_address(0, wse::L2AddressMask + 1); });
    if (!batcher) {
        assert(!std::filesystem::exists(directory / "batcher-space"));
        a.prepare_peer_batchers();
        refused([&] { a.peer_batcher_window(42); });
        return 0;
    }

    const auto backed = directory / "batcher-42";
    const auto saved = directory / "batcher-42.saved";
    assert(std::filesystem::file_size(backed) == (batcher + page - 1) / page * page);
    const auto bytes = a.committed_bytes();
    const auto bn = b.batcher_window();
    const auto cn = c.batcher_window();
    *reinterpret_cast<uint8_t *>(bn.base + batcher - 1) = 11;
    *reinterpret_cast<uint8_t *>(cn.base + batcher - 1) = 22;
    // A valid-size replacement and a replaced agreement both fail identity validation.
    std::filesystem::rename(backed, saved);
    std::filesystem::copy_file(saved, backed);
    refused([&] { a.prepare_peer_batchers(); });
    std::filesystem::remove(backed);
    std::filesystem::rename(saved, backed);
    const auto agreement = directory / "batcher-space";
    const auto original = directory / "batcher-space.saved";
    std::filesystem::rename(agreement, original);
    std::filesystem::copy_file(original, agreement);
    refused([&] { a.prepare_peer_batchers(); });
    std::filesystem::remove(agreement);
    std::filesystem::rename(original, agreement);
    a.prepare_peer_batchers();
    b.prepare_peer_batchers();
    c.prepare_peer_batchers();
    const auto pb = a.peer_batcher_window(42);
    const auto pc = a.peer_batcher_window(65535);
    assert(pb.bytes == batcher && pc.bytes == batcher);
    assert(pb.base != bn.base && pc.base != cn.base && pb.base != pc.base);
    assert(*reinterpret_cast<uint8_t *>(pb.base + batcher - 1) == 11);
    assert(*reinterpret_cast<uint8_t *>(pc.base + batcher - 1) == 22);
    *reinterpret_cast<uint8_t *>(pb.base + batcher - 1) = 71;
    assert(*reinterpret_cast<uint8_t *>(bn.base + batcher - 1) == 71);
    assert(*reinterpret_cast<uint8_t *>(cn.base + batcher - 1) == 22);
    assert(a.committed_bytes() == bytes);
    assert(a.global_memory_windows().size() == 1 && a.allocations().size() == 2);
    refused([&] { a.peer_batcher_window(0); });
    refused([&] { a.peer_batcher_window(7); });
    refused([&] { a.check_application(pb.base, 1); });
    refused([&] { a.check_application(pb.base, 1, true); });
    a.prepare_peer_batchers();
    assert(a.peer_batcher_window(42).base == pb.base);
    const auto an = a.batcher_window();
    a.clear();
    assert(!a.committed_bytes());
    refused([&] { a.peer_batcher_window(42); });
    a.initialize(0);
    a.prepare_peer_batchers();
    assert(a.batcher_window().base == an.base && a.committed_bytes() == bytes);
    assert(a.peer_batcher_window(42).base == pb.base);

    wse::SramStorage standalone;
    standalone.initialize(8);
    assert(standalone.logical_window(0).base == a.logical_window(0).base);
    assert(standalone.batcher_window().bytes == batcher);
    standalone.prepare_peer_batchers();
    refused([&] { standalone.peer_batcher_window(42); });
    standalone.clear();
    assert(!standalone.committed_bytes());
}
""")
    binary = tmp_path / "batcher"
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
    directory = tmp_path / "batcher_session"
    directory.mkdir()
    subprocess.run([str(binary), str(directory)], check=True, timeout=30)
