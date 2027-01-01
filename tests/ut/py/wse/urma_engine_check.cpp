/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include "group_service.h"
#include "sram_storage.h"
#include "urma_engine.h"
#include "urma_transport.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <filesystem>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace wse;
const std::vector<int32_t> devices{3, 7};

struct Device {
    GroupService service;
    std::unique_ptr<GroupRun> group;
    SramStorage storage;
    std::array<DmaDescriptor, DmaSlotsPerCore> descriptors;
    std::array<DmaCompletionWord, DmaSlotsPerCore> completions;
    UrmaEngine::DmaEngines dma;
    UrmaEngine engine;
    UrmaPort port;
    uint64_t gm, sram, win;

    Device(const std::string &path, uint32_t rank, uint64_t offset, uint64_t bytes) :
        service(path, devices, 1, devices[rank]),
        storage({path, devices, devices[rank]}) {
        const auto id = devices[rank];
        storage.bind_group_memory(id);
        storage.initialize(id);
        gm = storage.window(GLOBAL_MEMORY).base;
        sram = storage.window(0).base;
        win = storage.window(BATCHER_GM).base + offset;
        dma.push_back(std::make_unique<DmaEngine>(0, storage.allocations(), storage.window(GLOBAL_MEMORY), id));
        dma.front()->bind(descriptors.data(), completions.data(), storage.kernel_sync_window());

        NativeRunDescriptor native{};
        native.run_id = 1;
        native.provenance.owner_instance_id[0] = 1;
        native.provenance.task_slot = 1;
        native.provenance.group_index = rank;
        native.provenance.group_size = devices.size();
        group = service.begin_submission(native, false, UrmaTransport::storage_bytes(devices.size()));
        engine.bind(*group, id, {win, bytes}, storage, dma);
        port = engine.port();
        group->prepared();
    }

    void start() {
        group->await_ready();
        engine.start([] {});
    }

    UrmaEvent submit(uint32_t pe, const detail::UrmaRequest &request) { return port.submit(port.engine, pe, request); }
    void wait(uint32_t pe, UrmaEvent event) { port.wait_source(port.engine, pe, event); }
};

void check_windows(Device &a, Device &b) {
    // The second row extends one byte beyond the smaller window, but fits in both Batcher mappings.
    for (auto *device : {&a, &b}) {
        const auto peer = device == &a ? 1u : 0u;
        try {
            device->submit(0, {device->win + 1, device->gm, 2, 96, 96, 160, peer, UrmaOperation::Write});
            assert(false);
        } catch (const std::out_of_range &) {}
        assert(!device->port.has_tickets(device->port.engine, 0));
    }
    // Only the remote operand must be mirrored inside the local window.
    try {
        a.submit(0, {a.win + 8, a.win - 8, 1, 8, 0, 0, 1, UrmaOperation::Read});
        assert(false);
    } catch (const std::out_of_range &) {}
    assert(!a.port.has_tickets(a.port.engine, 0));
}

void check_ordering(Device &a, Device &b) {
    constexpr uint64_t width = 96, src_stride = 128, dst_stride = 160, tail = dst_stride + width - 1;
    auto *source = reinterpret_cast<uint8_t *>(a.gm);
    auto *target = reinterpret_cast<uint8_t *>(b.win);
    auto *readback = reinterpret_cast<uint8_t *>(a.sram);
    std::fill_n(source, width, 11);
    std::fill_n(source + src_stride, width, 22);
    source[width] = 73;
    std::fill_n(readback, tail + 1, 0xcc);
    std::fill_n(target, tail + 1, 0xcc);

    const auto first = a.submit(0, {a.win, a.gm, 2, width, src_stride, dst_stride, 1, UrmaOperation::Write});
    const auto overwrite = a.submit(0, {a.win + tail, a.gm + width, 1, 1, 0, 0, 1, UrmaOperation::Write});
    const auto read = a.submit(1, {a.sram, a.win, 2, width, dst_stride, dst_stride, 1, UrmaOperation::Read});
    const auto echo = a.submit(1, {a.win, a.sram + tail, 1, 1, 0, 0, 1, UrmaOperation::Write});
    a.wait(1, echo);

    // The Read sees the overwrite. The final Write consumes the Read result from another row.
    std::array<uint8_t, tail + 1> expected;
    expected.fill(0xcc);
    std::fill_n(expected.begin(), width, 11);
    std::fill_n(expected.begin() + dst_stride, width, 22);
    expected.back() = 73;
    assert(std::equal(expected.begin(), expected.end(), readback));
    expected.front() = 73;
    assert(std::equal(expected.begin(), expected.end(), target));

    assert(a.port.test(a.port.engine, 0, first) && a.port.test(a.port.engine, 0, overwrite));
    assert(a.port.test(a.port.engine, 1, read));
    a.wait(0, first);
    assert(a.port.has_tickets(a.port.engine, 0));
    const auto reused = a.submit(0, {a.gm, a.win, 1, 1, 0, 0, 1, UrmaOperation::Read});
    assert(reused.slot == first.slot && reused.id != first.id);
    a.wait(0, reused);
    assert(source[0] == 73);
    a.wait(0, overwrite);
    a.wait(1, read);
    for (uint32_t pe : {0, 1})
        assert(!a.port.has_tickets(a.port.engine, pe));
}
}  // namespace

int main(int argc, char **argv) {
    assert(argc == 2);
    std::filesystem::create_directories(argv[1]);
    Device a(argv[1], 0, 128, 512), b(argv[1], 1, 1024, 256);
    a.start();
    b.start();
    check_windows(a, b);
    check_ordering(a, b);
    auto other = std::async(std::launch::async, &wse::UrmaEngine::finish, &b.engine);
    const bool finished = a.engine.finish();
    assert(other.get() && finished);
    for (auto *device : {&a, &b}) {
        device->engine.unbind();
        device->dma.front()->unbind();
    }
}
