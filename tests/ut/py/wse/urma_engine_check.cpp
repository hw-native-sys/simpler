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
#include "hardware_defaults.h"
#include "sram_storage.h"
#include "urma_engine.h"
#include "urma_test_group.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace wse;
const std::vector<int32_t> devices{3, 7, 9};

struct Device {
    urma_test::Group group;
    SramStorage storage;
    std::array<DmaDescriptor, DmaSlotsPerCore> descriptors;
    std::array<DmaCompletionWord, DmaSlotsPerCore> completions;
    UrmaEngine::DmaEngines dma;
    UrmaService service;
    std::unique_ptr<UrmaEngine> engine;
    UrmaPort port;
    uint64_t gm, sram;

    Device(const std::string &path, int32_t id) :
        group(path, devices, id),
        storage({path, devices, id, SramStorage::DeviceGroup::Role::Owner}) {
        storage.bind_group_memory(id);
        storage.initialize(id);
        gm = storage.logical_window(GLOBAL_MEMORY).base;
        sram = storage.logical_window(0).base;
        dma.push_back(std::make_unique<DmaEngine>(0, storage.allocations(), storage.window(GLOBAL_MEMORY), 1));
        dma.front()->bind(descriptors.data(), completions.data(), storage.kernel_sync_window());
        std::vector<UrmaRegion> regions;
        for (int32_t core : {GLOBAL_MEMORY, 0}) {
            const auto window = storage.logical_window(core);
            regions.push_back({core, window.base, storage.window(core).base, window.bytes});
        }
        engine = std::make_unique<UrmaEngine>(service, *group.run, id, std::move(regions), storage, dma);
        port = engine->port();
    }

    void start() {
        group.run->await_ready();
        storage.prepare_peer_batchers();
        engine->start([] {});
    }

    uint8_t *data(int32_t core) { return reinterpret_cast<uint8_t *>(storage.window(core).base); }
    uint32_t counter() { return __atomic_load_n(reinterpret_cast<uint32_t *>(data(0)), __ATOMIC_ACQUIRE); }
    UrmaEvent submit(uint32_t pe, const UrmaTransfer &transfer) { return port.submit(port.engine, pe, 0, transfer); }
    void wait(uint32_t pe, UrmaEvent event) { port.wait_source(port.engine, pe, event); }
};

void check_backpressure(Device &a, Device &b, Device &c) {
    // Rank 1 is admitted but inactive. The Read reserves rank 2's entire Batcher until rank 1 starts.
    constexpr auto bytes = DEFAULT_BATCHER_GM_BYTES;
    auto *payload = b.data(0) + 128;
    std::fill_n(payload, bytes, 42);
    const auto held = c.submit(0, {c.gm, b.sram + 128, 1, bytes, 0, 0, 0, 1, UrmaOperation::Read});

    // Writes in the opposite direction use rank 0's Batcher and can still make progress.
    const UrmaTransfer probe{a.sram + 4, c.sram + 4, 1, 1, 0, 0, 0, 0};
    c.data(0)[4] = 17;
    c.wait(1, c.submit(1, probe));
    assert(a.data(0)[4] == 17);
    a.data(0)[8] = 31;
    const auto blocked = a.submit(2, {c.sram + 8, a.sram + 8, 1, 1, 0, 0, c.sram, 2});
    c.data(0)[4] = 23;
    c.wait(1, c.submit(1, probe));
    assert(a.data(0)[4] == 23);
    assert(!a.port.test(a.port.engine, 2, blocked) && c.counter() == 0);

    b.start();
    c.wait(0, held);
    a.wait(2, blocked);
    assert(std::equal(payload, payload + bytes, c.data(GLOBAL_MEMORY)));
    assert(c.data(0)[8] == 31 && c.counter() == 1);
}

void check_ordering(Device &a, Device &b, Device &c) {
    // Each row fills the Batcher and needs a second grant for its last byte.
    constexpr uint64_t width = DEFAULT_BATCHER_GM_BYTES + 1;
    constexpr uint64_t src_stride = width + 31, dst_stride = width + 63;
    constexpr uint64_t tail = dst_stride + width - 1;
    constexpr uint64_t offset = 128;
    auto *source = a.data(GLOBAL_MEMORY);
    std::fill_n(source, width, 11);
    std::fill_n(source + src_stride, width, 22);
    source[width] = 73;
    auto *readback = a.data(0) + offset;
    auto *target = b.data(GLOBAL_MEMORY);
    std::fill_n(readback, tail + 1, 0xcc);
    std::fill_n(target, tail + 1, 0xcc);

    a.start();
    c.start();
    const auto arrived = a.port.subscribe(a.port.engine, 1, 0, a.sram, 2 * width);
    const auto first = a.submit(0, {b.gm, a.gm, 2, width, src_stride, dst_stride, b.sram, 1});
    const auto overwrite = a.submit(0, {b.gm + tail, a.gm + width, 1, 1, 0, 0, b.sram, 1});
    const auto read =
        a.submit(1, {a.sram + offset, b.gm, 2, width, dst_stride, dst_stride, a.sram, 1, UrmaOperation::Read});
    const auto echo = a.submit(1, {b.gm, a.sram + offset + tail, 1, 1, 0, 0, b.sram, 1});

    assert(!a.port.test(a.port.engine, 0, first) && !a.port.test(a.port.engine, 1, echo));
    assert(!a.port.test_notify(a.port.engine, 1, arrived));
    check_backpressure(a, b, c);
    a.port.wait_notify(a.port.engine, 1, arrived);
    a.wait(1, echo);
    assert(a.counter() == 2 * width && b.counter() == 2 * width + 2);

    // The Read sees the younger Write's tail. The following Write consumes that Read's result.
    std::vector<uint8_t> expected(tail + 1, 0xcc);
    std::fill_n(expected.begin(), width, 11);
    std::fill_n(expected.begin() + dst_stride, width, 22);
    expected.back() = 73;
    assert(std::equal(expected.begin(), expected.end(), readback));
    expected.front() = 73;
    assert(std::equal(expected.begin(), expected.end(), target));

    // Completion queries leave both PE slots occupied. Waiting returns only the selected slot.
    assert(a.port.test(a.port.engine, 0, first) && a.port.test(a.port.engine, 0, overwrite));
    assert(a.port.test(a.port.engine, 1, read));
    a.wait(0, first);
    assert(a.port.has_tickets(a.port.engine, 0));
    const auto reused = a.submit(0, {a.gm, b.gm, 1, 1, 0, 0, 0, 1, UrmaOperation::Read});
    assert(reused.slot == first.slot && reused.id != first.id);
    a.wait(0, reused);
    assert(source[0] == 73);
    a.wait(0, overwrite);
    a.wait(1, read);
    for (uint32_t pe : {0, 1, 2})
        assert(!a.port.has_tickets(a.port.engine, pe));
}
}  // namespace

int main(int argc, char **argv) {
    assert(argc == 2);
    Device a(argv[1], 3), b(argv[1], 7), c(argv[1], 9);
    check_ordering(a, b, c);
    std::vector<std::future<bool>> drains;
    for (auto *device : {&a, &b, &c})
        drains.push_back(std::async(std::launch::async, &wse::UrmaEngine::finish, device->engine.get()));
    for (auto &drain : drains)
        assert(drain.get());
    for (auto *device : {&a, &b, &c})
        device->dma.front()->unbind();
}
