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
#include "../../calendar/native_run.h"
#include "dma_engine.h"
#include "host_build_graph/tensor.h"
#include <array>
#include <atomic>
#include <cassert>
#include <cstring>
#include <future>
#include <stdexcept>

namespace {
constexpr uint32_t width = 16, tail_rows = 2 * wse::DmaSlotsPerPe;
constexpr uint32_t bytes = width * (1 + tail_rows);

// One sender issues X and then Y. The first reader needs only X. The
// second reader has a control dependency on the entire communication.
struct Wire {
    WseGraphDescriptor descriptor{};
    WseNodePlan nodes[3]{};
    WseBlockPlan blocks[3]{};
    WsePoolPlan pool{};
    WseCommPlan moves[2]{};
    WseTensorNotify outputs[2]{};
    WseTensorWait input{1, 0, 0};
    uint32_t predecessor = 0;
    Tensor tensors[4]{};
    uint32_t indices[3]{0, 1, 3};
    wse::CalendarRow rows[3]{{0, 0, 0}, {1, 0, 1}, {2, 0, 2}};
};

std::array<uint8_t, width> observed{};
std::atomic<unsigned> early{}, joined{};
void consume_x(int64_t *args) {
    const auto &x = *reinterpret_cast<const Tensor *>(args[0]);
    std::memcpy(observed.data(), x.data_as<uint8_t>(), width);
    ++early;
}
void consume_all(int64_t *) { ++joined; }

void trial(
    wse::DmaEngine &engine, const std::vector<wse::SramAllocation> &windows, const wse::SramRegion *regions, Wire &wire,
    bool cancel
) {
    early = 0;
    joined = 0;
    auto *dst = reinterpret_cast<uint8_t *>(windows[1].base);
    auto *src = reinterpret_cast<uint8_t *>(windows[0].base);
    for (uint32_t i = 0; i < bytes; ++i)
        src[i] = i + (cancel ? 1 : 2);
    std::fill_n(dst, bytes, 0xff);
    alignas(128) std::byte sync[128]{};
    const auto base = reinterpret_cast<uintptr_t>(sync);
    std::vector<WseSyncWord> words;
    wse::HostCalendarSyncLayout layout{{base, sizeof(sync), sizeof(sync), base}, words};
    auto binding = layout.binding();
    wse::DmaPort ports[2]{engine.port(), {}};
    char error[256]{};
    auto *run = wse_create_run_with_gm_windows(
        &wire.descriptor, 2, regions, 2, 1, windows.data(), windows.size(), &binding, cancel ? 0 : 2, error,
        sizeof(error), ports
    );
    if (!run) throw std::runtime_error(error);
    uint64_t count = 0;
    const auto *sections = wse_memory_sections(run, &count);
    auto *pool = std::find_if(sections, sections + count, [](const auto &s) {
        return s.owner == 0 && s.kind == WseSectionKind::DMA_DESCRIPTORS;
    });
    assert(pool != sections + count);

    // Hold the DMA engine after X is visible. Y needs more tickets
    // than can fit at once, so the PE cannot finish the sending Block.
    std::promise<unsigned> paused;
    std::promise<void> release;
    std::atomic<unsigned> issued{}, completed{};
    wse::DmaCompletionWord done[wse::DmaSlotsPerCore]{};
    engine.bind(reinterpret_cast<wse::DmaDescriptor *>(pool->address), done, {}, [&](const wse::DmaTraceEntry &event) {
        if (event.phase == wse::DmaPhase::Submit) ++issued;
        if (event.phase != wse::DmaPhase::Complete) return;
        ++completed;
        wse_notify_visible(run, event.dst_core, event.transfer.notify_address);
        if (event.transfer.dst == windows[1].base) {
            paused.set_value(completed);
            release.get_future().wait();
        }
    });
    native::Threads threads;
    threads.start(run, 2);
    // The engine rotates slots across submissions. A segment of Y may
    // already have completed before X on replay.
    const auto full = paused.get_future().get() + wse::DmaSlotsPerPe;
    assert(full < 1 + tail_rows);
    const auto deadline = std::chrono::steady_clock::now() + native::kHang;
    if (!native::wait_until(deadline, [&] {
            return issued == full;
        }))
        throw std::runtime_error("expected X visible with all DMA tickets occupied by Y");
    assert(!std::memcmp(src, dst, width) && dst[bytes - 1] == 0xff);
    if (!native::wait_until(deadline, [&] {
            return early == 1 && wse_completed_tasks(run) == 1;
        }))
        throw std::runtime_error("X reader blocked behind a later Move in the same Block");
    assert(!joined && !std::memcmp(src, observed.data(), width));
    if (cancel) wse_cancel_run(run);
    else release.set_value();
    threads.join();
    if (cancel) release.set_value();
    engine.unbind();
    assert(threads.all(cancel ? -1 : 0));
    assert(early == 1 && joined == !cancel);
    assert(wse_completed_tasks(run) == (cancel ? 1u : 3u));
    assert(issued == (cancel ? full : 1 + tail_rows));
    assert(completed == issued && !std::memcmp(src, dst, width * completed));
    wse_destroy_run(run);
}
}  // namespace

int main() {
    native::Regions storage(2);
    std::vector<wse::SramAllocation> windows;
    for (uint32_t i = 0; i < 2; ++i)
        windows.push_back({storage.regions[i].base, native::kSramBytes / 2, i, 0});
    alignas(128) std::byte tasks[4 * SCHEDULER_GRAPH_TASK_STORAGE_STRIDE]{};
    Wire wire;
    auto &d = wire.descriptor;
    d.graph = scheduler_ordinary_graph_view(reinterpret_cast<uintptr_t>(tasks), 3, 3);
    d.nodes_address = reinterpret_cast<uintptr_t>(wire.nodes);
    d.descriptor_bytes = sizeof(wire);
    d.expected_tasks = d.calendar_row_count = 3;
    d.calendar_core_count = 2;
    d.calendar_indices_offset = offsetof(Wire, indices);
    d.calendar_rows_offset = offsetof(Wire, rows);
    d.pool_offset = offsetof(Wire, pool);
    d.pool_count = 1;
    wire.pool = {1, windows[1].base + 1024, 1024, 2, 2};
    d.comm_offset = offsetof(Wire, moves);
    d.notify_offset = offsetof(Wire, outputs);
    d.comm_count = d.notify_count = 2;
    d.tensor_waits_offset = offsetof(Wire, input);
    d.tensor_wait_count = 1;
    for (uint32_t i = 0; i < 3; ++i) {
        wire.nodes[i].blocks = wire.nodes[i].block_plan_count = 1;
        wire.nodes[i].block_plans_offset = offsetof(Wire, blocks) + i * sizeof(WseBlockPlan);
        wire.blocks[i].core_id = i == 0 ? 0 : 1;
        wire.blocks[i].thread_num = 1;
    }
    wire.nodes[0].comm_index = 1;
    wire.blocks[0].tensor_count = 4;
    wire.blocks[0].tensors_offset = offsetof(Wire, tensors);
    wire.nodes[1].entry = reinterpret_cast<uintptr_t>(consume_x);
    wire.blocks[1].tensor_count = 1;
    wire.blocks[1].tensors_offset = offsetof(Wire, tensors) + sizeof(Tensor);
    wire.nodes[2].entry = reinterpret_cast<uintptr_t>(consume_all);
    wire.nodes[2].wait_count = 1;
    wire.nodes[2].waits_offset = offsetof(Wire, predecessor);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t rows = i ? tail_rows : 1, shape[]{rows * width};
        for (uint32_t core = 0; core < 2; ++core)
            wire.tensors[2 * i + core] =
                simpler::hbg::make_tensor_external(storage.sram[core].data() + i * width, shape, 1, DataType::UINT8);
        wire.outputs[i] = {0, WseTensorNotify::COLLECTIVE, i, {1, i}, rows * width, i, rows * width};
        wire.moves[i] = {
            WseCommKind::WRITE_WITH_NOTIFY,
            1,
            {windows[1].base + i * width, windows[0].base + i * width, rows, width, width, width, 0},
            rows * width,
            0,
            UINT32_MAX,
            i,
            UINT32_MAX,
            i
        };
    }
    wse::DmaEngine engine(0, windows, {}, 1);
    trial(engine, windows, storage.regions.data(), wire, true);
    trial(engine, windows, storage.regions.data(), wire, false);
}
