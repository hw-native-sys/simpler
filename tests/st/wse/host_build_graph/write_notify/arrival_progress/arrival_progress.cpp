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
#include "host_build_graph/host/calendar_sync_layout.h"
#include "host_build_graph/tensor.h"
#include "dma_engine.h"
#include "launch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <future>
#include <thread>

namespace {
using simpler::hbg::Tensor;
// Task 0 has two senders and three independently consumable arrivals.
// Block 0 contributes to all three. Its last DMA is deliberately held.
// Task 1 reads arrival 0 and Task 2 reuses its counter on a different PE.
// Task 3 waits for the whole of both Tasks 0 and 2.
struct Wire {
    WseGraphDescriptor descriptor{};
    WseNodePlan nodes[4]{};
    WsePoolPlan pools[2]{};
    WseCommPlan transfers[6]{};
    WseWaitRef refs[3]{{0, 0}, {0, UINT32_MAX}, {2, UINT32_MAX}};
    WseBlockPlan blocks[5]{};
    Tensor tensors[12]{};
    uint32_t indices[3]{0, 2, 5};
    wse::CalendarRow calendar[5]{{0, 0, 0}, {2, 0, 1}, {0, 1, 0}, {1, 0, 1}, {3, 0, 2}};
    uint32_t pe_indices[9]{0, 1, 2, 2, 2, 3, 4, 5, 5};
    uint32_t pe_rows[5]{0, 1, 2, 3, 4};
};

struct Gate {
    wse::DmaPort raw;
    uint64_t destination;
    bool cancel;
    std::promise<void> held, release;
    std::atomic<uint32_t> early{0}, late{0};
    static inline Gate *active = nullptr;

    static wse::DmaEvent submit(void *engine, uint32_t pe, const wse::DmaTransfer &t) {
        auto &gate = *active;
        // On retry, hold before submission. In the cancelled run let all
        // bytes arrive, but hold the return from the last submit.
        if (t.dst == gate.destination && !gate.cancel) {
            gate.held.set_value();
            gate.release.get_future().wait();
        }
        auto event = gate.raw.submit(engine, pe, t);
        if (t.dst == gate.destination && gate.cancel) gate.release.get_future().wait();
        return event;
    }
};

void early_reader(int64_t *) { ++Gate::active->early; }
void final_reader(int64_t *) { ++Gate::active->late; }

struct Fixture {
    alignas(128) std::byte tasks[4 * SCHEDULER_GRAPH_TASK_STORAGE_STRIDE]{};
    alignas(128) uint8_t sram[2][32768]{};
    wse::SramRegion regions[2]{};
    std::vector<wse::SramAllocation> windows;
    Wire wire;

    Fixture() {
        for (unsigned core = 0; core < 2; ++core) {
            const auto base = reinterpret_cast<uint64_t>(sram[core]);
            regions[core] = {base, 32768, 16384, base + 16384};
            windows.push_back({base, 16384, core, 0});
            wire.pools[core] = {core, base + 1024, 1024, core ? 8u : 4u};
            for (unsigned i = 0; i < 128; ++i)
                sram[core][i] = i + core;
        }
        auto &d = wire.descriptor;
        d.graph = scheduler_ordinary_graph_view(reinterpret_cast<uintptr_t>(tasks), 4, 3);
        d.nodes_address = reinterpret_cast<uintptr_t>(wire.nodes);
        d.descriptor_bytes = sizeof(wire);
        d.expected_tasks = 4;
        d.calendar_row_count = d.pe_calendar_row_count = 5;
        d.calendar_core_count = d.pool_count = 2;
        d.calendar_indices_offset = offsetof(Wire, indices);
        d.calendar_rows_offset = offsetof(Wire, calendar);
        d.pe_calendar_indices_offset = offsetof(Wire, pe_indices);
        d.pe_calendar_rows_offset = offsetof(Wire, pe_rows);
        d.pool_offset = offsetof(Wire, pools);
        d.comm_offset = offsetof(Wire, transfers);
        d.comm_count = 6;
        for (unsigned i = 0; i < 4; ++i) {
            auto &node = wire.nodes[i];
            node.blocks = node.block_plan_count = i == 0 ? 2 : 1;
            node.block_plans_offset = offsetof(Wire, blocks) + (i ? i + 1 : 0) * sizeof(WseBlockPlan);
        }
        wire.nodes[0].comm_index = 1;
        wire.nodes[0].arrival_count = 3;
        wire.nodes[1].entry = reinterpret_cast<uintptr_t>(early_reader);
        wire.nodes[1].wait_ref_count = 1;
        wire.nodes[1].wait_refs_offset = offsetof(Wire, refs);
        wire.nodes[2].comm_index = 6;
        wire.nodes[2].arrival_count = 1;
        wire.blocks[3].wait_ref_count = 1;
        wire.blocks[3].wait_refs_offset = offsetof(Wire, refs);
        wire.nodes[3].entry = reinterpret_cast<uintptr_t>(final_reader);
        wire.nodes[3].wait_ref_count = 2;
        wire.nodes[3].wait_refs_offset = offsetof(Wire, refs) + sizeof(WseWaitRef);
        block(0, 0, 0, 0, 3);
        block(1, 1, 0, 3, 2);
        block(2, 1, 1, 0, 0);
        block(3, 0, 1, 5, 1);
        block(4, 1, 2, 0, 0);
        // Arrival 0 gathers four DMA segments and one local copy. Arrival 2
        // has its own pair of local and remote contributions on the other Core.
        transfer(0, 0, 0, 1, 256, 4, 2044, 64, 0);
        transfer(1, 0, 64, 0, 320, 1, 0, 0, 2);
        transfer(2, 0, 80, 1, 352, 1, 2040, 16, 1);
        transfer(3, 1, 0, 1, 320, 1, 0, 0, 0);
        transfer(4, 1, 16, 0, 336, 1, 2044, 16, 2);
        transfer(5, 0, 96, 1, 368, 1, 2044, 80, 0);
    }

    void block(uint32_t b, uint32_t core, uint32_t pe, uint32_t offset, uint32_t count) {
        auto &plan = wire.blocks[b];
        plan.core_id = core;
        plan.thread_num = 1;
        plan.thread_pes[0] = pe;
        plan.move_count = count;
        plan.tensor_count = 2 * count;
        if (count) plan.tensors_offset = offsetof(Wire, tensors) + 2 * offset * sizeof(Tensor);
    }

    void transfer(
        uint32_t id, uint32_t src, uint32_t from, uint32_t dst, uint32_t to, uint32_t rows, uint32_t counter,
        uint32_t target, uint32_t arrival
    ) {
        const auto a = windows[src].base + from, b = windows[dst].base + to;
        const uint32_t shape[]{16 * rows};
        wire.tensors[id * 2] = simpler::hbg::make_tensor_external(sram[src] + from, shape, 1, DataType::UINT8);
        wire.tensors[id * 2 + 1] = simpler::hbg::make_tensor_external(sram[dst] + to, shape, 1, DataType::UINT8);
        wire.transfers[id] = {
            src == dst ? WseCommKind::LOCAL_COPY : WseCommKind::WRITE_WITH_NOTIFY,
            dst,
            {b, a, rows, 16, 16, 16, counter ? windows[dst].base + counter : 0},
            target,
            id == 5 ? 1u : 0u,
            id == 5 ? 0u : UINT32_MAX,
            arrival,
            0
        };
    }
};

void check_events(WseRun *run, bool cancelled) {
    std::array<uint32_t, 4> done{};
    std::array<uint32_t, 6> submitted{}, released{};
    std::array<uint32_t, 3> arrived{};
    auto inspect = [&](uint32_t worker) {
        uint64_t count = 0;
        const auto *events = wse_run_events(run, worker, &count);
        for (uint64_t i = 0; i < count; ++i) {
            const auto &e = events[i];
            if (e.kind == WseEventKind::TASK_DONE) ++done.at(e.task);
            if (e.task != 0) continue;
            if (e.kind == WseEventKind::COMM_SUBMITTED) ++submitted.at(e.block);
            if (e.kind == WseEventKind::COMM_RELEASED) ++released.at(e.block);
            if (e.kind == WseEventKind::COMM_ARRIVED) {
                assert(worker == WSE_RECEIVER_STREAM && e.value == (e.block ? 16 : 64));
                ++arrived.at(e.block);
            }
        }
    };
    for (uint32_t worker = 0; worker < 2 * WSE_PE_PER_CORE; ++worker)
        inspect(worker);
    inspect(WSE_RECEIVER_STREAM);
    assert(done[0] == !cancelled && done[1] == 1 && done[2] == 1 && done[3] == !cancelled);
    assert(arrived[0] == 1 && arrived[1] == !cancelled && arrived[2] <= 1);
    if (!cancelled) {
        assert(arrived[2] == 1);
        for (uint32_t i = 0; i < submitted.size(); ++i)
            assert(submitted[i] == 1 && released[i] == 1);
    }
}

void trial(Fixture &f, wse::DmaEngine &source, wse::DmaEngine &peer, bool cancel) {
    for (auto &bank : f.sram)
        std::fill_n(bank + 256, 128, 0xff);
    alignas(128) std::byte sync[128]{};
    const auto base = reinterpret_cast<uintptr_t>(sync);
    std::vector<WseSyncWord> words;
    wse::HostCalendarSyncLayout layout{{base, sizeof(sync), sizeof(sync), base}, words};
    auto binding = layout.binding();
    auto &wire = f.wire;
    Gate gate{source.port(), wire.transfers[2].transfer.dst, cancel, {}, {}};
    Gate::active = &gate;
    wse::DmaPort ports[]{source.port(), peer.port()};
    ports[0].submit = Gate::submit;
    char error[256]{};
    auto launch = [&] {
        return wse_create_run_with_gm_windows_v3(
            &wire.descriptor, 2, f.regions, 2, 1, f.windows.data(), f.windows.size(), &binding, 3, error, sizeof(error),
            ports
        );
    };
    if (cancel) {
        auto reject = [&](auto &field, auto value, const char *reason) {
            const auto saved = field;
            field = value;
            assert(!launch());
            assert(std::strstr(error, reason));
            field = saved;
        };
        reject(wire.transfers[2].transfer.notify_address, wire.pools[1].base, "counter");
        reject(wire.descriptor.pool_count, 0u, "pool");
        reject(wire.pools[1].core, 0u, "pool");
        reject(wire.pools[1].counter_bytes, wire.pools[1].bytes + 4, "pool");
        reject(wire.pools[1].counter_bytes, 4u, "counter");
        reject(wire.descriptor.pool_offset, sizeof(Wire), "descriptor table");
        auto pitched = wire.tensors[1];
        pitched.ndims = 2;
        pitched.shapes[0] = 4;
        pitched.shapes[1] = 16;
        pitched.strides[0] = 24;
        pitched.strides[1] = 1;
        pitched.buffer.size = 88;
        pitched.is_contiguous = false;
        reject(wire.tensors[1], pitched, "strided view");
        reject(wire.nodes[0].arrival_count, 4u, "empty");
        reject(wire.nodes[0].arrival_count, 1u, "arrival");
        reject(wire.transfers[0].target, 96u, "initial notification");
        reject(wire.transfers[5].previous_arrival, 2u, "unordered");
        reject(wire.blocks[3].wait_ref_count, 0u, "unordered");
        reject(wire.refs[0].arrival, 1u, "unordered");
        reject(wire.blocks[3].wait_refs_offset, sizeof(Wire), "descriptor table");
        reject(wire.transfers[2].transfer.notify_address, wire.transfers[0].transfer.notify_address, "unordered");
        f.transfer(2, 0, 80, 1, 272, 1, 2040, 16, 1);
        assert(!launch() && std::strstr(error, "overlapping"));
        f.transfer(2, 0, 80, 1, 352, 1, 2040, 16, 1);
    }
    auto *run = launch();
    if (!run) throw std::runtime_error(error);
    uint64_t n = 0;
    const auto *sections = wse_memory_sections(run, &n);
    wse::DmaCompletionWord done[2][wse::DmaSlotsPerCore]{};
    for (unsigned c = 0; c < 2; ++c) {
        auto *pool = std::find_if(sections, sections + n, [&](const auto &s) {
            return s.owner == c && s.kind == WseSectionKind::DMA_DESCRIPTORS;
        });
        assert(pool != sections + n);
        auto &engine = c ? peer : source;
        engine.bind(reinterpret_cast<wse::DmaDescriptor *>(pool->address), done[c], {}, [&](const auto &e) {
            if (e.phase != wse::DmaPhase::Complete) return;
            wse_dma_visible(run, e.dst_core);
            wse_dma_visible(run, e.dst_core);
            if (cancel && e.transfer.dst == gate.destination) gate.held.set_value();
        });
    }
    std::array<int, 2 * WSE_PE_PER_CORE> statuses{};
    std::vector<std::thread> pes;
    for (unsigned i = 0; i < statuses.size(); ++i)
        pes.emplace_back([&, i] {
            statuses[i] = wse_execute_pe(run, i);
        });
    gate.held.get_future().wait();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (wse_completed_tasks(run) < 2 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    assert(wse_completed_tasks(run) == 2 && gate.early == 1 && !gate.late);
    assert(!std::memcmp(f.sram[1] + 256, f.sram[0], 64));
    assert(!std::memcmp(f.sram[1] + 320, f.sram[1], 16));
    assert(!std::memcmp(f.sram[1] + 368, f.sram[0] + 96, 16));
    if (cancel) wse_cancel_run(run);
    else assert(f.sram[1][352] == 0xff);
    gate.release.set_value();
    for (auto &pe : pes)
        pe.join();
    for (auto status : statuses)
        assert(status == (cancel ? -1 : 0));
    source.unbind();
    peer.unbind();
    assert(wse_completed_tasks(run) == (cancel ? 2 : 4) && gate.late == !cancel);
    assert(!std::memcmp(f.sram[1] + 352, f.sram[0] + 80, 16));
    if (!cancel) {
        assert(!std::memcmp(f.sram[0] + 320, f.sram[0] + 64, 16));
        assert(!std::memcmp(f.sram[0] + 336, f.sram[1] + 16, 16));
    }
    check_events(run, cancel);
    wse_destroy_run(run);
    Gate::active = nullptr;
}
}  // namespace

int main() {
    Fixture fixture;
    wse::DmaEngine source(0, fixture.windows, {}, 1), peer(1, fixture.windows, {}, 1);
    trial(fixture, source, peer, true);
    // Same engines, SRAM, and counters after cancellation and drain.
    trial(fixture, source, peer, false);
}
