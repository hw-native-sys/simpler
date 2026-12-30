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
#include "pe_executor.cpp"  // NOLINT(bugprone-suspicious-include): observe a live scheduler check under its lock.
#include <cassert>
#include <cstring>
#include <future>
#include <thread>

namespace {
constexpr uint32_t row_bytes = 16, rows = 4, total = rows * row_bytes;
enum class Trial { REJECT_SECOND, CANCEL_FIRST, LEAK_LAST, RETIRE_FIRST, ARRIVE_FIRST };

struct Wire {
    WseGraphDescriptor descriptor{};
    WseNodePlan nodes[2]{};
    WsePoolPlan pool{};
    WseCommPlan transfer{};
    uint32_t wait = 0;
    WseBlockPlan blocks[2]{};
    Tensor tensors[2]{};
    uint32_t indices[3]{0, 1, 2};
    wse::CalendarRow calendar[2]{{0, 0, 0}, {1, 0, 1}};
};

std::atomic<uint32_t> reads{0};
std::promise<void> entered, allow_exit;
void reader(int64_t *) {
    ++reads;
    if (wse::current_worker_id() % WSE_PE_PER_CORE == 1) {
        entered.set_value();
        allow_exit.get_future().wait();
    }
}

// The native engine can complete the last write while submit is still on the stack.
struct SubmitGate {
    wse::DmaPort raw;
    Trial mode;
    uint32_t calls = 0;
    std::promise<void> second, release;

    static inline SubmitGate *active = nullptr;
    static wse::DmaEvent submit(void *engine, uint32_t pe, const wse::DmaTransfer &transfer) {
        auto &gate = *active;
        ++gate.calls;
        if (gate.mode == Trial::REJECT_SECOND && gate.calls == 2) {
            gate.second.set_value();
            gate.release.get_future().wait();
            throw std::runtime_error("injected DMA submission failure");
        }
        auto event = gate.raw.submit(engine, pe, transfer);
        if (gate.mode == Trial::ARRIVE_FIRST && gate.calls == rows) gate.release.get_future().wait();
        return event;
    }
};

void wait_until_readers_block(WseRun *run) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        std::lock_guard lock(run->mutex);
        const auto &events = run->events[run->executor_stream(1)];
        if (std::any_of(events.begin(), events.end(), [](const auto &event) {
                return event.kind == WseEventKind::CHECK_PREDECESSORS && event.task == 1;
            }))
            return;
    }
    throw std::runtime_error("dependent readers did not reach the blocked communication");
}

void trial(
    Trial mode, wse::DmaEngine &engine, const std::vector<wse::SramAllocation> &windows, const wse::SramRegion *regions,
    Wire &wire
) {
    const bool success = mode == Trial::RETIRE_FIRST || mode == Trial::ARRIVE_FIRST;
    const auto &t = wire.transfer.transfer;
    auto *counters = reinterpret_cast<uint32_t *>(wire.pool.base + wire.pool.bytes) - wire.pool.counter_count;
    const auto *counter = counters + wire.transfer.counter_id;
    auto *dst = reinterpret_cast<uint8_t *>(t.dst);
    std::fill_n(dst, total, 0xff);
    reads = 0;
    entered = {};
    allow_exit = {};
    alignas(128) std::byte sync[128]{};
    const uint64_t sync_base = reinterpret_cast<uintptr_t>(sync);
    std::vector<WseSyncWord> words;
    wse::HostCalendarSyncLayout layout{{sync_base, sizeof(sync), sizeof(sync), sync_base}, words};
    auto binding = layout.binding();
    std::promise<void> sender_retired;
    binding.observer_context = &sender_retired;
    binding.observe = [](void *context, const WseEvent &event) noexcept {
        if (event.kind == WseEventKind::ROW_RETIRED && event.task == 0)
            static_cast<std::promise<void> *>(context)->set_value();
    };
    wse::DmaPort ports[2]{engine.port(), {}};
    SubmitGate gate{ports[0], mode};
    if (mode == Trial::REJECT_SECOND || mode == Trial::ARRIVE_FIRST || mode == Trial::LEAK_LAST) {
        SubmitGate::active = &gate;
        ports[0].submit = SubmitGate::submit;
    }
    if (mode == Trial::LEAK_LAST) {
        // A faulty port completes the last copy but fails to release its slot.
        ports[0].wait_source = [](void *engine, wse::DmaEvent event) {
            auto &gate = *SubmitGate::active;
            if (gate.calls != rows) gate.raw.wait_source(engine, event);
        };
        allow_exit.set_value();
    }
    char error[256]{};
    auto admitted = windows;
    auto create = [&] {
        return wse_create_run_with_gm_windows(
            &wire.descriptor, 2, regions, 2, 1, admitted.data(), admitted.size(), &binding, 3, error, sizeof(error),
            ports
        );
    };
    if (success) {
        // A binding must name an issued ID in the destination Core's pool.
        wire.pool.counter_capacity = 0;
        assert(!create() && std::strstr(error, "invalid WSE Core counter pool"));
        wire.pool.counter_capacity = 2;
        wire.transfer.counter_id = 2;
        assert(!create() && std::strstr(error, "unbound WSE Core counter ID"));
        wire.transfer.counter_id = 1;
        wire.transfer.dst_core = 0;
        assert(!create() && std::strstr(error, "unbound WSE Core counter ID"));
        wire.transfer.dst_core = 1;
        wire.transfer.transfer.notify_address = reinterpret_cast<uintptr_t>(counter);
        assert(!create() && std::strstr(error, "physical notification address"));
        wire.transfer.transfer.notify_address = 0;
        // ID 1 is referenced, but initialization also clears the unreferenced ID 0.
        admitted[1].bytes = total;
        admitted.push_back({reinterpret_cast<uintptr_t>(counter), sizeof(uint32_t), 1, 0});
        counters[0] = 0xA5A5A5A5;
        assert(!create() && std::strstr(error, "unallocated") && counters[0] == 0xA5A5A5A5);
        admitted = windows;
    }
    auto *run = create();
    if (!run) throw std::runtime_error(error);
    uint64_t n = 0;
    const auto *sections = wse_memory_sections(run, &n);
    auto *pool = std::find_if(sections, sections + n, [](const auto &entry) {
        return entry.owner == 0 && entry.kind == WseSectionKind::DMA_DESCRIPTORS;
    });
    assert(pool != sections + n);
    auto *slots = reinterpret_cast<wse::DmaDescriptor *>(pool->address);
    wse::DmaCompletionWord done[wse::DmaSlotsPerCore]{};
    std::promise<void> begun, resume;
    auto open = resume.get_future().share();
    bool first = true;
    std::atomic<uint32_t> submitted{0}, completed{0};
    engine.bind(slots, done, {}, [&](const wse::DmaTraceEntry &e) {
        if (e.phase == wse::DmaPhase::Submit) ++submitted;
        if (e.phase == wse::DmaPhase::Complete) {
            ++completed;
            // The completion word can release the sender before this receiver callback runs.
            if (mode == Trial::RETIRE_FIRST && completed == rows) sender_retired.get_future().wait();
            const auto address = e.transfer.notify_address;
            if (mode == Trial::ARRIVE_FIRST && completed == rows) {
                // All bytes are visible, but neither a private counter nor ID 0 can publish ID 1.
                wse_notify_visible(run, e.dst_core, wire.pool.base);
                wse_notify_visible(run, e.dst_core, address - sizeof(uint32_t));
                assert(!wse_completed_tasks(run));
            }
            wse_notify_visible(run, e.dst_core, address);
            // Rechecking the same write must neither increment the byte count nor complete a second time.
            wse_notify_visible(run, e.dst_core, address);
            if (mode == Trial::ARRIVE_FIRST && completed == rows) {
                assert(!wse_completed_tasks(run) && !reads);
                gate.release.set_value();
            }
        }
        if (e.phase == wse::DmaPhase::Begin && first) {
            first = false;
            begun.set_value();
            open.wait();
        }
    });
    native::Threads threads;
    threads.start(run, 2);

    begun.get_future().wait();
    assert(counters[0] == 0);
    wait_until_readers_block(run);
    assert(submitted == 1 && !reads && !completed && !__atomic_load_n(counter, __ATOMIC_ACQUIRE));
    if (mode == Trial::CANCEL_FIRST) wse_cancel_run(run);
    else resume.set_value();
    if (mode == Trial::REJECT_SECOND) {
        gate.second.get_future().wait();
        assert(submitted == 1 && !reads && __atomic_load_n(counter, __ATOMIC_ACQUIRE) == row_bytes);
        gate.release.set_value();
    }
    if (success) {
        // The two-PE consumer has no Tensor outputs or successors. Delay PE 1
        // and verify that PE 0 cannot retire the row even in this terminal case.
        if (entered.get_future().wait_for(std::chrono::seconds(10)) != std::future_status::ready)
            throw std::runtime_error("second PE did not enter the output-free consumer");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        bool first_done = false;
        while (std::chrono::steady_clock::now() < deadline) {
            auto &slot = run->core_dispatch(1);
            std::scoped_lock lock(run->mutex, slot.mutex);
            if (slot.reported_mask == 1u) {
                assert(slot.remaining == 1 && run->local(1).head == 0);
                assert(run->completed_tasks() == 1);
                first_done = true;
                break;
            }
        }
        assert(first_done);
        allow_exit.set_value();
    }

    threads.join();
    assert(threads.all(success ? 0 : -1));
    if (mode == Trial::CANCEL_FIRST) {
        // PE cancellation does not retire the accepted DMA prefix.
        assert(!reads && !completed && !wse_completed_tasks(run));
        resume.set_value();
    }
    engine.unbind();
    const auto committed = success || mode == Trial::LEAK_LAST ? rows : 1u;
    assert(submitted == committed && completed == committed);
    assert(__atomic_load_n(counter, __ATOMIC_ACQUIRE) == committed * row_bytes);
    for (uint32_t i = 0; i < total; ++i)
        assert(dst[i] == (i < committed * row_bytes ? i : 0xff));
    assert(reads == (success ? 2u : 0u) && wse_completed_tasks(run) == (success ? 2u : 0u));
    for (const auto &stream : run->events)
        for (const auto &event : stream)
            assert(event.kind != WseEventKind::COMM_ARRIVED);
    uint64_t count = 0;
    const auto *receiver = wse_run_events(run, WSE_RECEIVER_STREAM, &count);
    uint32_t arrivals = 0;
    for (uint64_t i = 0; i < count; ++i) {
        assert(receiver[i].core == 1 && receiver[i].pe == UINT32_MAX);
        if (receiver[i].kind == WseEventKind::COMM_ARRIVED) ++arrivals;
    }
    assert(arrivals == (success ? 1u : 0u));
    wse_destroy_run(run);
    SubmitGate::active = nullptr;
}
}  // namespace

int main() {
    alignas(128) std::byte tasks[2 * SCHEDULER_GRAPH_TASK_STORAGE_STRIDE]{};
    alignas(128) uint8_t sram[2][32768]{};
    wse::SramRegion regions[2];
    std::vector<wse::SramAllocation> windows;
    for (unsigned core = 0; core < 2; ++core) {
        const auto base = reinterpret_cast<uint64_t>(sram[core]);
        regions[core] = {base, 32768, 16384, base + 16384};
        windows.push_back({base, 16384, core, 0});
    }
    for (uint32_t i = 0; i < total; ++i)
        sram[0][i] = i;
    Wire wire;
    auto &d = wire.descriptor;
    d.graph = scheduler_ordinary_graph_view(reinterpret_cast<uintptr_t>(tasks), 2, 1);
    d.nodes_address = reinterpret_cast<uintptr_t>(wire.nodes);
    d.descriptor_bytes = sizeof(wire);
    d.expected_tasks = d.calendar_row_count = d.calendar_core_count = 2;
    d.calendar_indices_offset = offsetof(Wire, indices);
    d.calendar_rows_offset = offsetof(Wire, calendar);
    d.pool_offset = offsetof(Wire, pool);
    d.pool_count = 1;
    wire.pool = {1, windows[1].base + 1024, 1024, 2, 2};
    d.comm_offset = offsetof(Wire, transfer);
    d.comm_count = 1;
    wire.nodes[0].comm_index = 1;
    wire.transfer = {
        WseCommKind::WRITE_WITH_NOTIFY,
        1,
        {windows[1].base, windows[0].base, rows, row_bytes, row_bytes, row_bytes, 0},
        total,
        0,
        UINT32_MAX,
        1
    };
    wire.nodes[1].entry = reinterpret_cast<uintptr_t>(reader);
    wire.nodes[1].wait_count = 1;
    wire.nodes[1].waits_offset = offsetof(Wire, wait);
    wire.blocks[0].tensor_count = 2;
    wire.blocks[0].tensors_offset = offsetof(Wire, tensors);
    const uint32_t shape[]{total};
    for (uint32_t i = 0; i < 2; ++i) {
        wire.nodes[i].blocks = wire.nodes[i].block_plan_count = 1;
        wire.nodes[i].block_plans_offset = offsetof(Wire, blocks) + i * sizeof(WseBlockPlan);
        wire.blocks[i].core_id = i;
        wire.blocks[i].thread_num = i + 1;
        wire.blocks[i].thread_pes[1] = 1;
        wire.tensors[i] = simpler::hbg::make_tensor_external(sram[i], shape, 1, DataType::UINT8);
    }
    wse::DmaEngine engine(0, windows, {}, 1);
    for (auto mode :
         {Trial::REJECT_SECOND, Trial::CANCEL_FIRST, Trial::LEAK_LAST, Trial::RETIRE_FIRST, Trial::ARRIVE_FIRST})
        trial(mode, engine, windows, regions, wire);
}
