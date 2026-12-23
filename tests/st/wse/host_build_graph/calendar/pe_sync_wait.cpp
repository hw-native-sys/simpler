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
#include <array>
#include <chrono>
#include <thread>
#include "swimlane_records.h"
#include "wse/group.h"
#include "pe_executor.cpp"  // NOLINT(bugprone-suspicious-include): inspect the live gate under its owning mutex.

namespace {
// The busy SS may finish or fail only after the peer really entered the start gate.
// Sampling under the PE's run mutex lets the production execution path run unmodified.
WseRun *execution;
constexpr uint32_t core_count = 144;
constexpr uint32_t busy_core = 2, peer_core = 114, busy_pe = 3;
bool fail, cancel, sync_start, predecessor, witnessed;
void busy(int64_t *) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        {
            std::unique_lock lock(execution->mutex);
            const auto reached = [](uint32_t core, uint32_t pe) {
                if (predecessor) {
                    // These three PEs cannot leave the dependency check until this kernel returns.
                    const auto &stream = execution->events[core * WSE_PE_PER_CORE + pe];
                    return std::any_of(stream.begin(), stream.end(), [](const auto &event) {
                        return event.kind == WseEventKind::CHECK_PREDECESSORS;
                    });
                }
                const auto &calendar = execution->local(core).calendars[pe];
                return sync_start ? calendar.arrived : calendar.head == calendar.size;
            };
            if (reached(busy_core, 2) && reached(peer_core, 2) && reached(peer_core, 3)) {
                witnessed = true;
                if (cancel) {
                    execution->changed.notify_all();
                    execution->changed.wait(lock, [] {
                        return execution->failed.load();
                    });
                    return;
                }
                if (fail) throw std::runtime_error("busy SS failed after the three peer arrivals");
                return;
            }
        }
        std::this_thread::yield();
    }
    throw std::runtime_error("other three PEs never reached the Group");
}
void member(int64_t *args) {
    if (!sync_start) return;
    auto block = wse::init_block_group(args);
    block.sync();
    block.sync();
}

struct Wire {
    WseGraphDescriptor descriptor{};
    WseNodePlan nodes[2]{};
    uint32_t producer = 0;
    WseBlockPlan placements[3]{};
    uint32_t indices[core_count + 1]{};
    wse::CalendarRow rows[3]{{0, 0, 0}, {1, 0, 1}, {1, 1, 1}};
    uint32_t pe_indices[core_count * WSE_PE_PER_CORE + 1]{};
    uint32_t pe_rows[5]{1, 0, 1, 2, 2};
};
}  // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    cancel = std::string_view(argv[1]) == "cancel";
    fail = std::string_view(argv[1]) == "fail" || cancel;
    predecessor = std::string_view(argv[1]) == "predecessor";
    sync_start = std::string_view(argv[1]) == "sync_start" || fail;
    alignas(128) std::byte tasks[2 * SCHEDULER_GRAPH_TASK_STORAGE_STRIDE]{};
    alignas(128) static std::byte sram[core_count][16384]{};
    wse::SramRegion regions[core_count];
    for (uint32_t core = 0; core < core_count; ++core) {
        const auto base = reinterpret_cast<uintptr_t>(sram[core]);
        regions[core] = {base, sizeof(sram[core]), sizeof(sram[core]) / 2, base + sizeof(sram[core]) / 2};
    }
    Wire wire;
    auto &d = wire.descriptor;
    d.graph = scheduler_ordinary_graph_view(reinterpret_cast<uintptr_t>(tasks), 2, 1);
    d.nodes_address = reinterpret_cast<uintptr_t>(wire.nodes);
    d.descriptor_bytes = sizeof(wire);
    d.expected_tasks = 2;
    d.calendar_core_count = core_count;
    d.calendar_row_count = 3;
    d.calendar_indices_offset = offsetof(Wire, indices);
    d.calendar_rows_offset = offsetof(Wire, rows);
    d.pe_calendar_indices_offset = offsetof(Wire, pe_indices);
    d.pe_calendar_rows_offset = offsetof(Wire, pe_rows);
    d.pe_calendar_row_count = 5;
    for (uint32_t task = 0; task < 2; ++task) {
        auto &node = wire.nodes[task];
        node.entry = reinterpret_cast<uintptr_t>(task ? member : busy);
        node.blocks = node.block_plan_count = task + 1;
        node.block_plans_offset = offsetof(Wire, placements) + task * sizeof(WseBlockPlan);
        node.sync_start = task && sync_start;
    }
    if (predecessor) {
        wire.nodes[1].wait_count = 1;
        wire.nodes[1].waits_offset = offsetof(Wire, producer);
    }
    wire.placements[0] = {busy_core, 1, {busy_pe}};
    wire.placements[1] = {busy_core, 2, {2, 3}};
    wire.placements[2] = {peer_core, 2, {2, 3}};
    for (const auto &placement : wire.placements) {
        ++wire.indices[placement.core_id + 1];
        for (uint32_t i = 0; i < placement.thread_num; ++i)
            ++wire.pe_indices[placement.core_id * WSE_PE_PER_CORE + placement.thread_pes[i] + 1];
    }
    for (size_t i = 1; i < std::size(wire.indices); ++i)
        wire.indices[i] += wire.indices[i - 1];
    for (size_t i = 1; i < std::size(wire.pe_indices); ++i)
        wire.pe_indices[i] += wire.pe_indices[i - 1];
    alignas(uint32_t) std::byte sync_storage[128]{};
    const uint64_t sync_base = reinterpret_cast<uintptr_t>(sync_storage);
    wse::SramRegion sync_region{sync_base, sizeof(sync_storage), sizeof(sync_storage), sync_base};
    std::vector<WseSyncWord> words;
    wse::HostCalendarSyncLayout layout{sync_region, words};
    auto binding = layout.binding();
    char error[256]{};
    struct BlockCounts {
        std::atomic<unsigned> arrivals{0}, releases{0};
    } counts;
    wse::BarrierTracePort trace{&counts, [](void *context, const wse::BarrierRecord *event, const char *) noexcept {
                                    if (event->kind != wse::BarrierKind::BLOCK || event->task != 1) return;
                                    auto &c = *static_cast<BlockCounts *>(context);
                                    if (event->phase == wse::BarrierEventPhase::ARRIVE) ++c.arrivals;
                                    if (event->phase == wse::BarrierEventPhase::RELEASE) ++c.releases;
                                }};
    execution = wse_create_run_with_gm_windows_v3(
        &d, core_count, regions, core_count, 1, nullptr, 0, &binding, 3, error, sizeof(error), nullptr, nullptr, 0,
        nullptr, &trace
    );
    if (!execution) {
        std::fprintf(stderr, "%s\n", error);
        return 1;
    }
    std::vector<std::thread> pes;
    std::array<int, core_count * WSE_PE_PER_CORE> results{};
    const auto start = [&](size_t i) {
        pes.emplace_back([i, &results] {
            results[i] = wse_execute_pe(execution, i);
        });
    };
    const auto pe_start_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    const size_t last_pe = results.size() - 1;
    for (size_t i = 0; i < last_pe; ++i)
        start(i);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard lock(execution->mutex);
            if (execution->ready_pes == last_pe) break;
        }
        std::this_thread::yield();
    }
    start(last_pe);
    if (cancel) {
        std::unique_lock lock(execution->mutex);
        execution->changed.wait_for(lock, std::chrono::seconds(10), [] {
            return witnessed || execution->failed;
        });
        lock.unlock();
        wse_cancel_run(execution);
    }
    for (auto &pe : pes)
        pe.join();
    unsigned ready = 0, release = 0, begin = 0;
    uint64_t last_peer_seq = 0, busy_end_seq = 0, delayed_pe_seq = 0, release_seq = 0;
    uint64_t last_retired_seq = 0;
    uint32_t last_retired_core = UINT32_MAX, run_done_core = UINT32_MAX;
    bool go_from_last_pe = false;
    for (const auto &stream : execution->events)
        for (const auto &e : stream) {
            if (e.kind == WseEventKind::GO) go_from_last_pe = e.core * WSE_PE_PER_CORE + e.pe == last_pe;
            if (e.kind == WseEventKind::CORE_RETIRED && e.sequence > last_retired_seq) {
                last_retired_seq = e.sequence;
                last_retired_core = e.core;
            }
            if (e.kind == WseEventKind::RUN_DONE) run_done_core = e.core;
            if (e.task == 0 && e.kind == WseEventKind::BLOCK_END) busy_end_seq = e.sequence;
            if (e.task != 1) continue;
            if (e.kind == (sync_start ? WseEventKind::INPUTS_READY : WseEventKind::THREAD_BEGIN)) {
                if (e.core == busy_core && e.pe == busy_pe) delayed_pe_seq = e.sequence;
                else last_peer_seq = std::max(last_peer_seq, e.sequence);
            }
            if (e.kind == WseEventKind::GROUP_START_READY) release_seq = e.sequence;
            ready += e.kind == WseEventKind::INPUTS_READY;
            release += e.kind == WseEventKind::GROUP_START_READY;
            begin += e.kind == WseEventKind::BLOCK_BEGIN;
        }
    const int expected_rc = fail ? -1 : 0;
    const bool all_retired = std::all_of(results.begin(), results.end(), [expected_rc](int rc) {
        return rc == expected_rc;
    });
    bool ordered =
        last_peer_seq < busy_end_seq && busy_end_seq < delayed_pe_seq && (!sync_start || delayed_pe_seq < release_seq);
    if (predecessor) ordered = busy_end_seq < delayed_pe_seq && busy_end_seq < last_peer_seq;
    if (fail) ordered = busy_end_seq == 0 && delayed_pe_seq == 0;
    const bool lifecycle =
        go_from_last_pe && (fail || (last_retired_core != UINT32_MAX && last_retired_core == run_done_core));
    const bool valid = lifecycle && witnessed && all_retired && ordered &&
                       ready == (fail       ? 3u :
                                 sync_start ? 4u :
                                              0u) &&
                       release == (sync_start && !fail ? 1u : 0u) && begin == (fail ? 0u : 2u) &&
                       counts.arrivals == (sync_start && !fail ? 8u : 0u) && counts.releases == counts.arrivals;
    const bool captured =
        fail || wse::write_swimlane_records(argv[2], d, pe_start_ns, 3, execution, wse_run_events, wse_sync_records);
    wse_destroy_run(execution);
    if (!valid) std::fprintf(stderr, "witness=%d, READY=%u, RELEASE=%u, BEGIN=%u\n", witnessed, ready, release, begin);
    return valid && captured ? 0 : 1;
}
