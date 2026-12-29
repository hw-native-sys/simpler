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
#include "native_run.h"
#include "intrinsic.h"
#include "swimlane_records.h"
#include "wse/group.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace {
constexpr uint32_t core_count = 144;
constexpr uint32_t busy_core = 2, peer_core = 114, busy_pe = 3;
bool fail, core_fail, cancel, sync_start, predecessor;
int slow_pe = -1;

std::mutex gate_mutex;
std::condition_variable gate_cv;
std::atomic<bool> busy_entered{false};
bool gate_open = false;
std::atomic<unsigned> peer_kernels{0};
std::atomic<unsigned> same_core_b_kernels{0};

void release_gate() {
    {
        std::lock_guard lock(gate_mutex);
        gate_open = true;
    }
    gate_cv.notify_all();
}

void busy(int64_t *args) {
    if (slow_pe >= 0 && get_pe_id(args) != slow_pe) return;
    busy_entered = true;
    std::unique_lock lock(gate_mutex);
    if (!gate_cv.wait_for(lock, native::kHang, [] {
            return gate_open;
        }))
        throw std::runtime_error("control thread never released the busy Core gate");
    if (cancel) return;
    if (core_fail) report_kernel_error(args, 42);
    else if (fail) throw std::runtime_error("busy SS failed after the gated peer observation");
}

void member(int64_t *args) {
    const int core = get_core_id(args);
    if (sync_start) {
        auto block = wse::init_block_group(args);
        block.sync();
        block.sync();
    }
    if (core == static_cast<int>(busy_core)) ++same_core_b_kernels;
    if (core == static_cast<int>(peer_core)) ++peer_kernels;
}

struct Wire {
    WseGraphDescriptor descriptor{};
    WseNodePlan nodes[2]{};
    uint32_t producer = 0;
    WseBlockPlan placements[3]{};
    uint32_t indices[core_count + 1]{};
    wse::CalendarRow rows[3]{{0, 0, 0}, {1, 0, 1}, {1, 1, 1}};
};

}  // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const std::string_view mode(argv[1]);
    if (mode.size() == 5 && mode.substr(0, 4) == "slow" && mode[4] >= '0' && mode[4] <= '3') slow_pe = mode[4] - '0';
    cancel = std::string_view(argv[1]) == "cancel";
    core_fail = std::string_view(argv[1]) == "core_fail";
    fail = std::string_view(argv[1]) == "fail" || cancel || core_fail;
    predecessor = std::string_view(argv[1]) == "predecessor";
    sync_start = std::string_view(argv[1]) == "sync_start" || fail;
    alignas(128) std::byte tasks[2 * SCHEDULER_GRAPH_TASK_STORAGE_STRIDE]{};
    native::Regions memory{core_count};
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
    for (uint32_t task = 0; task < 2; ++task) {
        auto &node = wire.nodes[task];
        node.entry = reinterpret_cast<uintptr_t>(task ? member : busy);
        node.blocks = node.block_plan_count = task + 1;
        node.block_plans_offset = offsetof(Wire, placements) + task * sizeof(WseBlockPlan);
        node.sync_start = task && sync_start;
        node.mode = WseKernelMode::MULTI_THREAD;
    }
    if (predecessor) {
        wire.nodes[1].wait_count = 1;
        wire.nodes[1].waits_offset = offsetof(Wire, producer);
    }
    wire.placements[0] = {busy_core, 1, {busy_pe}};
    if (slow_pe >= 0) wire.placements[0] = {busy_core, 4, {0, 1, 2, 3}};
    if (core_fail) {
        wire.nodes[0].mode = WseKernelMode::SINGLE_THREAD;
        wire.placements[0] = {busy_core, 0, {}};
    }
    wire.placements[1] = {busy_core, 2, {2, 3}};
    wire.placements[2] = {peer_core, 2, {2, 3}};
    for (const auto &placement : wire.placements)
        ++wire.indices[placement.core_id + 1];
    for (size_t i = 1; i < std::size(wire.indices); ++i)
        wire.indices[i] += wire.indices[i - 1];

    uint32_t sync_storage[32]{};
    std::fill_n(sync_storage, 32, UINT32_MAX);
    const uint64_t sync_base = reinterpret_cast<uintptr_t>(sync_storage);
    wse::SramRegion sync_region{sync_base, sizeof(sync_storage), sizeof(sync_storage), sync_base};
    std::vector<WseSyncWord> words;
    wse::HostCalendarSyncLayout layout{sync_region, words};
    auto binding = layout.binding();
    char error[256]{};
    struct BlockCounts {
        std::atomic<unsigned> arrivals{0}, releases{0};
        std::atomic<unsigned> peer_arrivals{0};
        std::atomic<unsigned> peer_checks{0};
        std::atomic<unsigned> busy_returns{0};
        std::atomic<bool> peer_retired{false}, same_dispatched{false};
    } counts;
    binding.observer_context = &counts;
    binding.observe = [](void *context, const WseEvent &event) noexcept {
        auto &c = *static_cast<BlockCounts *>(context);
        if (event.task == 0 && event.kind == WseEventKind::WORKER_RETURN) ++c.busy_returns;
        if (event.task != 1) return;
        if (event.core == busy_core && event.kind == WseEventKind::DISPATCH) c.same_dispatched = true;
        if (event.core != peer_core) return;
        if (event.kind == WseEventKind::CHECK_PREDECESSORS) ++c.peer_checks;
        if (event.kind == WseEventKind::BLOCK_END) c.peer_retired = true;
    };
    wse::BarrierTracePort trace{&counts, [](void *context, const wse::BarrierRecord *event, const char *) noexcept {
                                    auto &c = *static_cast<BlockCounts *>(context);
                                    if (event->task != 1) return;
                                    if (event->kind == wse::BarrierKind::START &&
                                        event->phase == wse::BarrierEventPhase::ARRIVE)
                                        ++c.peer_arrivals;
                                    if (event->kind != wse::BarrierKind::BLOCK) return;
                                    if (event->phase == wse::BarrierEventPhase::ARRIVE) ++c.arrivals;
                                    if (event->phase == wse::BarrierEventPhase::RELEASE) ++c.releases;
                                }};
    const bool deferred = mode == "deferred";
    if (deferred) {
        binding.defer_leaves = true;
        binding.observe = nullptr;
    }
    auto *execution = wse_create_run_with_gm_windows(
        &d, core_count, memory.regions.data(), core_count, 1, nullptr, 0, &binding, deferred ? 0 : 3, error,
        sizeof(error), nullptr, nullptr, 0, nullptr, &trace
    );
    if (!execution) {
        std::fprintf(stderr, "%s\n", error);
        return 1;
    }

    native::Threads threads;
    const auto pe_start_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    threads.start(execution, core_count);
    const auto deadline = std::chrono::steady_clock::now() + native::kHang;
    if (!native::wait_until(deadline, [] {
            return busy_entered.load();
        })) {
        std::fprintf(stderr, "busy Core 2 never entered A\n");
        wse_cancel_run(execution);
        release_gate();
        threads.join();
        wse_destroy_run(execution);
        return 1;
    }

    bool witnessed = false;
    if (deferred) {
        witnessed = native::wait_until(deadline, [&] {
            return peer_kernels == 2 && !same_core_b_kernels && wse_completed_tasks(execution) == 0;
        });
    } else if (predecessor) {
        witnessed = native::wait_until(deadline, [&] {
            return counts.peer_checks >= 2 && !counts.same_dispatched && !same_core_b_kernels && !peer_kernels;
        });
    } else if (sync_start) {
        witnessed = native::wait_until(deadline, [&] {
            return counts.peer_arrivals == 2 && !counts.same_dispatched && !same_core_b_kernels && !peer_kernels;
        });
    } else {
        witnessed = native::wait_until(deadline, [&] {
            return counts.peer_retired && peer_kernels == 2 && counts.busy_returns == (slow_pe >= 0 ? 3u : 0u) &&
                   !counts.same_dispatched && !same_core_b_kernels;
        });
    }
    if (!witnessed) {
        std::fprintf(
            stderr, "gated observation failed peer=%u same=%u ready=%u\n", peer_kernels.load(),
            same_core_b_kernels.load(), counts.peer_arrivals.load()
        );
        wse_cancel_run(execution);
        release_gate();
        threads.join();
        wse_destroy_run(execution);
        return 1;
    }
    // The busy kernel cannot return successfully before cancellation is visible.
    if (cancel) wse_cancel_run(execution);
    release_gate();
    threads.join();
    if (deferred) {
        const bool valid = threads.all(0) && words.empty() && wse_completed_tasks(execution) == 2;
        wse_destroy_run(execution);
        return valid ? 0 : 1;
    }

    const auto log = native::collect_events(execution, core_count);
    unsigned ready = 0, release = 0, begin = 0;
    uint64_t last_peer_seq = 0, busy_end_seq = 0, delayed_pe_seq = 0, release_seq = 0;
    uint64_t last_retired_seq = 0;
    uint32_t last_retired_core = UINT32_MAX, run_done_core = UINT32_MAX;
    bool go_seen = false;
    for (const auto &e : log.events) {
        if (e.kind == WseEventKind::GO) go_seen = true;
        if (e.kind == WseEventKind::CORE_RETIRED && e.sequence > last_retired_seq) {
            last_retired_seq = e.sequence;
            last_retired_core = e.core;
        }
        if (e.kind == WseEventKind::RUN_DONE) run_done_core = e.core;
        if (e.task == 0 && e.kind == WseEventKind::BLOCK_END) busy_end_seq = e.sequence;
        if (e.task != 1) continue;
        if (e.kind == (sync_start ? WseEventKind::INPUTS_READY : WseEventKind::THREAD_BEGIN)) {
            if (e.core == busy_core) {
                if (!delayed_pe_seq) delayed_pe_seq = e.sequence;
            } else last_peer_seq = std::max(last_peer_seq, e.sequence);
        }
        if (e.kind == WseEventKind::GROUP_START_READY) release_seq = e.sequence;
        ready += e.kind == WseEventKind::INPUTS_READY;
        release += e.kind == WseEventKind::GROUP_START_READY;
        begin += e.kind == WseEventKind::BLOCK_BEGIN;
    }
    const int expected_rc = fail ? -1 : 0;
    bool ordered =
        last_peer_seq < busy_end_seq && busy_end_seq < delayed_pe_seq && (!sync_start || delayed_pe_seq < release_seq);
    if (predecessor) ordered = busy_end_seq < delayed_pe_seq && busy_end_seq < last_peer_seq;
    if (fail) ordered = busy_end_seq == 0 && delayed_pe_seq == 0;
    const bool lifecycle = go_seen && (fail || (last_retired_core != UINT32_MAX && last_retired_core == run_done_core));
    // The observer still sees TASK_DONE for an independent distributed
    // leaf, without allocating a chip completion word for it.
    bool publications = words.size() == unsigned(predecessor) + unsigned(sync_start) &&
                        native::count_events(log, WseEventKind::TASK_DONE) == (fail ? 0u : 2u);
    for (const auto &word : words) {
        const auto target = word.task == 0 ? 0u : 1u;
        publications &= word.initial == UINT32_MAX && word.target == target &&
                        sync_storage[word.offset / sizeof(uint32_t)] == (fail ? UINT32_MAX : target);
    }
    const bool valid = publications && lifecycle && witnessed && threads.all(expected_rc) && ordered &&
                       ready == (fail       ? 2u :
                                 sync_start ? 4u :
                                              0u) &&
                       release == (sync_start && !fail ? 1u : 0u) && begin == (fail ? 0u : 2u) &&
                       counts.arrivals == (sync_start && !fail ? 8u : 0u) && counts.releases == counts.arrivals;
    std::vector<const WseEvent *> records;
    for (const auto &event : log.events)
        records.push_back(&event);
    const bool captured =
        fail || wse::write_swimlane_records(argv[2], d, pe_start_ns, 3, execution, records, wse_sync_records);
    wse_destroy_run(execution);
    if (!valid)
        std::fprintf(
            stderr, "witness=%d, READY=%u, RELEASE=%u, BEGIN=%u, peer=%llu busy_end=%llu delayed=%llu\n", witnessed,
            ready, release, begin, static_cast<unsigned long long>(last_peer_seq),
            static_cast<unsigned long long>(busy_end_seq), static_cast<unsigned long long>(delayed_pe_seq)
        );
    return valid && captured ? 0 : 1;
}
