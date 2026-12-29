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
#include <cstdio>
#include <string_view>
#include "launch.h"
#include "calendar_plan.h"
#include "release_order.h"

namespace {
struct Wire {
    WseGraphDescriptor descriptor{};
    WseNodePlan node{};
    WseBlockPlan placements[2]{};
    uint32_t indices[3]{0, 1, 1};
    wse::CalendarRow rows[2]{{0, 0, 0}, {0, 1, 0}};
    WseBoundaryView boundary{};
};

void kernel(int64_t *) {}

bool check_chain_order() {
    // Core 0 retires T0 before T1.0 publishes. T2 forwards that notification
    // to T3.0. T3.1 only knows T1.1 on Core 1, even though its tick is later.
    std::vector<wse::CalendarTask> tasks(4);
    tasks[0].block_cores = {0};
    tasks[1].block_cores = {0, 1};
    tasks[2].block_cores = {2};
    tasks[3].block_cores = {3, 4};
    const wse::CoreCalendar calendar{
        {0, 2, 3, 4, 5, 6}, {{0, 0, 0}, {1, 0, 1}, {1, 1, 1}, {2, 0, 2}, {3, 0, 3}, {3, 1, 3}}
    };
    const std::vector<WseTensorNotify> out{{1, 0, 0, {2, 0}, 512}, {1, 1, 0, {4, 0}, 512}, {2, 0, 0, {3, 0}, 512}};
    const std::vector<WseTensorWait> waits{{2, WseTensorWait::ALL_BLOCKS, 0}, {3, 0, 2}, {3, 1, 1}};
    std::vector<WseReleaseUse> uses{{0, 0, 0, 0}, {0, 3, 0, 1}, {0, 3, 1, 1}, {1, 0, 0, 0},
                                    {1, 1, 0, 0}, {1, 3, 0, 1}, {2, 0, 0, 0}, {2, 3, 0, 1}};
    wse::prune_chain_releases(tasks, calendar, out, waits, uses);
    if (uses.size() != 4 || uses[0].task != 0 || uses[1].task != 3 || uses[1].block != 1 || uses[2].task != 1 ||
        uses[3].task != 3 || uses[3].block != 0)
        return false;
    // The same chain does not prove that an asynchronous push has arrived.
    tasks[0].async_push = true;
    uses = {{0, 0, 0, 0}, {0, 3, 0, 1}};
    wse::prune_chain_releases(tasks, calendar, out, waits, uses);
    return uses.size() == 2;
}

bool check_release_order() {
    // Only Block 0 of Task 2 inherits Task 0's completion through Ready.
    // Two downstream writers wait on different Blocks of that producer.
    const std::vector<WseTensorNotify> outputs{{1, 0, 0, {0, 0}, 512}, {2, 0, 0, {0, 1}, 512}, {2, 1, 0, {0, 2}, 512}};
    const std::vector<WseTensorWait> waits{{2, 0, 0}, {3, 0, 1}, {3, 1, 2}};
    std::vector<WseReleaseUse> handoff{{0, 0, 0, 0}, {0, 3, 0, 1}, {0, 3, 1, 1}, {0, 4, 0, 1}};
    wse::prune_releases({{}, {0}, {}, {}, {2}}, outputs, waits, handoff);
    if (handoff.size() != 2 || handoff[0].task != 0 || handoff[1].task != 3 || handoff[1].block != 1) return false;

    // An independent contributor in the next batch still gates both writers.
    std::vector<std::vector<int32_t>> fanins(67);
    handoff.clear();
    for (uint32_t i = 0; i < 65; ++i) {
        handoff.push_back({1, i, 0, 0});
        if (i < 64) fanins[65].push_back(i);
    }
    fanins[66] = {65};
    handoff.push_back({1, 65, 0, 1});
    handoff.push_back({1, 66, 0, 1});
    wse::prune_releases(fanins, {}, {}, handoff);
    return handoff.size() == 3 && handoff[0].task == 64 && handoff[1].task == 65 && handoff[2].task == 66;
}
}  // namespace

int main() {
    if (!check_release_order() || !check_chain_order()) return 1;
    alignas(128) std::byte tasks[SCHEDULER_GRAPH_TASK_STORAGE_STRIDE]{};
    alignas(128) std::byte sram[2][16384]{};
    wse::SramRegion regions[2];
    for (size_t c = 0; c < 2; ++c) {
        const auto base = reinterpret_cast<uintptr_t>(sram[c]);
        regions[c] = {base, sizeof(sram[c]), sizeof(sram[c]) / 2, base + sizeof(sram[c]) / 2};
    }

    Wire wire;
    auto &descriptor = wire.descriptor;
    descriptor.graph = scheduler_ordinary_graph_view(reinterpret_cast<uintptr_t>(tasks), 1, 0);
    descriptor.nodes_address = reinterpret_cast<uintptr_t>(&wire.node);
    descriptor.descriptor_bytes = sizeof(wire);
    descriptor.expected_tasks = descriptor.calendar_row_count = 1;
    descriptor.calendar_core_count = 2;
    descriptor.calendar_indices_offset = offsetof(Wire, indices);
    descriptor.calendar_rows_offset = offsetof(Wire, rows);
    wire.node.entry = reinterpret_cast<uintptr_t>(kernel);
    wire.node.blocks = wire.node.block_plan_count = 1;
    wire.node.block_plans_offset = offsetof(Wire, placements);
    wire.node.mode = WseKernelMode::MULTI_THREAD;
    wire.placements[0].core_id = 0;
    wire.placements[0].thread_num = 1;

    alignas(uint32_t) std::byte sync_storage[128]{};
    const uint64_t sync_base = reinterpret_cast<uintptr_t>(sync_storage);
    wse::SramRegion sync_region{sync_base, sizeof(sync_storage), sizeof(sync_storage), sync_base};
    const auto check_domain = [](size_t count, uint32_t width, bool fits) {
        WseGraphDescriptor invalid{};
        wse::SramRegion windows[36 * 9]{};
        char error[256]{};
        auto *run = wse_create_run_with_gm_windows(
            &invalid, 36, windows, count, width, nullptr, 0, nullptr, 0, error, sizeof(error)
        );
        const std::string_view message = error;
        const bool rejected = !run && !message.empty();
        const bool domain_error = message == "invalid WSE SRAM run descriptor";
        return rejected && (fits ? !domain_error : domain_error);
    };
    if (!check_domain(252, 8, true) || !check_domain(288, 8, true) || !check_domain(324, 8, false) ||
        !check_domain(288, 4, false) || !check_domain(36, 0, false) || !check_domain(37, 8, false) ||
        !check_domain(size_t{UINT32_MAX} + 1, UINT32_MAX, false))
        return 1;
    const auto admit = [&](const char *name, const wse::UrmaPort *port = nullptr) {
        std::vector<WseSyncWord> words;
        wse::HostCalendarSyncLayout layout{sync_region, words};
        auto binding = layout.binding();
        char error[256]{};
        auto *run = wse_create_run_with_gm_windows(
            &descriptor, 2, regions, 2, 1, nullptr, 0, &binding, 0, error, sizeof(error), nullptr, nullptr, 0, nullptr,
            nullptr, port
        );
        std::printf("%s %s\n", name, run ? "accepted" : "rejected");
        if (!run) std::fprintf(stderr, "%s\n", error);
        const auto idle_usage = run ? wse_runtime_used(run, 1) : 0;
        wse_destroy_run(run);
        return idle_usage;
    };
    sync_region.runtime_base = sync_region.base + sync_region.capacity;
    sync_region.reserve = 0;
    const uint64_t idle_usage = admit("explicit_core_0");
    descriptor.boundary_count = 1;
    descriptor.boundary_offset = sizeof(wire);
    admit("truncated_boundary_table");
    descriptor.boundary_offset = offsetof(Wire, boundary);
    wire.boundary.base = regions[0].base;
    wire.boundary.bytes = wire.boundary.dense_bytes = 4;
    wire.boundary.access = WseBoundaryRead;
    admit("boundary_without_urma_port");
    wse::UrmaPort empty{};
    admit("incomplete_urma_port", &empty);
    descriptor.boundary_offset = descriptor.boundary_count = 0;
    sync_region.reserve = sync_region.capacity;
    sync_region.runtime_base = sync_region.base;
    descriptor.nodes_address =
        reinterpret_cast<uintptr_t>(&wire) + offsetof(WseGraphDescriptor, calendar_indices_offset);
    admit("truncated_descriptor");
    descriptor.nodes_address = reinterpret_cast<uintptr_t>(&wire.node);
    descriptor.calendar_rows_offset = sizeof(wire);
    admit("truncated_calendar_rows");
    descriptor.calendar_rows_offset = offsetof(Wire, rows);
    wire.indices[1] = 0;
    admit("wrong_calendar_core");
    wire.indices[1] = 1;
    wire.rows[0].block = 1;
    admit("invalid_block_row_index");
    wire.rows[0].block = 0;
    wire.rows[0].tick = UINT32_MAX;
    admit("overflow_tick");
    wire.rows[0].tick = 0;
    descriptor.calendar_row_count = 2;
    admit("missing_calendar_row");
    descriptor.calendar_row_count = 1;
    wire.indices[2] = 2;
    admit("calendar_index_overrun");
    wire.indices[2] = 1;

    const auto original = regions[0];
    regions[0].reserve = idle_usage;
    regions[0].runtime_base = original.base + original.capacity - idle_usage;
    wire.placements[0].core_id = 1;
    wire.indices[1] = 0;
    admit("idle_core_0_at_limit");
    wire.indices[1] = 1;
    wire.placements[0].core_id = 0;
    admit("active_core_0_over_limit");
    regions[0] = original;
    wire.node.block_plan_count = 0;
    wire.node.block_plans_offset = 0;
    admit("missing_placement");
    wire.node.block_plan_count = 1;
    wire.node.block_plans_offset = offsetof(Wire, placements);

    wire.node.mode = static_cast<WseKernelMode>(7);
    admit("invalid_mode");
    wire.node.mode = WseKernelMode::SINGLE_THREAD;
    wire.placements[0].thread_num = 1;
    admit("single_thread_with_pe_threads");
    wire.placements[0].thread_num = 0;
    admit("single_thread_zero_pe");
    wire.placements[0].thread_pes[0] = 2;
    admit("single_thread_named_pe");
    wire.placements[0].thread_pes[0] = 0;
    wire.node.group_count = 1;
    admit("single_thread_group");
    wire.node.group_count = 0;
    wire.node.mode = WseKernelMode::MULTI_THREAD;
    wire.placements[0].thread_num = 0;
    admit("multi_thread_zero_participants");
    wire.placements[0].thread_num = 2;
    wire.placements[0].thread_pes[0] = 1;
    wire.placements[0].thread_pes[1] = 1;
    admit("duplicate_pe");
    wire.placements[0].thread_pes[1] = 4;
    admit("pe_out_of_range");
    wire.placements[0].thread_num = 1;
    wire.placements[0].thread_pes[0] = 0;

    descriptor.calendar_row_count = wire.indices[2] = 2;
    wire.node.blocks = wire.node.block_plan_count = 2;
    wire.node.block_plans_offset = offsetof(Wire, placements);
    wire.placements[1].core_id = 1;
    wire.placements[1].thread_num = 1;
    wire.node.sync_start = 1;
    admit("synchronous_pair");
    sync_region.reserve = sizeof(uint32_t);
    sync_region.runtime_base = sync_region.base + sync_region.capacity - sync_region.reserve;
    std::vector<WseSyncWord> words;
    wse::HostCalendarSyncLayout layout{sync_region, words};
    auto binding = layout.binding();
    char sync_error[256]{};
    auto *pair = wse_create_run_with_gm_windows(
        &descriptor, 2, regions, 2, 1, nullptr, 0, &binding, 0, sync_error, sizeof(sync_error)
    );
    if (!pair || words.size() != 1) return 1;
    wse_destroy_run(pair);
    sync_region.reserve = 0;
    sync_region.runtime_base = sync_region.base + sync_region.capacity;
    layout.memory = sync_region;
    words.clear();
    binding = layout.binding();
    auto *overflow = wse_create_run_with_gm_windows(
        &descriptor, 2, regions, 2, 1, nullptr, 0, &binding, 0, sync_error, sizeof(sync_error)
    );
    if (overflow || std::string_view(sync_error).find("sync SRAM capacity exhausted") == std::string_view::npos)
        return 1;
    sync_region.reserve = sync_region.capacity;
    sync_region.runtime_base = sync_region.base;
    wire.node.sync_start = 0;
    wire.indices[1] = 2;
    wire.placements[1].core_id = 0;
    wire.rows[1] = {0, 0, 1};
    admit("duplicate_block_row");
    wire.rows[1] = {0, 1, 1};
    wire.node.sync_start = 1;
    admit("sync_start_same_core");
    wire.indices[1] = 1;
    wire.placements[1].core_id = 1;
    admit("split_sync_ticks");
    wire.rows[1].tick = 0;
    wire.node.mode = WseKernelMode::SINGLE_THREAD;
    wire.placements[0].thread_num = wire.placements[1].thread_num = 0;
    admit("single_thread_sync_start");

    const std::vector<wse::CalendarTask> tasks_to_schedule{{{0}, {}}, {{1, 0}, {}, true}, {{0, 1}, {}, true}};
    wse::CoreCalendar calendar;
    if (!wse::build_core_calendar(tasks_to_schedule, 2, calendar) || calendar.indices != std::vector<uint32_t>{0, 3, 5})
        return 1;
    for (uint32_t i = 1; i <= 2; ++i) {
        const auto &left = calendar.rows[i];
        const auto &right = calendar.rows[i + 2];
        if (left.task != i || right.task != i || left.tick != right.tick || left.block == right.block) return 1;
    }
    // The two writes serialize on Core 0. The first reader need not wait for the second
    // write, and a third Block has no input. A control successor must still join all three.
    std::vector<wse::CalendarTask> fanout{{{0, 0}, {}}, {{1, 2, 3}, {}}, {{4}, {1}}};
    const std::vector<WseTensorNotify> outputs{{0, 0, 0, {1, 0}, 512}, {0, 1, 0, {2, 0}, 512}};
    const std::vector<WseTensorWait> inputs{{1, 0, 0}, {1, 1, 1}};
    auto check_ticks = [&](std::array<uint32_t, 6> ticks) {
        if (!wse::build_core_calendar(fanout, 5, calendar, outputs, inputs) || calendar.rows.size() != ticks.size())
            return false;
        for (size_t i = 0; i < ticks.size(); ++i)
            if (calendar.rows[i].tick != ticks[i]) return false;
        return true;
    };
    if (!check_ticks({0, 1, 1, 2, 0, 3})) return 1;
    fanout[1].waits = {0};
    if (!check_ticks({0, 1, 2, 2, 2, 3})) return 1;
    if (wse::build_core_calendar(fanout, 5, calendar, outputs, {{1, 3, 0}})) return 1;

    // A completion successor cannot take the Core needed by its predecessor's barrier peer.
    // Task 1 writes two slices on Core 2. Task 4 needs both its own slice and Task 2's completion.
    std::vector<wse::CalendarTask> barrier{{{0}, {}}, {{2, 2}, {}}, {{1}, {}}, {{0}, {}}, {{0, 0}, {2}}};
    barrier[2].uses_group = barrier[3].uses_group = true;
    const std::vector<WseTensorNotify> slices{{1, 0, 0, {0, 0}, 512}, {1, 1, 0, {0, 1}, 512}};
    const std::vector<WseTensorWait> reads{{4, 0, 0}, {4, 1, 1}};
    if (!wse::build_core_calendar(barrier, 3, calendar, slices, reads, {{2, 3}})) return 1;
    if (calendar.indices[1] != 4 || calendar.rows[1].task != 3 || calendar.rows[2].task != 4 ||
        calendar.rows[2].block != 0)
        return 1;

    // A Group member can publish its output before the barrier. Its reader
    // must still run between that member and the peer waiting for the reader.
    std::vector<wse::CalendarTask> handoff{{{0}, {}}, {{1}, {}}, {{2}, {1}}};
    handoff[0].uses_group = handoff[2].uses_group = true;
    if (!wse::build_core_calendar(handoff, 3, calendar, {outputs[0]}, {inputs[0]}, {{0, 2}})) return 1;
    if (calendar.rows[0].tick >= calendar.rows[1].tick || calendar.rows[1].tick >= calendar.rows[2].tick) return 1;

    // A release joins contributors across Cores. Only replacement writers
    // wait, except when synchronized launch requires a single start tick.
    std::vector<wse::CalendarTask> reuse{{{0, 0}, {}}, {{1, 2}, {}}, {{3, 4}, {}}};
    const std::vector<WseReleaseUse> uses{{0, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 0}, {0, 2, 0, 1}, {0, 2, 1, 1}};
    if (!wse::build_core_calendar(reuse, 5, calendar, {}, {}, {}, uses)) return 1;
    if (calendar.rows[4].tick != 2 || calendar.rows[5].tick != 2) return 1;
    reuse[2].sync_start = true;
    if (!wse::build_core_calendar(reuse, 5, calendar, {}, {}, {}, {{1, 0, 1, 0}, {1, 2, 1, 1}})) return 1;
    if (calendar.rows[4].tick != 2 || calendar.rows[5].tick != 2) return 1;
    if (wse::build_core_calendar(reuse, 5, calendar, {}, {}, {}, {{1, 2, 0, 0}, {1, 0, 0, 1}})) return 1;

    // A single retirement can satisfy both the last Task predecessor and
    // the last contributor. The writer gets exactly one row in that case.
    const std::vector<wse::CalendarTask> both{{{0}, {}}, {{0}, {0}}, {{0}, {1}}};
    if (!wse::build_core_calendar(both, 1, calendar, {}, {}, {}, {{0, 0, 0, 0}, {0, 1, 0, 1}})) return 1;
    if (calendar.rows.size() != 3 || calendar.rows[1].task != 1 || calendar.rows[2].task != 2) return 1;

    // A writer in the same barrier round cannot wait for its peer to retire.
    if (wse::build_core_calendar(handoff, 3, calendar, {}, {}, {{0, 2}}, {{0, 0, 0, 0}, {0, 2, 0, 1}})) return 1;

    // A control has no row, but its successor must inherit the producer's finish tick.
    const std::vector<wse::CalendarTask> chain{{{0}, {}}, {{}, {0}}, {{1}, {1}}};
    const std::vector<std::vector<WseBlockPlan>> blocks{{{0, 1, {0}}}, {}, {{1, 1, {0}}}};
    if (!wse::build_core_calendar(chain, 2, calendar) || !wse::validate_core_calendar(calendar, chain, blocks, 2))
        return 1;
    calendar.rows[1].tick = calendar.rows[0].tick;
    std::printf(
        "premature_after_control %s\n",
        wse::validate_core_calendar(calendar, chain, blocks, 2) ? "accepted" : "rejected"
    );
}
