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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../../../common/host_build_graph/hbg_graph_image_test_support.h"
#include "aicpu/graph_prepare.h"
#include "host/calendar_cache.h"
#include "host/calendar_event_score.h"
#include "host/calendar_image.h"
#include "host/calendar_phase_placement.h"
#include "host/calendar_protocol_score.h"
#include "host/calendar_seed.h"
#include "host/graph_template.h"
#include "scheduler/argument_replicas.h"
#include "host_build_graph/host/graph_host_state.h"
#include "host_build_graph/host/orch_ops.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"
#include "support/shared_memory_fixture.h"

namespace simpler::percounter {
namespace {

std::vector<TaskInput> cube_tasks(const std::vector<std::vector<int32_t>> &fanins) {
    std::vector<TaskInput> tasks(fanins.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
        tasks[i].active_mask = 1;
        tasks[i].fanin_count = static_cast<int32_t>(fanins[i].size());
        tasks[i].fanin_ids = fanins[i].data();
    }
    return tasks;
}

TEST(CalendarPhases, OfflineCostsSeedOnlyTheMatchingBoundTasks) {
    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    std::vector<char> heap(4096);
    OrchestratorState orch{};
    OrchContext ctx{};
    ctx.orchestrator = &orch;
    simpler::hbg::CalendarCostProfile accepted;
    ctx.calendar_costs = &accepted;
    OrchOps ops{};
    bind_calendar_cost_ops(ops);
    ctx.ops = &ops;
    auto prepare = [&](int kernel, uint32_t width, int blocks, bool vector, bool dependent) {
        ASSERT_TRUE(orch.init(sm->sm_base, heap.data(), heap.size(), CHIP_DEFAULT_GRAPH_TASKS));
        orch.total_cluster_count = 1;
        orch.begin_scope();
        CoreTaskArgs first;
        TensorCreateInfo output(&width, 1, DataType::FLOAT32);
        first.add_output(output);
        const auto root = orch.submit_task(MixedKernels{1}, first).task_id();
        ASSERT_TRUE(root.is_valid());
        CoreTaskArgs second;
        second.launch_spec.set_block_num(blocks);
        if (dependent) second.set_dependencies(&root, 1);
        const auto kernels = vector ? MixedKernels{INVALID_KERNEL_ID, kernel} : MixedKernels{kernel};
        ASSERT_TRUE(orch.submit_task(kernels, second).task_id().is_valid());
        orch.end_scope();
    };
    prepare(2, 16, 1, false, false);
    auto profile = ctx.ops->calendar_cost_profile(&ctx);
    ASSERT_EQ(profile.task_cycles.size(), 2U);
    profile.task_cycles = {2, 100};
    profile.fill_wait_gaps = true;
    ASSERT_TRUE(ctx.ops->set_calendar_costs(&ctx, profile));
    profile.task_cycles[1] = 0;
    const std::vector<std::vector<int32_t>> fanins(2);
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(cube_tasks(fanins), {}, &phases));
    CalendarPlan seeded;
    ASSERT_TRUE(build_initial_outer_calendar(phases.front(), 1, accepted, 2, &seeded));
    ASSERT_EQ(seeded.rows.size(), 2U);
    EXPECT_EQ(percounter_order_task_id(seeded.rows.front().entry), 1);
    // An additional submission after the setter invalidates even a copied profile.
    CalendarPlan late;
    ASSERT_TRUE(build_initial_outer_calendar(phases.front(), 1, accepted, 3, &late));
    EXPECT_EQ(percounter_order_task_id(late.rows.front().entry), 0);
    ASSERT_FALSE(ctx.ops->set_calendar_costs(&ctx, profile));
    CalendarPlan cold;
    ASSERT_TRUE(build_initial_outer_calendar(phases.front(), 1, accepted, 2, &cold));
    ASSERT_EQ(cold.rows.size(), 2U);
    EXPECT_EQ(percounter_order_task_id(cold.rows.front().entry), 0);
    profile.task_cycles[1] = 100;
    ctx.callable_content_hash = 9;
    EXPECT_FALSE(ctx.ops->set_calendar_costs(&ctx, profile));
    ctx.callable_content_hash = 0;
    ASSERT_TRUE(ctx.ops->set_calendar_costs(&ctx, profile));
    orch.sm_header->tasks.storage_at(0).slot.task_kind = TaskKind::GRAPH;
    EXPECT_TRUE(ctx.ops->calendar_cost_profile(&ctx).task_cycles.empty());
    EXPECT_FALSE(ctx.ops->set_calendar_costs(&ctx, profile));
    for (int change = 0; change < 5; ++change) {
        prepare(change == 0 ? 3 : 2, change == 1 ? 32 : 16, change == 2 ? 2 : 1, change == 3, change == 4);
        EXPECT_FALSE(ctx.ops->set_calendar_costs(&ctx, profile));
        EXPECT_TRUE(accepted.task_cycles.empty());
        EXPECT_FALSE(orch.is_fatal());
    }
}

TEST(CalendarPhases, ExclusiveQueuesRequireOneDeferredUsePerVectorWorker) {
    const auto check = [](const std::vector<std::vector<int32_t>> &fanins, std::vector<uint32_t> blocks,
                          std::vector<uint32_t> expected, bool barrier = false, bool predicated = false) {
        auto tasks = cube_tasks(fanins);
        for (size_t i = 0; i < tasks.size(); ++i) {
            if (blocks[i] == 0) continue;
            if (blocks[i] == UINT32_MAX) {
                tasks[i].active_mask = 0;
                tasks[i].core_type_index = 1;
                continue;
            }
            auto &task = tasks[i];
            task.active_mask = 2;
            task.core_type_index = 1;
            task.block_num = blocks[i];
            task.may_defer = true;
            task.has_predicate = predicated;
            task.sync_start = barrier;
            task.barrier_resources_available = barrier;
        }
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
        CalendarCache cache;
        const uint64_t outer_plan_uid = next_calendar_plan_uid();
        std::shared_ptr<const RangeCalendarImage> first;
        for (int pass = 0; pass < 2; ++pass) {
            RangeCalendarImage owned;
            std::shared_ptr<const RangeCalendarImage> cached;
            ASSERT_TRUE(build_cached_range_calendar_shared(
                {{&phases[0], plan, false}}, {}, tasks.size(), 1, &cached, &owned, nullptr, &cache, outer_plan_uid
            ));
            ASSERT_NE(cached, nullptr);
            if (pass == 0) first = cached;
            else EXPECT_EQ(cached, first);
            const auto &image = *cached;
            if (barrier) EXPECT_GT(image.barrier_count, 0U);
            EXPECT_EQ(
                image.exclusive_urma_task_count, std::count_if(expected.begin(), expected.end(), [](uint32_t flags) {
                    return flags & CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
                })
            );
            ASSERT_EQ(image.extras.size(), tasks.size());
            for (const auto &patch : image.extras) {
                const auto extra = image.load<CalendarExecutionExtra>(patch.offset);
                EXPECT_EQ(extra.may_defer, expected[patch.global_task]) << patch.global_task;
                EXPECT_EQ(extra.shared_predicate, predicated && blocks[patch.global_task] > 1);
            }
        }
    };
    check({{}}, {2}, {3});
    check({{}}, {2}, {3}, false, true);
    check({{}}, {3}, {1});
    check({{}, {}}, {2, 2}, {1, 1});
    check({{}, {0}, {1}}, {2, 0, 2}, {1, 0, 1});
    check({{}, {0}, {1}}, {2, UINT32_MAX, 2}, {1, 0, 1});
    check({{}, {}, {0, 1}}, {2, 2, 2}, {1, 1, 1});
    check({{}, {0}}, {2, 2}, {1, 1}, true);
    check({{}, {0}}, {2, 2}, {1, 1});
    check({{}, {}, {}}, {1, 1, 1}, {1, 3, 1});
}

TEST(CalendarPhases, TimingTagsDoNotSelectCounterWaits) {
    const std::vector<std::vector<int32_t>> fanins(4);
    auto tasks = cube_tasks(fanins);
    for (int i = 0; i < 4; ++i)
        tasks[i].timing_slot = (1 << i) - 1;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image));
    ASSERT_TRUE(image.has_task_timing);
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto range = image.load<CalendarRange>(header.range_offset);
    ASSERT_EQ(range.row_count, tasks.size());
    for (uint32_t i = 0; i < range.row_count; ++i) {
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
        EXPECT_EQ(row.wait_count, 0U);
        EXPECT_TRUE(percounter_window_row(row));
        const auto dispatch =
            image.load<CalendarDispatch>(range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers));
        const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
        EXPECT_EQ(extra.timing_slot, tasks[extra.task_id].timing_slot);
    }
}

TEST(CalendarPhases, OnlyUnconditionalCallsUseThePlainLane) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    for (const int kind : {0, 1, 2}) {
        auto tasks = cube_tasks(fanins);
        tasks[1].has_predicate = kind == 1;
        tasks[1].may_defer = kind == 2;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image));
        const auto header = image.load<CalendarRangeHeader>(0);
        const auto lane = image.load<CalendarLane>(header.lanes_offset);
        const uint32_t expected_plain = kind == 0 ? CALENDAR_LANE_PLAIN_CALLS : 0U;
        EXPECT_EQ(lane.flags & CALENDAR_LANE_PLAIN_CALLS, expected_plain);
    }
}

TEST(CalendarPhases, AControlRowOnlyAffectsItsOwnLane) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[1].core_type_index = 1;
    tasks[1].active_mask = 0;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto cube = image.load<CalendarLane>(header.lanes_offset);
    EXPECT_NE(cube.flags & CALENDAR_LANE_PLAIN_CALLS, 0U);
    uint32_t control_workers = 0;
    for (uint32_t worker = 1; worker < PLATFORM_CORES_PER_BLOCKDIM; ++worker) {
        const auto lane = image.load<CalendarLane>(header.lanes_offset + worker * sizeof(CalendarLane));
        if (lane.row_count == 0) continue;
        EXPECT_EQ(lane.flags & CALENDAR_LANE_PLAIN_CALLS, 0U);
        ++control_workers;
    }
    EXPECT_EQ(control_workers, 1U);
}

TEST(CalendarPhases, FoldsGraphControlRowsWithTheirDependencies) {
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}, {0, false, false, 1, 0}, {1, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0, 1, 2};
    const int32_t producers[] = {0, 1};
    ASSERT_EQ(build_graph_template(shapes, 3, offsets, producers, 2, 3, &body).status, TemplateStatus::OK);
    std::vector<TaskInput> outer(1);
    outer[0].graph_invocation = 0;
    const GraphInvocationInput invocation{0, 0};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, {&body, 1, &invocation, 1}, &phases));
    ASSERT_EQ(phases.size(), 1U);
    const auto &phase = phases.front();
    ASSERT_EQ(phase.task_ids, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_TRUE(phase.tasks[1].inline_completed);
    EXPECT_EQ(phase.execution_rows, 2U);
    EXPECT_EQ(phase.fanins[2], (std::vector<int32_t>{0}));

    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, &plan));
    ASSERT_EQ(plan.rows.size(), 2U);
    EXPECT_EQ(percounter_order_task_id(plan.rows[0].entry), 0U);
    EXPECT_EQ(percounter_order_task_id(plan.rows[1].entry), 2U);
}

TEST(CalendarPhases, OmitsBindingsForInputsAlreadyObservedOnTheLane) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0}};
    const auto tasks = cube_tasks(fanins);
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto range = image.load<CalendarRange>(header.range_offset);
    ASSERT_EQ(range.row_count, 3U);
    const auto first = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
    const auto later = image.load<CalendarExecutionRow>(range.rows_offset + 2 * sizeof(CalendarExecutionRow));
    ASSERT_EQ(first.wait_count, 1U);
    ASSERT_EQ(later.wait_count, 0U);
    EXPECT_NE(
        image.load<CalendarDispatch>(range.binding_offset + calendar_dispatch_offset(first.dispatch_and_barriers))
            .waits_offset,
        0U
    );
    EXPECT_EQ(
        image.load<CalendarDispatch>(range.binding_offset + calendar_dispatch_offset(later.dispatch_and_barriers))
            .waits_offset,
        0U
    );
}

TEST(CalendarPhases, KeepsDoneWaitWhenLaneProofExceedsItsBudget) {
    for (const int32_t task_count : {4, 16384}) {
        SCOPED_TRACE(task_count);
        std::vector<std::vector<int32_t>> fanins(task_count);
        // The second Cube row learns task 0's DONE via task 1 on the Vector lane.
        fanins[1] = {0};
        fanins[2] = {1};
        fanins[3] = {0};
        for (int32_t task = 4; task < task_count; ++task)
            fanins[task] = {task - 1};
        auto tasks = cube_tasks(fanins);
        tasks[1].core_type_index = 1;
        tasks[1].active_mask = 2;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        calendar_detail::PlacementState placement;
        placement.workers.resize(3);
        for (int32_t task = 0; task < task_count; ++task) {
            placement.workers[task == 1 ? 1 : 0].push_back(
                {{percounter_order_entry(task, 0, 1), CALENDAR_NO_JOIN, 0}, static_cast<uint32_t>(task)}
            );
        }
        ASSERT_TRUE(calendar_detail::pack(placement, phases[0].tasks, tasks.size(), plan.get()));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image));
        const auto header = image.load<CalendarRangeHeader>(0);
        const auto range = image.load<CalendarRange>(header.range_offset);
        ASSERT_EQ(range.row_count, tasks.size() - 1);
        const auto later = image.load<CalendarExecutionRow>(range.rows_offset + 2 * sizeof(CalendarExecutionRow));
        EXPECT_EQ(later.wait_count, task_count == 4 ? 0U : 1U);
    }
}

TEST(CalendarPhases, RootMixEntersDirectlyFromStart) {
    const std::vector<std::vector<int32_t>> fanins{{}};
    auto tasks = cube_tasks(fanins);
    tasks[0].is_mix = true;
    tasks[0].active_mask = 7;
    tasks[0].subtask_count = 3;
    tasks[0].block_num = 2;
    tasks[0].sync_start = true;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 2, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 2, &image));

    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.range_count, 6U);
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        ASSERT_EQ(range.row_count, 1U);
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset);
        EXPECT_EQ(row.mix_delta, 0U);
        EXPECT_EQ(row.wait_count, 0U);
        EXPECT_NE(row.flags & CALENDAR_EXEC_SYNC_START, 0U);
    }
}

TEST(CalendarPhases, FullMixCutsCoverDifferentLastProducersAndCrossingEdges) {
    constexpr uint32_t clusters = 3;
    // A occupies clusters 0 and 1, B occupies 1 and 2. Independently, cluster
    // 0 runs F before C. D consumes F and both D and E consume C.
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {}, {0, 1}, {2, 3}, {3}};
    const std::vector<std::vector<uint32_t>> locations{{0, 1}, {1, 2}, {0}, {0, 1, 2}, {1}, {2}};
    auto tasks = cube_tasks(fanins);
    for (size_t task = 0; task < tasks.size(); ++task) {
        tasks[task].active_mask = 7;
        tasks[task].is_mix = true;
        tasks[task].subtask_count = 3;
        tasks[task].block_num = locations[task].size();
    }
    tasks[3].barrier_resources_available = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    const auto &phase = phases.front();
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(phase.tasks, clusters, {}, &shape));
    calendar_detail::PlacementState placement{
        std::vector<std::vector<calendar_detail::PackedRow>>(3 * clusters), std::vector<uint64_t>(3 * clusters), {}
    };
    for (uint32_t task = 0; task < tasks.size(); ++task) {
        for (uint32_t block = 0; block < locations[task].size(); ++block) {
            calendar_detail::append_block(
                &placement, clusters, phase.tasks[task], shape.tasks[task], task, block, {locations[task][block], 7}, 0,
                {}
            );
        }
    }
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(calendar_detail::pack(placement, phase.tasks, shape.row_count, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, tasks.size(), clusters, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.barrier_count, 2U);
    for (uint32_t worker = 0; worker < header.range_count; ++worker) {
        const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
        for (uint32_t row_index = 0; row_index < range.row_count; ++row_index) {
            const auto row =
                image.load<CalendarExecutionRow>(range.rows_offset + row_index * sizeof(CalendarExecutionRow));
            const auto dispatch = image.load<CalendarDispatch>(
                range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
            );
            const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
            if (extra.task_id < 3) continue;
            EXPECT_EQ(row.wait_count, 0U) << extra.task_id;
            EXPECT_NE(row.flags & CALENDAR_EXEC_ZERO_MIX_DELTA, 0U);
            EXPECT_EQ(row.mix_delta & ~(CALENDAR_WINDOW_MASK << CALENDAR_WINDOW_SHIFT), 0U) << extra.task_id;
            if (extra.task_id == 3) {
                EXPECT_NE(row.flags & CALENDAR_EXEC_BARRIER_RECEIVE, 0U);
                EXPECT_NE(row.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
            }
        }
    }
}

TEST(CalendarPhases, AdjacentFullMixReusesThePrecedingExit) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto tasks = cube_tasks(fanins);
    for (auto &task : tasks) {
        task.active_mask = 7;
        task.is_mix = true;
        task.subtask_count = 3;
        task.block_num = clusters;
        task.sync_start = true;
        task.barrier_resources_available = true;
    }
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases.front().tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases.front(), plan, false}}, {}, tasks.size(), clusters, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.barrier_count, 2U);
    for (uint32_t worker = 0; worker < header.range_count; ++worker) {
        const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
        EXPECT_EQ(row.flags & CALENDAR_EXEC_BARRIER_RECEIVE, 0U);
        EXPECT_NE(row.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
        EXPECT_EQ(row.wait_count, 0U);
        const auto previous = image.load<CalendarExecutionRow>(range.rows_offset);
        EXPECT_NE(previous.flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
        EXPECT_EQ(row.dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, 0U);
        ASSERT_EQ(range.row_count, 3U);
        for (uint32_t i = 0; i < range.row_count; ++i) {
            const auto current = image.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
            EXPECT_EQ(
                current.dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE,
                worker < clusters && i + 1 < range.row_count ? CALENDAR_CUBE_LATE_RELEASE : 0U
            ) << worker
              << ' ' << i;
        }
    }
}

using range_calendar_detail::PreparedOrdinaryCalendar;

struct Wave {
    uint32_t mask;
    int32_t blocks;
    std::vector<int32_t> inputs{};
    bool sync_start{false};
};

Wave cube_wave(int32_t blocks, std::vector<int32_t> inputs = {}, bool sync = false) {
    return {1, blocks, std::move(inputs), sync};
}

Wave vector_wave(int32_t blocks, std::vector<int32_t> inputs = {}, bool sync = false) {
    return {2, blocks, std::move(inputs), sync};
}

Wave mix_wave(int32_t blocks, std::vector<int32_t> inputs = {}, bool sync = false) {
    return {7, blocks, std::move(inputs), sync};
}

CalendarPhase wave_phase(std::vector<Wave> waves, bool barriers = true) {
    CalendarPhase phase;
    for (auto &wave : waves) {
        phase.task_ids.push_back(static_cast<uint32_t>(phase.tasks.size()));
        phase.fanins.push_back(std::move(wave.inputs));
        auto &task = phase.tasks.emplace_back();
        task.active_mask = wave.mask;
        task.core_type_index = wave.mask == 2;
        task.subtask_count = __builtin_popcount(wave.mask);
        task.is_mix = task.subtask_count > 1;
        task.block_num = wave.blocks;
        task.sync_start = wave.sync_start;
        task.barrier_resources_available = barriers;
    }
    calendar_phase_detail::bind_fanins(phase);
    return phase;
}

TEST(CalendarPhases, OfflineCostsFillWaitGapsAndKeepFullSyncMixBlocksStable) {
    const auto gap = wave_phase({vector_wave(1), cube_wave(1, {0}), cube_wave(1), vector_wave(1, {1}), cube_wave(1)});
    simpler::hbg::CalendarCostProfile profile{1, {2, 2, 5, 5, 1}};
    CalendarPlan ordinary, filled;
    ASSERT_TRUE(build_initial_outer_calendar(gap, 1, profile, 5, &ordinary));
    profile.fill_wait_gaps = true;
    ASSERT_TRUE(build_initial_outer_calendar(gap, 1, profile, 5, &filled));
    // Cube 4 fits the wait for the producer of cube 1. The longer cube 2 does not.
    EXPECT_EQ(percounter_order_task_id(ordinary.rows.front().entry), 2);
    EXPECT_EQ(percounter_order_task_id(filled.rows.front().entry), 4);
    EXPECT_EQ(percounter_order_task_id(filled.rows[1].entry), 1);

    const auto mix = wave_phase({cube_wave(1), mix_wave(2, {0}, true)});
    profile.task_cycles = {20, 10};
    for (bool stable : {true, false}) {
        profile.stable_mix_blocks = stable;
        CalendarPlan plan;
        ASSERT_TRUE(build_initial_outer_calendar(mix, 2, profile, 2, &plan));
        ASSERT_EQ(plan.rows.size(), 7U);
        const auto entry = plan.rows[plan.indices[1]].entry;
        ASSERT_EQ(percounter_order_task_id(entry), 1);
        EXPECT_EQ(percounter_order_block_idx(entry), stable ? 1 : 0);
    }
}

TEST(CalendarPhases, ReservesFullMixStartAheadOfOverlappingSideWave) {
    constexpr uint32_t clusters = 2;
    const auto phase = wave_phase({cube_wave(1), mix_wave(2, {}, true)});
    const std::vector<CalendarRowCost> costs{{40, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}};
    CalendarPlan ordinary, guarded;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, &ordinary));
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, &guarded, {.reserve_mix_cohort_start = true}));
    std::vector<CalendarCohortWindow> a, b;
    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, ordinary, costs, 0, &a));
    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, guarded, costs, 0, &b));
    EXPECT_EQ(a[1].start, 40U);
    EXPECT_EQ(a[1].ready_to_start, 40U);
    EXPECT_EQ(b[1].start, 0U);
    EXPECT_EQ(b[1].ready_to_start, 0U);

    // A shorter side wave whose occupancy fits before a delayed full MIX start
    // is still allowed to fill the idle gap without delaying the cohort.
    const auto gap_phase = wave_phase({vector_wave(1), mix_wave(2, {0}, true), cube_wave(1)});
    const std::vector<CalendarRowCost> gap_costs{{50, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {20, 0}};
    CalendarPlan gap_guarded;
    ASSERT_TRUE(
        build_static_calendar(gap_phase.tasks, clusters, gap_costs, &gap_guarded, {.reserve_mix_cohort_start = true})
    );
    std::vector<CalendarCohortWindow> gap_windows;
    ASSERT_TRUE(evaluate_static_calendar(gap_phase.tasks, clusters, gap_guarded, gap_costs, 0, &gap_windows));
    EXPECT_EQ(gap_windows[1].start, 50U);
    EXPECT_EQ(gap_windows[1].ready_to_start, 0U);
    // Task 2 (20-cycle cube) must be placed before task 1 (MIX) on cluster 0's cube lane.
    ASSERT_GE(gap_guarded.indices[1] - gap_guarded.indices[0], 2U);
    EXPECT_EQ(percounter_order_task_id(gap_guarded.rows[gap_guarded.indices[0]].entry), 2U);
}

TEST(CalendarPhases, ReservesFullMixStartAheadOfOrdinaryFullMixInSameQueue) {
    constexpr uint32_t clusters = 2;
    const auto phase = wave_phase({mix_wave(2, {}, true), mix_wave(2)});
    const std::vector<CalendarRowCost> costs{
        {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {40, 0}, {40, 0}, {40, 0}, {40, 0}, {40, 0}, {40, 0},
    };
    CalendarPlan ordinary, guarded;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, &ordinary));
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, &guarded, {.reserve_mix_cohort_start = true}));
    std::vector<CalendarCohortWindow> a, b;
    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, ordinary, costs, 0, &a));
    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, guarded, costs, 0, &b));
    EXPECT_EQ(a[0].start, 40U);
    EXPECT_EQ(a[0].ready_to_start, 40U);
    EXPECT_EQ(b[0].start, 0U);
    EXPECT_EQ(b[0].ready_to_start, 0U);

    // An ordinary full MIX that fits completely before a delayed synchronized MIX
    // still fills the gap without moving the synchronized start.
    // Task 0 occupies C0 for 10 cycles with a 40-cycle defer tail, so all lanes
    // are free at t=10 while task 1's input is ready at t=50.
    const auto gap_phase = wave_phase({cube_wave(1), mix_wave(2, {0}, true), mix_wave(2)});
    const std::vector<CalendarRowCost> gap_costs{
        {10, 40}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}, {20, 0}, {20, 0}, {20, 0}, {20, 0}, {20, 0}, {20, 0},
    };
    CalendarPlan gap_guarded;
    ASSERT_TRUE(
        build_static_calendar(gap_phase.tasks, clusters, gap_costs, &gap_guarded, {.reserve_mix_cohort_start = true})
    );
    std::vector<CalendarCohortWindow> gap_windows;
    ASSERT_TRUE(evaluate_static_calendar(gap_phase.tasks, clusters, gap_guarded, gap_costs, 0, &gap_windows));
    EXPECT_EQ(gap_windows[1].start, 50U);
    EXPECT_EQ(gap_windows[1].ready_to_start, 0U);
    // Task 2 (ordinary MIX) runs ahead of task 1 (synchronized MIX) on vector lane 0.
    const uint32_t v0 = gap_guarded.indices[clusters];
    EXPECT_EQ(percounter_order_task_id(gap_guarded.rows[v0].entry), 2U);

    // Even under a nonzero priority window, two competing full-width synchronized
    // MIX cohorts in the reserved queue must keep the earlier-ready cohort first.
    // Independent producers finish at t=50 (10+40) and t=30 (10+20) with branch
    // priorities 150 and 120, so both producers place before either MIX runs.
    const auto window_phase = wave_phase({cube_wave(1), cube_wave(1), mix_wave(2, {0}, true), mix_wave(2, {1}, true)});
    const std::vector<CalendarRowCost> window_costs{
        {10, 40}, {10, 20}, {100, 0}, {100, 0}, {100, 0}, {100, 0}, {100, 0},
        {100, 0}, {90, 0},  {90, 0},  {90, 0},  {90, 0},  {90, 0},  {90, 0},
    };
    CalendarPlan window_guarded;
    ASSERT_TRUE(build_static_calendar(
        window_phase.tasks, clusters, window_costs, &window_guarded,
        {.priority_window_cycles = 20000, .reserve_mix_cohort_start = true}
    ));
    std::vector<CalendarCohortWindow> window_cohorts;
    ASSERT_TRUE(
        evaluate_static_calendar(window_phase.tasks, clusters, window_guarded, window_costs, 0, &window_cohorts)
    );
    EXPECT_EQ(window_cohorts[3].start, 30U);
    EXPECT_EQ(window_cohorts[3].ready_to_start, 0U);
    EXPECT_EQ(window_cohorts[2].start, 120U);
}

TEST(CalendarPhases, ReservesReadySyncMixStartUnderProductionSideBranchWindow) {
    constexpr uint32_t clusters = 2;
    const auto phase = wave_phase({mix_wave(2), mix_wave(2, {}, true), cube_wave(1, {0}), vector_wave(1, {1, 2})});
    const std::vector<CalendarRowCost> costs{
        {10000, 0}, {10000, 0}, {10000, 0}, {10000, 0}, {10000, 0}, {10000, 0},  {1000, 0},
        {1000, 0},  {1000, 0},  {1000, 0},  {1000, 0},  {1000, 0},  {500000, 0}, {1000, 0},
    };
    CalendarPlan plan;
    ASSERT_TRUE(
        build_static_calendar(phase.tasks, clusters, costs, &plan, calendar_training_placement_options({}, true))
    );
    std::vector<CalendarCohortWindow> zero_gap, one_us_gap;
    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, plan, costs, 0, &zero_gap));
    ASSERT_TRUE(
        evaluate_static_calendar(phase.tasks, clusters, plan, costs, CALENDAR_COHORT_LAUNCH_GAP_CYCLES, &one_us_gap)
    );
    EXPECT_EQ(zero_gap[1].start, 0U);
    EXPECT_EQ(zero_gap[1].ready_to_start, 0U);
    EXPECT_EQ(one_us_gap[1].start, 0U);
    EXPECT_EQ(one_us_gap[1].ready_to_start, 0U);
}

TEST(CalendarPhases, GapFillPicksFittingShortWaveAcrossReadyClassesBeforeReservedMix) {
    constexpr uint32_t clusters = 2;
    const auto phase = wave_phase({vector_wave(1), mix_wave(2, {0}, true), cube_wave(1), vector_wave(1)});
    const std::vector<CalendarRowCost> costs{
        {50, 0}, {20, 0}, {20, 0}, {20, 0}, {20, 0}, {20, 0}, {20, 0}, {60, 0}, {20, 0},
    };
    CalendarPlan guarded;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, &guarded, {.reserve_mix_cohort_start = true}));
    std::vector<CalendarCohortWindow> windows;
    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, guarded, costs, 0, &windows));
    EXPECT_EQ(windows[1].start, 50U);
    EXPECT_EQ(windows[1].ready_to_start, 0U);

    // Task 3 (20-cycle independent vector) fills an idle vector lane ahead of Task 1 (MIX)
    // even though Task 2 (60-cycle cube) has higher priority and overflows the reservation.
    bool short_vector_before_mix = false;
    for (uint32_t worker = clusters; worker < 3 * clusters; ++worker) {
        const uint32_t begin = guarded.indices[worker];
        const uint32_t end = guarded.indices[worker + 1];
        uint32_t short_pos = UINT32_MAX;
        uint32_t mix_pos = UINT32_MAX;
        for (uint32_t row = begin; row < end; ++row) {
            const uint32_t id = percounter_order_task_id(guarded.rows[row].entry);
            if (id == 3U) short_pos = row;
            if (id == 1U) mix_pos = row;
        }
        if (short_pos != UINT32_MAX) {
            ASSERT_NE(mix_pos, UINT32_MAX);
            EXPECT_LT(short_pos, mix_pos);
            short_vector_before_mix = true;
        }
    }
    EXPECT_TRUE(short_vector_before_mix);
}

TEST(CalendarPhases, CohortWindowMeasuresWaitFromProducerCompletionWithDeferTailAndLaunchGap) {
    constexpr uint32_t clusters = 2;
    // Task 0: producer (10 occupancy + 20 defer tail -> completes at 30).
    // Task 1: independent lane blocker (40 occupancy on a cube lane).
    // Task 2: full synchronized MIX depending on Task 0 (5 occupancy).
    const auto phase = wave_phase({cube_wave(1), cube_wave(1), mix_wave(2, {0}, true)});
    const std::vector<CalendarRowCost> costs{
        {10, 20}, {40, 0}, {5, 0}, {5, 0}, {5, 0}, {5, 0}, {5, 0}, {5, 0},
    };
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, &plan));
    std::vector<CalendarCohortWindow> zero_gap, nonzero_gap;
    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, plan, costs, 0, &zero_gap));
    EXPECT_EQ(zero_gap[2].start, 40U);
    EXPECT_EQ(zero_gap[2].ready_to_start, 10U);
    EXPECT_EQ(zero_gap[2].completion, 45U);

    ASSERT_TRUE(evaluate_static_calendar(phase.tasks, clusters, plan, costs, 1000, &nonzero_gap));
    EXPECT_EQ(nonzero_gap[2].start, 1040U);
    EXPECT_EQ(nonzero_gap[2].ready_to_start, 1010U);
    EXPECT_EQ(nonzero_gap[2].completion, 1045U);

    // Multi-predecessor fan-in uses the latest producer completion time.
    const auto multi = wave_phase({cube_wave(1), vector_wave(1), cube_wave(1), mix_wave(2, {0, 1}, true)});
    const std::vector<CalendarRowCost> multi_costs{
        {15, 0}, {10, 20}, {40, 0}, {5, 0}, {5, 0}, {5, 0}, {5, 0}, {5, 0}, {5, 0},
    };
    CalendarPlan multi_plan;
    ASSERT_TRUE(build_static_calendar(multi.tasks, clusters, multi_costs, &multi_plan));
    std::vector<CalendarCohortWindow> multi_zero, multi_gap;
    ASSERT_TRUE(evaluate_static_calendar(multi.tasks, clusters, multi_plan, multi_costs, 0, &multi_zero));
    EXPECT_EQ(multi_zero[3].start, 40U);
    EXPECT_EQ(multi_zero[3].ready_to_start, 10U);
    EXPECT_EQ(multi_zero[3].completion, 45U);

    ASSERT_TRUE(evaluate_static_calendar(multi.tasks, clusters, multi_plan, multi_costs, 1000, &multi_gap));
    EXPECT_EQ(multi_gap[3].start, 1040U);
    EXPECT_EQ(multi_gap[3].ready_to_start, 1010U);
    EXPECT_EQ(multi_gap[3].completion, 1045U);
}

TEST(CalendarPhases, CohortGuardAcceptsEarlierStartsDespiteLongerLaneWait) {
    const auto phase = wave_phase({mix_wave(2, {}, true), mix_wave(2, {}, true)});
    // The first window models a rank where the measured submission placement
    // begins earlier even though the wait from input readiness grows by more
    // than the improvement at the end of the phase.
    const std::vector<CalendarCohortWindow> seed{{3185033, 1000, 3189881}, {5600000, 1000, 5605000}};
    const std::vector<CalendarCohortWindow> early{{3100439, 210572, 3105287}, {5398695, 1000, 5403695}};
    EXPECT_FALSE(check_calendar_cohort_start(phase.tasks, seed, early));

    const std::vector<CalendarCohortWindow> delayed{{3190033, 210572, 3194881}, early[1]};
    const auto rejected = check_calendar_cohort_start(phase.tasks, seed, delayed);
    ASSERT_TRUE(rejected);
    EXPECT_STREQ(rejected->reason, "lane_contention_exceeds_gain");
    EXPECT_EQ(rejected->task, 0U);
}

TEST(CalendarPhases, CohortGuardUsesAggregateStartAndCompletionAndTracksLastCompletionTask) {
    const auto phase = wave_phase({mix_wave(2, {}, true), mix_wave(2, {}, true)});
    const std::vector<CalendarCohortWindow> seed{{100, 8, 160}, {500, 10, 560}};
    EXPECT_FALSE(check_calendar_cohort_start(phase.tasks, seed, {{103, 11, 163}, {460, 10, 520}}));

    // When task 0 has the largest individual completion delta (+200) while task 1
    // causes the final completion to regress (500 -> 501), last_completion_regressed
    // must attribute task 1, whereas sum_completion_regressed attributes task 0.
    const std::vector<CalendarCohortWindow> tail_seed{{50, 0, 100}, {450, 0, 500}};
    const auto last = check_calendar_cohort_start(phase.tasks, tail_seed, {{250, 0, 300}, {451, 0, 501}});
    ASSERT_TRUE(last);
    EXPECT_STREQ(last->reason, "last_completion_regressed");
    EXPECT_EQ(last->task, 1U);

    const auto sum_done = check_calendar_cohort_start(phase.tasks, tail_seed, {{250, 0, 300}, {449, 0, 499}});
    ASSERT_TRUE(sum_done);
    EXPECT_STREQ(sum_done->reason, "sum_completion_regressed");
    EXPECT_EQ(sum_done->task, 0U);

    const auto sum_start = check_calendar_cohort_start(phase.tasks, seed, {{140, 8, 180}, {480, 10, 540}});
    ASSERT_TRUE(sum_start);
    EXPECT_STREQ(sum_start->reason, "sum_start_regressed");
    EXPECT_EQ(sum_start->task, 0U);

    const auto three = wave_phase({mix_wave(2, {}, true), mix_wave(2, {}, true), mix_wave(2, {}, true)});
    const std::vector<CalendarCohortWindow> three_seed{{50, 0, 100}, {250, 0, 300}, {450, 0, 500}};
    const auto max_done =
        check_calendar_cohort_start(three.tasks, three_seed, {{60, 0, 120}, {210, 0, 260}, {440, 0, 490}});
    ASSERT_TRUE(max_done);
    EXPECT_STREQ(max_done->reason, "max_completion_regression_exceeds_gain");
    EXPECT_EQ(max_done->task, 0U);
}

TEST(CalendarPhases, AutoTrainingUsesSubmissionForSynchronizedMix) {
    for (const auto &variant : calendar_training_variants) {
        EXPECT_STRNE(variant.name, "split_independent_waves");
        EXPECT_EQ(calendar_allows_training_variant(variant.name, true), std::string_view(variant.name) == "submission");
        EXPECT_TRUE(calendar_allows_training_variant(variant.name, false));
    }
    EXPECT_FALSE(calendar_allows_training_variant("measured_vector_lanes", true));
    EXPECT_TRUE(calendar_allows_training_variant("measured_vector_lanes", false));
}

TEST(CalendarPhases, CrossPhaseScoringRespectsSynchronizedMixCandidatePolicy) {
    using namespace calendar_phase_detail;
    constexpr uint32_t clusters = 2;
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0};
    const int32_t unused[] = {0};
    ASSERT_EQ(build_graph_template(shapes, 1, offsets, unused, 0, 3, &body).status, TemplateStatus::OK);

    // Phase 0: Task 0 (full MIX) -> Task 1 (4-block Vector, block 0 slow).
    // Graph 0: Task 2 (depends on Task 1).
    // Phase 2: Task 3 (movable 4-block Vector depending only on Task 0; blocks 0 and 3 slow)
    //          + Task 4 (Cube depending on Graph 0).
    // Moving Task 3 into Phase 0 only wins under LONGEST_OUTPUT_FIRST (wait_aware / vector_4);
    // under cold or guarded submission, blocks collide on the slow lane and regress Phase 0.
    std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {0}, {2}};
    auto build_outer = [&](bool sync_mix) {
        std::vector<TaskInput> outer(5);
        for (size_t i = 0; i < outer.size(); ++i) {
            outer[i].fanin_count = static_cast<int32_t>(fanins[i].size());
            outer[i].fanin_ids = fanins[i].empty() ? nullptr : fanins[i].data();
            outer[i].barrier_resources_available = true;
        }
        // Task 0: full MIX (sync or non-sync).
        outer[0].is_mix = true;
        outer[0].active_mask = 7;
        outer[0].block_num = clusters;
        outer[0].subtask_count = 3;
        outer[0].sync_start = sync_mix;
        // Task 1: 4-block Vector.
        outer[1].core_type_index = 1;
        outer[1].active_mask = 2;
        outer[1].block_num = 2 * clusters;
        outer[1].subtask_count = 1;
        // Task 2: Graph invocation.
        outer[2].graph_invocation = 0;
        outer[2].active_mask = 1;
        outer[2].block_num = 1;
        outer[2].subtask_count = 1;
        // Task 3: movable 4-block Vector depending only on Task 0.
        outer[3].core_type_index = 1;
        outer[3].active_mask = 2;
        outer[3].block_num = 2 * clusters;
        outer[3].subtask_count = 1;
        // Task 4: Cube depending on Graph 0.
        outer[4].active_mask = 1;
        outer[4].block_num = 1;
        outer[4].subtask_count = 1;
        return outer;
    };

    const GraphInvocationInput invocation{2, 0};
    const GraphPlanInput graph{&body, 1, &invocation, 1};
    const std::vector<CalendarRowCost> phase0_costs{
        {1000, 0}, {1000, 0}, {1000, 0}, {1000, 0}, {1000, 0}, {1000, 0}, {100000, 0}, {1000, 0}, {1000, 0}, {1000, 0},
    };
    const std::vector<CalendarRowCost> phase2_costs{
        {100000, 0}, {1000, 0}, {1000, 0}, {100000, 0}, {50000, 0},
    };

    // With sync_start=false, wait_aware/vector_4 are allowed and move Task 3 to Phase 0.
    {
        const auto outer = build_outer(false);
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
        ASSERT_EQ(phases.size(), 3U);
        std::vector<std::vector<CalendarRowCost>> task_costs;
        std::vector<uint32_t> positions;
        compute_single_rank_ordinary_placement(
            outer, phases, graph, clusters, {phase0_costs, phase2_costs}, {nullptr, nullptr}, &task_costs, &positions
        );
        ASSERT_FALSE(positions.empty());
        EXPECT_EQ(positions[3], 0U);
    }

    // With sync_start=true, wait_aware/vector_4 are disallowed; neither scoring
    // nor OuterCalendarTraining retains the move.
    {
        const auto outer = build_outer(true);
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
        ASSERT_EQ(phases.size(), 3U);
        std::vector<std::vector<CalendarRowCost>> task_costs;
        std::vector<uint32_t> positions;
        compute_single_rank_ordinary_placement(
            outer, phases, graph, clusters, {phase0_costs, phase2_costs}, {nullptr, nullptr}, &task_costs, &positions
        );
        EXPECT_TRUE(positions.empty());

        auto cache = std::make_shared<CalendarCache>();
        OuterCalendarTraining training;
        training.cache = cache;
        training.outer_hash = 0x5150ULL;
        training.cluster_count = clusters;
        training.copy_outer_graph(outer, graph, phases);
        std::vector<std::vector<CalendarTiming>> timings(2);
        std::vector<const void *> timing_ptrs;
        const std::array<const std::vector<CalendarRowCost> *, 2> slot_costs{&phase0_costs, &phase2_costs};
        for (size_t s = 0; s < 2; ++s) {
            const auto &phase = phases[training.ordinary_phase_indices[s]];
            auto baseline = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, baseline.get(), {.stable_mix_blocks = true}));
            timings[s].resize(baseline->logical_row_by_packed.size());
            for (size_t i = 0; i < timings[s].size(); ++i) {
                const auto row = baseline->logical_row_by_packed[i];
                timings[s][i].start = 1000 + row * 100;
                timings[s][i].end = timings[s][i].start + (*slot_costs[s])[row].occupancy_cycles;
            }
            training.baselines.push_back(std::move(baseline));
            timing_ptrs.push_back(timings[s].data());
        }
        HostApiOps ops{};
        ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
            std::memcpy(dest, src, bytes);
            return 0;
        };
        const HostApi api(nullptr, 0, 0, &ops);
        training.finish(api, timing_ptrs);

        ASSERT_EQ(cache->outer_calendars.size(), 1U);
        const auto &published = cache->outer_calendars.at(0x5150ULL).plan;
        ASSERT_NE(published, nullptr);
        EXPECT_TRUE(published->positions.empty());
        EXPECT_STRNE(published->variant, "phase_placed");
    }
}

TEST(CalendarPhases, CrossPhaseFinalReevaluationRequiresStrictPublishableImprovement) {
    using namespace calendar_phase_detail;
    constexpr uint32_t clusters = 2;
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0};
    const int32_t unused[] = {0};
    ASSERT_EQ(build_graph_template(shapes, 1, offsets, unused, 0, 3, &body).status, TemplateStatus::OK);

    HostApiOps ops{};
    ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
        std::memcpy(dest, src, bytes);
        return 0;
    };
    const HostApi api(nullptr, 0, 0, &ops);

    // Phase 2 holds five independent Cube tasks (20k, 30k, 20k, 30k, 20k) whose cold
    // round-robin placement balances at 60k across two Cube lanes, while LPT screening
    // scores 70k and prefers moving the movable 20k task into Phase 0.
    // Case 1 (rejected): Phase 0 already has two 15k Cube tasks (15k -> 30k with the move),
    // so screening returns a non-empty migration but final boundary-inclusive re-evaluation
    // sees 80k vs 75k and keeps the original layout.
    // Case 2 (accepted): Phase 0 has a single 20k Cube task (20k -> 20k with the move),
    // so final re-evaluation sees a strict improvement (70k vs 80k) and publishes phase_placed.
    for (const bool strictly_better : {false, true}) {
        SCOPED_TRACE(strictly_better ? "strictly_better_publishes_phase_placed" : "worse_rebuilt_keeps_original");
        std::vector<std::vector<int32_t>> fanins;
        uint32_t shell_id = 0;
        uint32_t movable_id = 0;
        std::vector<CalendarRowCost> phase0_costs;
        if (strictly_better) {
            fanins = {{}, {0}, {1}, {1}, {1}, {1}, {}};
            shell_id = 1;
            movable_id = 6;
            phase0_costs = {{20000, 0}};
        } else {
            fanins = {{}, {}, {0, 1}, {2}, {2}, {2}, {2}, {}};
            shell_id = 2;
            movable_id = 7;
            phase0_costs = {{15000, 0}, {15000, 0}};
        }
        const std::vector<CalendarRowCost> phase2_costs{
            {20000, 0}, {30000, 0}, {20000, 0}, {30000, 0}, {20000, 0},
        };
        std::vector<TaskInput> outer(fanins.size());
        for (size_t i = 0; i < outer.size(); ++i) {
            outer[i].active_mask = 1;
            outer[i].block_num = 1;
            outer[i].subtask_count = 1;
            outer[i].fanin_count = static_cast<int32_t>(fanins[i].size());
            outer[i].fanin_ids = fanins[i].empty() ? nullptr : fanins[i].data();
            outer[i].barrier_resources_available = true;
        }
        outer[shell_id].graph_invocation = 0;

        const GraphInvocationInput invocation{shell_id, 0};
        const GraphPlanInput graph{&body, 1, &invocation, 1};
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
        ASSERT_EQ(phases.size(), 3U);

        // Verify initial screening produces a non-empty migration in both cases.
        std::vector<std::shared_ptr<const CalendarPlan>> initial_plans(2);
        const std::array<const std::vector<CalendarRowCost> *, 2> slot_costs{&phase0_costs, &phase2_costs};
        const std::array<uint32_t, 2> slots{0U, 2U};
        for (size_t s = 0; s < 2; ++s) {
            auto baseline = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(
                build_static_calendar(phases[slots[s]].tasks, clusters, {}, baseline.get(), {.stable_mix_blocks = true})
            );
            PhaseOptimizationResult opt;
            ASSERT_TRUE(optimize_sampled_phase(
                phases[slots[s]], clusters, baseline, *slot_costs[s], nullptr, false, 0x5200ULL + s,
                std::chrono::steady_clock::now(), &opt
            ));
            initial_plans[s] = std::move(opt.selected);
        }
        std::vector<std::vector<CalendarRowCost>> task_costs;
        std::vector<uint32_t> screened_positions;
        compute_single_rank_ordinary_placement(
            outer, phases, graph, clusters, {phase0_costs, phase2_costs}, initial_plans, &task_costs,
            &screened_positions
        );
        ASSERT_FALSE(screened_positions.empty());
        EXPECT_EQ(screened_positions[movable_id], 0U);

        auto cache = std::make_shared<CalendarCache>();
        OuterCalendarTraining training;
        training.cache = cache;
        training.outer_hash = strictly_better ? 0x5252ULL : 0x5251ULL;
        training.cluster_count = clusters;
        training.copy_outer_graph(outer, graph, phases);
        std::vector<std::vector<CalendarTiming>> timings(2);
        std::vector<const void *> timing_ptrs;
        for (size_t s = 0; s < 2; ++s) {
            const auto &phase = phases[training.ordinary_phase_indices[s]];
            auto baseline = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, baseline.get(), {.stable_mix_blocks = true}));
            timings[s].resize(baseline->logical_row_by_packed.size());
            for (size_t i = 0; i < timings[s].size(); ++i) {
                const auto row = baseline->logical_row_by_packed[i];
                timings[s][i].start = 1000 + row * 100;
                timings[s][i].end = timings[s][i].start + (*slot_costs[s])[row].occupancy_cycles;
            }
            training.baselines.push_back(std::move(baseline));
            timing_ptrs.push_back(timings[s].data());
        }
        training.finish(api, timing_ptrs);

        ASSERT_EQ(cache->outer_calendars.size(), 1U);
        const auto &published = cache->outer_calendars.at(training.outer_hash).plan;
        ASSERT_NE(published, nullptr);
        ASSERT_EQ(published->ordinary_plans.size(), 2U);
        if (strictly_better) {
            ASSERT_FALSE(published->positions.empty());
            EXPECT_EQ(published->positions[movable_id], 0U);
            EXPECT_STREQ(published->variant, "phase_placed");
            EXPECT_EQ(published->ordinary_plans[0]->rows.size(), phase0_costs.size() + 1U);
            EXPECT_EQ(published->ordinary_plans[1]->rows.size(), phase2_costs.size() - 1U);
        } else {
            EXPECT_TRUE(published->positions.empty());
            EXPECT_STRNE(published->variant, "phase_placed");
            EXPECT_EQ(published->ordinary_plans[0]->rows.size(), phase0_costs.size());
            EXPECT_EQ(published->ordinary_plans[1]->rows.size(), phase2_costs.size());
        }
    }
}

TEST(CalendarPhases, BindingLengthStopsAtEachWorkerAndPreservesWaitAndJoinData) {
    constexpr uint32_t count = CALENDAR_WINDOW_SIZE + 2;
    std::vector<Wave> waves(count, mix_wave(2, {}, true));
    for (uint32_t i = 1; i < count; ++i)
        waves[i].inputs.push_back(static_cast<int32_t>(i - 1));
    const auto phase = wave_phase(std::move(waves));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, count, 2, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.range_count, 6U);
    for (uint32_t worker = 0; worker < header.range_count; ++worker) {
        const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
        ASSERT_EQ(range.row_count, count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto offset = range.rows_offset + i * sizeof(CalendarExecutionRow);
            const auto row =
                calendar_resolve_row(image.load<CalendarExecutionRow>(offset), offset, range.binding_offset);
            EXPECT_EQ(calendar_window_length(row), std::min(count - i, CALENDAR_WINDOW_SIZE));
        }
    }
    CalendarExecutionRow waited{};
    waited.wait_count = 1;
    waited.flags = CALENDAR_EXEC_PACED_WAIT;
    EXPECT_EQ(calendar_window_length(waited), 0U);
    CalendarExecutionRow follower{};
    follower.mix_delta = (12U << CALENDAR_JOIN_PAYLOAD_SHIFT) | 2U;
    EXPECT_TRUE(calendar_can_bind(follower));
    follower.flags |= CALENDAR_EXEC_WINDOW;
    follower.mix_delta |= 3U << CALENDAR_WINDOW_SHIFT;
    const auto relocated = calendar_resolve_row(follower, 128, 256);
    EXPECT_EQ(calendar_window_length(relocated), 4U);
    EXPECT_EQ(relocated.mix_delta & UINT16_MAX, (12U << CALENDAR_JOIN_PAYLOAD_SHIFT) | 2U);
    follower.flags = 0;
    EXPECT_FALSE(calendar_can_bind(follower));
}

TEST(CalendarPhases, CubeLateReleaseWithoutAnEntryIsNotAMixPrefix) {
    EXPECT_TRUE(calendar_can_defer_mix_exit(CALENDAR_CUBE_LATE_RELEASE, true, false));
    EXPECT_FALSE(calendar_can_defer_mix_exit(CALENDAR_MIX_PREFIX, false, false));
    EXPECT_FALSE(calendar_can_defer_mix_exit(CALENDAR_MIX_PREFIX | 1U, true, false));
    EXPECT_FALSE(calendar_can_defer_mix_exit(0, true, true));
}

TEST(CalendarPhases, FullMixExitOverlapsPreparationOnlyWithinTheBoundWindow) {
    for (uint32_t count : {3U, 12U, 13U, 14U}) {
        SCOPED_TRACE(count);
        std::vector<Wave> waves(count, mix_wave(2, {}, true));
        for (uint32_t i = 1; i < count; ++i)
            waves[i].inputs.push_back(static_cast<int32_t>(i - 1));
        const auto phase = wave_phase(std::move(waves));
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, &plan));
        CalendarEventCosts costs{};
        costs.row_prepare_cycles = 10;
        costs.barrier_exit_cycles = 50;
        uint64_t cycles = 0;
        ASSERT_TRUE(evaluate_calendar_protocol(phase, 2, plan, {}, costs, &cycles, true));
        // Each call occupies one cycle. A MIX exit hides the next preparation
        // unless the lane must first acquire it to start a new window.
        EXPECT_EQ(cycles, count + (count - 1) * 50 + (count > 12 ? 20 : 10));
    }
}

TEST(CalendarPhases, PreparedMixSuccessorStaysOutsideTheWindowAfterASoftwareJoin) {
    std::vector<Wave> waves(15, mix_wave(2, {}, true));
    waves[1].sync_start = false;
    for (int i = 2; i < 15; ++i)
        waves[i].inputs.push_back(i - 1);
    const auto phase = wave_phase(std::move(waves));
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, &plan));
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_ordinary_calendar(phase, plan, 2, prepared));
    // The Cube leader interprets t1's arrival list and prepares t2 before
    // acquiring the MIX release. The encoded length at t2 is never consumed.
    ASSERT_EQ(plan.indices[1], 15U);
    ASSERT_EQ(calendar_window_length(prepared.row(1)), 0U);
    ASSERT_EQ(calendar_window_length(prepared.row(2)), 12U);
    CalendarEventCosts costs{};
    costs.row_prepare_cycles = 10;
    costs.barrier_exit_cycles = 50;
    uint64_t cycles = 0;
    ASSERT_TRUE(evaluate_calendar_protocol(phase, 2, plan, {}, costs, &cycles, true, &prepared));
    // Only t0, t1 and the Vector window boundary at t13 pay preparation.
    // Cube t13 can still overlap the preparation of t14 with its exit.
    EXPECT_EQ(cycles, 15 + 13 * 50 + 3 * 10);
}

TEST(CalendarPhases, FullMixCutRejectsATaskWithBlocksOnBothSides) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {1}};
    auto tasks = cube_tasks(fanins);
    for (auto &task : tasks) {
        task.active_mask = 7;
        task.is_mix = true;
        task.subtask_count = 3;
    }
    tasks[0].block_num = tasks[1].block_num = 2;
    tasks[1].barrier_resources_available = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    const auto &phase = phases.front();
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(phase.tasks, clusters, {}, &shape));
    calendar_detail::PlacementState placement{
        std::vector<std::vector<calendar_detail::PackedRow>>(3 * clusters), std::vector<uint64_t>(3 * clusters), {}
    };
    for (const auto [task, block, cluster] :
         std::array<std::array<uint32_t, 3>, 5>{{{0, 0, 0}, {1, 0, 0}, {1, 1, 1}, {0, 1, 1}, {2, 0, 0}}})
        calendar_detail::append_block(
            &placement, clusters, phase.tasks[task], shape.tasks[task], task, block, {cluster, 7}, 0, {}
        );
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(calendar_detail::pack(placement, phase.tasks, shape.row_count, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, tasks.size(), clusters, &image));
    EXPECT_EQ(image.load<CalendarRangeHeader>(0).barrier_count, 0U);
}

// Each group has three candidate entries. Putting task 7 before the Cube entry on C1
// makes the Vector entry at task 3 conflict with it. The later Cube entry at 9 is independent.
void check_entry_cut_groups(uint32_t groups, uint32_t conflicting_groups, size_t max_checks) {
    CalendarPhase phase;
    phase.fanins.resize(10 * groups);
    std::array<std::vector<uint32_t>, 6> lanes;
    for (uint32_t group = 0; group < groups; ++group) {
        const int32_t base = 10 * group;
        phase.fanins[base + 2] = {base};
        phase.fanins[base + 3] = {base + 1};
        phase.fanins[base + 6] = {base + 4};
        phase.fanins[base + 7] = {base + 5};
        phase.fanins[base + 9] = {base + 8};
        std::array<std::vector<uint32_t>, 6> rows{{{0, 2, 4, 8, 9}, {7, 2, 9}, {1, 6, 3}, {3, 5}, {3}, {3}}};
        if (group >= conflicting_groups) std::swap(rows[1][0], rows[1][1]);
        for (size_t worker = 0; worker < lanes.size(); ++worker)
            for (auto task : rows[worker])
                lanes[worker].push_back(base + task);
    }
    phase.tasks = cube_tasks(phase.fanins);
    for (uint32_t group = 0; group < groups; ++group) {
        const auto base = 10 * group;
        for (auto task : {1, 3, 5, 6}) {
            phase.tasks[base + task].core_type_index = 1;
            phase.tasks[base + task].active_mask = 2;
        }
        for (auto task : {2, 3, 9}) {
            phase.tasks[base + task].barrier_resources_available = true;
            phase.tasks[base + task].block_num = task == 3 ? 4 : 2;
        }
    }
    range_calendar_detail::RangeCalendarTemplate table;
    table.worker_count = lanes.size();
    std::vector<uint32_t> blocks(phase.tasks.size());
    for (const auto &lane : lanes) {
        table.indexes.push_back(table.rows.size());
        for (auto task : lane)
            table.rows.push_back(
                {percounter_order_entry(task, blocks[task]++, phase.tasks[task].block_num), CALENDAR_NO_JOIN}
            );
    }
    table.indexes.push_back(table.rows.size());
    std::vector<CalendarBarrierKind> schedule;
    size_t checks = 0;
    ASSERT_TRUE(range_calendar_detail::plan_calendar_barriers(phase, phase.fanins, table, schedule, &checks));
    ASSERT_EQ(table.entry_kinds.size(), phase.tasks.size());
    for (uint32_t group = 0; group < groups; ++group) {
        SCOPED_TRACE(group);
        const auto base = group * 10;
        EXPECT_EQ(table.entry_kinds[base + 2], CalendarBarrierKind::Cube);
        EXPECT_EQ(
            table.entry_kinds[base + 3],
            group < conflicting_groups ? CalendarBarrierKind::None : CalendarBarrierKind::Vector
        );
        EXPECT_EQ(table.entry_kinds[base + 9], CalendarBarrierKind::Cube);
    }
    EXPECT_EQ(std::count(schedule.begin(), schedule.end(), CalendarBarrierKind::Cube), 2 * groups);
    EXPECT_EQ(schedule.size(), 3 * groups - conflicting_groups);
    ::testing::Test::RecordProperty("cut_order_checks", static_cast<int>(checks));
    EXPECT_GT(checks, 0U);
    EXPECT_LE(checks, max_checks);
}

TEST(CalendarPhases, ConflictFreeEntriesNeedOneFullGraphCheck) { check_entry_cut_groups(20, 0, 1); }

TEST(CalendarPhases, SparseEntryConflictsStillAdmitLongBatches) { check_entry_cut_groups(20, 1, 15); }

TEST(CalendarPhases, PeriodicEntryConflictsStayWithinTheSequentialCheckCount) {
    // One combined check followed by at most one per candidate in the sequential fallback.
    check_entry_cut_groups(20, 20, 1 + 3 * 20);
}

void check_handoff_exit_order(bool add_live_handoff) {
    constexpr uint32_t clusters = 2;
    CalendarPhase phase;
    phase.fanins = {{}, {0}, {1}, {}, {3}, {}};
    std::vector<uint32_t> masks{7, 2, 7, 1, 1, 2};
    if (add_live_handoff) {
        // t6 is a deferred side input. A full Cube t7 can hand off to MIX t8 after the prefix.
        phase.fanins.insert(phase.fanins.end(), {{2}, {6}, {6, 7}});
        masks.insert(masks.end(), {2, 1, 7});
    }
    phase.tasks = cube_tasks(phase.fanins);
    const uint64_t vector_cycles = add_live_handoff ? 64 : 4;
    std::vector<CalendarRowCost> costs;
    for (size_t i = 0; i < masks.size(); ++i) {
        auto &task = phase.tasks[i];
        task.active_mask = masks[i];
        task.is_mix = masks[i] == 7;
        task.core_type_index = masks[i] == 2 ? 1 : 0;
        task.subtask_count = __builtin_popcount(masks[i]);
        task.block_num = masks[i] == 2 ? 2 * clusters : clusters;
        task.sync_start = i >= 6;
        task.may_defer = i == 6 || i == 7;
        task.barrier_resources_available = i != 6;
        costs.insert(costs.end(), task.block_num * task.subtask_count, CalendarRowCost{i == 5 ? vector_cycles : 1, 0});
    }
    for (const auto &options : {CalendarPlacementOptions{}, ranked_calendar_options()}) {
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, &plan, options));
        // Cube lanes place t3, t4, t0, t2. The MIX join at t0 orders t4 before
        // Vector t1. The proposed t1 -> t2 handoff cannot follow the t3 exit on Cube.
        using range_calendar_detail::RangeCalendarTemplate;
        std::array<RangeCalendarTemplate, 2> layouts;
        for (size_t i = 0; i < layouts.size(); ++i) {
            phase.allow_cross_group_handoffs = i != 0;
            auto &layout = layouts[i];
            layout.worker_count = 3 * clusters;
            layout.indexes = plan.indices;
            layout.rows = plan.rows;
            layout.joins = plan.joins;
            size_t checks = 0;
            ASSERT_TRUE(
                range_calendar_detail::plan_calendar_barriers(
                    phase, plan.waits.task_fanins, layout, layout.barrier_schedule, &checks
                )
            );
            // With a live bridge the full set and then the existing cuts fail. The
            // ordinary plan accepts every compatible cut in a single check.
            EXPECT_EQ(checks, add_live_handoff && phase.allow_cross_group_handoffs ? 3U : 1U);
            EXPECT_EQ(layout.handoffs, std::vector<CalendarBarrierKind>{});
            ASSERT_EQ(layout.entry_kinds.size(), masks.size());
            EXPECT_EQ(layout.entry_kinds[2], CalendarBarrierKind::Mix);
        }
        EXPECT_EQ(layouts[0].barrier_schedule, layouts[1].barrier_schedule);
        EXPECT_EQ(layouts[0].exit_barriers, layouts[1].exit_barriers);
        EXPECT_EQ(layouts[0].entry_kinds, layouts[1].entry_kinds);
        EXPECT_EQ(layouts[0].barrier_predecessors, layouts[1].barrier_predecessors);
        EXPECT_EQ(layouts[0].aligned_entry, layouts[1].aligned_entry);
        EXPECT_EQ(layouts[0].barrier_inputs, layouts[1].barrier_inputs);
        for (size_t i = 0; i < plan.rows.size(); ++i)
            EXPECT_EQ(layouts[0].rows[i].local_join, layouts[1].rows[i].local_join);
        for (size_t i = 0; i < plan.joins.size(); ++i)
            EXPECT_EQ(layouts[0].joins[i].leader_lane, layouts[1].joins[i].leader_lane);
        EXPECT_EQ(layouts[0].barrier_waits.task_fanins, layouts[1].barrier_waits.task_fanins);
        EXPECT_EQ(layouts[0].barrier_waits.row_waits, layouts[1].barrier_waits.row_waits);
    }
}

TEST(CalendarPhases, ARejectedVectorToMixHandoffLeavesNoTaskIdOrderBetweenExits) { check_handoff_exit_order(false); }

TEST(CalendarPhases, MixedHandoffsRebuildCyclicExistingCutsWithOrdinaryWaits) { check_handoff_exit_order(true); }

bool prepare_waves(
    const CalendarPhase &phase, uint32_t clusters, PreparedOrdinaryCalendar &prepared,
    CalendarPlacementOptions options = {}
) {
    CalendarPlan plan;
    if (!build_static_calendar(phase.tasks, clusters, {}, &plan, options) ||
        !prepare_ordinary_calendar(phase, plan, clusters, prepared))
        return false;
    uint64_t cycles = 0;
    return evaluate_calendar_protocol(phase, clusters, plan, {}, {}, &cycles, true, &prepared) && cycles != 0;
}

// Place consecutive blocks starting at the given cluster (Cube/MIX) or Vector index.
// These tests need a specific lane order independent of planner heuristics.
bool prepare_fixed_waves(
    const CalendarPhase &phase, uint32_t clusters, const std::vector<uint32_t> &first,
    PreparedOrdinaryCalendar &prepared
) {
    calendar_detail::Shape shape;
    if (first.size() != phase.tasks.size() || !calendar_detail::describe(phase.tasks, clusters, {}, &shape))
        return false;
    calendar_detail::PlacementState state;
    state.workers.resize(3 * clusters);
    state.free_at.resize(3 * clusters);
    for (uint32_t id = 0; id < phase.tasks.size(); ++id) {
        const auto &task = phase.tasks[id];
        for (int32_t block = 0; block < task.block_num; ++block) {
            const auto lane = first[id] + block;
            calendar_detail::Placement place{lane, task.active_mask};
            if (task.active_mask == 2) place = {lane / 2, 2U << (lane % 2)};
            if (place.cluster >= clusters) return false;
            calendar_detail::append_block(&state, clusters, task, shape.tasks[id], id, block, place, 0, {});
        }
    }
    CalendarPlan plan;
    uint64_t cycles = 0;
    return calendar_detail::pack(state, phase.tasks, shape.row_count, &plan) &&
           prepare_ordinary_calendar(phase, plan, clusters, prepared) &&
           evaluate_calendar_protocol(phase, clusters, plan, {}, {}, &cycles, true, &prepared) && cycles != 0;
}

TEST(CalendarPhases, LocalJoinOrdinalsRelocateOnlyWhenStoredInTheTable) {
    CalendarLocalJoin join{{17, 3, 27}, 1};
    CalendarExecutionRow row{};
    row.mix_delta = calendar_inline_join(join, 1);
    ASSERT_EQ(row.mix_delta, (27U << CALENDAR_JOIN_HIGH_SHIFT) | (17U << CALENDAR_JOIN_PAYLOAD_SHIFT) | 2U);
    EXPECT_EQ(calendar_resolve_row(row, 256, 512).mix_delta, row.mix_delta);
    EXPECT_EQ(calendar_inline_join(join, 2), (3U << CALENDAR_JOIN_PAYLOAD_SHIFT) | 2U);

    join.arrive[0] = CALENDAR_JOIN_LOW_LIMIT;
    EXPECT_EQ(calendar_inline_join(join, 1), 0U);
    row.mix_delta = sizeof(CalendarLocalJoin);
    EXPECT_EQ(calendar_resolve_row(row, 256, 512).mix_delta, row.mix_delta + 256);
    join.leader_lane |= CALENDAR_JOIN_RELEASE_ONLY;
    EXPECT_EQ(calendar_inline_join(join, 1), CALENDAR_JOIN_RELEASE | 2U);
    join.arrive[1] = 1U << 29;
    EXPECT_EQ(calendar_inline_join(join, 2), 0U);
}

TEST(CalendarPhases, IdleClusterCrossesTwoPartialMixBarriersBeforeItsNextCall) {
    // Two clusters execute t1 and t2 while the third goes from t0
    // directly to t4. Its t0 exit and both t4 receives must stay ordered.
    const auto phase =
        wave_phase({mix_wave(3), mix_wave(2, {0}), mix_wave(2, {1}), mix_wave(2, {2}), mix_wave(1, {2})});
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_fixed_waves(phase, 3, {0, 0, 0, 0, 2}, prepared));
    ASSERT_EQ(prepared.layout.partial.size(), prepared.layout.rows.size());
    for (uint32_t w : {2U, 7U, 8U}) {
        const uint32_t next = prepared.layout.indexes[w] + 1;
        EXPECT_EQ(prepared.layout.partial[next].prefix, 1);
        EXPECT_EQ(prepared.layout.partial[next].entry, 2);
        EXPECT_NE(prepared.row(next).dispatch_and_barriers & CALENDAR_MIX_PREFIX, 0U);
    }
}

TEST(CalendarPhases, OnlyPassiveVectorArrivalsCanStageAcrossAMixWait) {
    constexpr uint32_t clusters = 3;
    const auto phase =
        wave_phase({mix_wave(3), mix_wave(2, {0}), mix_wave(2, {1}), mix_wave(2, {2}), mix_wave(2, {3})});
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_waves(phase, clusters, prepared, {.stable_mix_blocks = true}));
    ASSERT_EQ(prepared.layout.partial.size(), prepared.layout.rows.size());
    size_t staged = 0;
    for (size_t w = clusters; w < clusters * 3; ++w) {
        for (size_t i = prepared.layout.indexes[w]; i < prepared.layout.indexes[w + 1]; ++i) {
            const auto &cut = prepared.layout.partial[i];
            if (cut.prefix >= 0) continue;
            const auto tag = prepared.row(i).dispatch_and_barriers;
            const bool lookahead = (tag & CALENDAR_VECTOR_LOOKAHEAD) != 0;
            EXPECT_EQ(lookahead, cut.entry >= 0);
            staged += lookahead;
        }
    }
    EXPECT_GT(staged, 0U);
}

TEST(CalendarPhases, PartialVectorExitNeedsAProvenBoundaryOnEveryWorker) {
    // V0,V1 run the producer. V2,V3 can arrive after its predecessor
    // only when both following tasks depend on that producer. C0 can
    // then use V0's local exit instead of reading the global counter.
    for (bool independent : {false, true}) {
        SCOPED_TRACE(independent);
        auto phase = wave_phase(
            {vector_wave(2), vector_wave(2, {0}), vector_wave(3, {1}), vector_wave(1, {independent ? 0 : 1}),
             cube_wave(1, {1})}
        );
        phase.tasks[4].barrier_resources_available = false;
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_fixed_waves(phase, 2, {2, 0, 0, 3, 0}, prepared));
        const auto &layout = prepared.layout;
        if (independent) {
            EXPECT_TRUE(layout.partial.empty());
            EXPECT_NE(prepared.row(0).wait_count, 0U);
            EXPECT_FALSE(layout.barrier_waits.task_fanins[2].empty());
        } else {
            ASSERT_EQ(layout.partial.size(), prepared.layout.rows.size());
            const auto follower = prepared.row(0);
            EXPECT_TRUE(prepared.uses_cluster_input_share);
            EXPECT_NE(follower.flags & CALENDAR_EXEC_INPUT_FOLLOWER, 0U);
            EXPECT_EQ(follower.wait_count, 0U);
            EXPECT_EQ(follower.mix_delta, (CALENDAR_RELAY_EXIT_SLOT << CALENDAR_RELAY_SLOT_SHIFT) | 1U);
            EXPECT_EQ(calendar_resolve_row(follower, 256, 512).mix_delta, follower.mix_delta);
            for (uint32_t row : {1, 3, 5, 7}) {
                EXPECT_EQ(layout.partial[row].exit, 1);
                EXPECT_NE(prepared.row(row).flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
            }
            EXPECT_TRUE(layout.barrier_waits.task_fanins[2].empty());
            EXPECT_TRUE(layout.barrier_waits.task_fanins[3].empty());
        }
    }
}

TEST(CalendarPhases, IndependentVectorCanFollowTheNextCutAfterASharedRelease) {
    // MIX2 -> V5 -> V2. A second V5 is independent of V2. It is
    // already eligible at the MIX2 release because it only uses t0.
    const auto phase = wave_phase(
        {mix_wave(3, {}, true), mix_wave(2, {0}, true), vector_wave(5, {1}), vector_wave(2, {2}), vector_wave(5, {0}),
         mix_wave(3, {3, 4}, true)}
    );
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_fixed_waves(phase, 3, {0, 0, 0, 4, 0, 0}, prepared));
    const auto &layout = prepared.layout;
    unsigned arrivals = 0;
    for (uint32_t i = 0; i < layout.rows.size(); ++i) {
        if (layout.partial.at(i).exit == 2 || layout.partial.at(i).entry == 2) ++arrivals;
        if (percounter_order_task_id(layout.rows[i].entry) == 3) EXPECT_EQ(prepared.row(i).wait_count, 0U);
    }
    EXPECT_EQ(arrivals, 6U);
}

TEST(CalendarPhases, TrainingPreservesGraphProtocolAndPhaseExit) {
    const auto source = wave_phase(
        {mix_wave(3, {}, true), vector_wave(5, {0}), vector_wave(2, {1}), cube_wave(2, {2}), vector_wave(1, {3}),
         cube_wave(1, {1}), vector_wave(1, {2, 5}), mix_wave(3, {2, 4, 6})}
    );
    HostGraphTemplate body;
    body.fanin_offsets.push_back(0);
    for (size_t id = 0; id < source.tasks.size(); ++id) {
        const auto &task = source.tasks[id];
        const auto blocks = static_cast<uint32_t>(task.block_num);
        body.tasks.push_back({blocks * task.subtask_count, task.active_mask, blocks, task.sync_start, false, false});
        const auto &edges = source.fanins[id];
        body.fanin_indices.insert(body.fanin_indices.end(), edges.begin(), edges.end());
        body.fanin_offsets.push_back(body.fanin_indices.size());
    }
    const GraphInvocationInput invocation{static_cast<int64_t>(source.tasks.size()), 0};
    auto outer = source.tasks;
    outer.emplace_back().graph_invocation = 0;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, {&body, 1, &invocation, 1}, &phases));
    ASSERT_EQ(phases.size(), 2U);
    for (const auto *original : std::array<const CalendarPhase *, 3>{&source, &phases[0], &phases[1]}) {
        SCOPED_TRACE(original->invocation);
        EXPECT_EQ(original->phase_exit_sync, original != &source);
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(original->tasks, 3, {}, &plan, {.stable_mix_blocks = true}));
        RangeCalendarImage image;
        image.bytes.resize(sizeof(CalendarRangeHeader));
        range_calendar_detail::RangeCalendarTemplate actual;
        ASSERT_TRUE(emit_template(image, *original, plan, 3, actual));
        GraphCalendarTraining training;
        training.copy_phase(*original);
        const auto &sample = training.phase;
        EXPECT_EQ(sample.phase_exit_sync, original->phase_exit_sync);
        EXPECT_NE(sample.tasks[1].fanin_ids, original->tasks[1].fanin_ids);
        EXPECT_EQ(sample.invocation, original->invocation);
        PreparedOrdinaryCalendar replay;
        ASSERT_TRUE(prepare_ordinary_calendar(sample, plan, 3, replay));
        EXPECT_EQ(replay.layout.collect_mask, actual.collect_mask);
        EXPECT_EQ(replay.layout.polls_task_fanins, actual.polls_task_fanins);
        EXPECT_EQ(replay.layout.completion_observers, actual.completion_observers);
        ASSERT_EQ(replay.layout.rows.size(), actual.rows.size());
        for (uint32_t i = 0; i < actual.rows.size(); ++i) {
            const auto row = image.load<CalendarExecutionRow>(actual.rows_offset + i * sizeof(CalendarExecutionRow));
            EXPECT_EQ(replay.row(i).wait_count, row.wait_count);
            EXPECT_EQ(replay.row(i).flags, row.flags);
            EXPECT_EQ(calendar_window_length(replay.row(i)), calendar_window_length(row));
        }
    }
}

TEST(CalendarPhases, VectorGateCanCollectItsOwnPartialCubeReaders) {
    // V5 releases V2 and an independent C1. V2 feeds C2, whose sole
    // Vector consumer must not hold up C1 while waiting for C2.
    auto phase = wave_phase(
        {mix_wave(3, {}, true), vector_wave(5, {0}), vector_wave(2, {1}), cube_wave(2, {2}), vector_wave(1, {3}),
         cube_wave(1, {1}), vector_wave(1, {2, 5}), mix_wave(3, {2, 4, 6})}
    );
    // A t3 Cube can be waiting for the peer's t6 publication. The local
    // DAG cannot show that edge, even when only one endpoint is marked.
    for (const auto &[anchors, resources] : {std::pair{0U, true}, {0U, false}, {1U, true}, {2U, true}, {3U, true}}) {
        SCOPED_TRACE(anchors);
        phase.tasks[3].phase_anchor = anchors & 1;
        phase.tasks[6].phase_anchor = anchors & 2;
        phase.tasks[4].barrier_resources_available = resources;
        const bool available = resources && !anchors;
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 3, prepared, {.stable_mix_blocks = true}));
        const auto &layout = prepared.layout;
        uint32_t mask = 0;
        for (uint32_t c = 0; c < 3; ++c)
            for (uint32_t i = layout.indexes[c]; i < layout.indexes[c + 1]; ++i)
                if (percounter_order_task_id(layout.rows[i].entry) == 3) mask |= 1U << c;
        ASSERT_NE(mask, 0U);
        if (layout.collect_mask.empty()) {
            ASSERT_FALSE(available);
        } else {
            ASSERT_EQ(layout.collect_mask.size(), phase.tasks.size());
            EXPECT_EQ(layout.collect_mask[3], available ? mask : 0U);
            EXPECT_EQ(layout.collect_mask[4], available ? mask : 0U);
        }
        unsigned participants = 0;
        for (uint32_t w = 0; w < layout.worker_count; ++w) {
            for (uint32_t i = layout.indexes[w]; i < layout.indexes[w + 1]; ++i) {
                const auto row = prepared.row(i);
                const auto task = percounter_order_task_id(layout.rows[i].entry);
                const bool receiver = !layout.partial.empty() && layout.partial[i].collect_cube == 3;
                if (receiver) ++participants;
                if (!(row.flags & CALENDAR_ROW_AUX)) continue;
                uint32_t action = receiver || (available && task == 3) ? CALENDAR_ROW_COLLECT : 0;
                if (receiver && (w - 3) % 2 == 0 && (mask & (1U << ((w - 3) / 2)))) action |= CALENDAR_ROW_LOCAL_CUBE;
                EXPECT_EQ(row.mix_delta & CALENDAR_ROW_ACTIONS, action);
                EXPECT_EQ(calendar_resolve_row(row, 256, 512).mix_delta, row.mix_delta);
            }
        }
        EXPECT_EQ(participants, available ? 6U : 0U);
        EXPECT_EQ(layout.polls_task_fanins[4], !available);
    }
}

TEST(CalendarPhases, VectorExitCanServeOnlyCubeReaders) {
    // V4 -> C1 -> V4. No Cube row precedes the sole consumer, so
    // only the Vector workers can participate in the producer exit.
    auto phase = wave_phase({vector_wave(4), cube_wave(1, {0}), vector_wave(4, {1})});
    phase.tasks[1].barrier_resources_available = false;
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_waves(phase, 2, prepared));
    ASSERT_EQ(prepared.layout.indexes[2], 1U);
    EXPECT_NE(prepared.row(0).flags & CALENDAR_EXEC_INPUT_FOLLOWER, 0U);
    EXPECT_EQ(prepared.row(0).wait_count, 0U);
    EXPECT_EQ(prepared.row(0).mix_delta, (CALENDAR_RELAY_EXIT_SLOT << CALENDAR_RELAY_SLOT_SHIFT) | 1U);
}

TEST(CalendarPhases, BothVectorLanesCanConsumeALocalCubeExit) {
    // C2 -> V2 -> C2. No Vector call precedes the consumer, so it
    // cannot take part in a common MIX exit. Keep sync_start unchanged.
    for (bool sync : {false, true}) {
        SCOPED_TRACE(sync);
        const auto phase = wave_phase({cube_wave(2), vector_wave(2, {0}, sync), cube_wave(2, {1})});
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 2, prepared));
        ASSERT_EQ(prepared.layout.indexes.back() - prepared.layout.indexes[2], 2U);
        for (auto i = prepared.layout.indexes[2]; i < prepared.layout.indexes.back(); ++i) {
            const auto row = prepared.row(i);
            EXPECT_EQ((row.flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0, !sync);
            EXPECT_EQ(row.wait_count, sync ? 1U : 0U);
            if (!sync) EXPECT_EQ(row.mix_delta, CALENDAR_CUBE_EXIT_TOKEN | 1U);
        }
    }
}

TEST(CalendarPhases, TerminalVectorCanFollowACubeCutBeforeAFullMix) {
    // After t2, two Cubes run t7 and the others run t4. Both t4 and
    // t8 require t3. Each t8 receiver precedes the next full MIX (t6)
    // on its lane. A synchronized t4 must retain the ordinary proof.
    // If t4 can wait for the peer's t8, t8 must still depend only on t7 and t3.
    for (const auto &[anchors, synchronized] :
         {std::pair{0U, false}, {0U, true}, {1U, false}, {2U, false}, {3U, false}}) {
        SCOPED_TRACE(anchors);
        const bool aligned = !anchors && !synchronized;
        auto phase = wave_phase(
            {mix_wave(4, {}, true), mix_wave(2, {0}, true), vector_wave(7, {1}), vector_wave(2, {2}),
             mix_wave(2, {3}, synchronized), vector_wave(2, {4}), mix_wave(4, {5}), cube_wave(2, {2}),
             vector_wave(2, {7, 3})}
        );
        phase.tasks[4].phase_anchor = anchors & 1;
        phase.tasks[8].phase_anchor = anchors & 2;
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 4, prepared, {.stable_mix_blocks = true}));
        unsigned exits = 0, followers = 0;
        for (const auto &cut : prepared.layout.partial) {
            if (cut.exit == 7) ++exits;
            if (cut.relay_source == 7) ++followers;
        }
        EXPECT_EQ(exits, aligned ? 4U : 0U);
        EXPECT_EQ(followers, aligned ? 2U : 0U);
        EXPECT_EQ(prepared.layout.polls_task_fanins[8], !aligned);
        // The two Vector lanes can share the input check through one owner.
        unsigned waits = 0;
        for (uint32_t i = 0; i < prepared.layout.rows.size(); ++i)
            if (percounter_order_task_id(prepared.layout.rows[i].entry) == 8) waits += prepared.row(i).wait_count;
        EXPECT_EQ(waits != 0, !aligned);
    }
}

TEST(CalendarPhases, VectorForkReleasesOnlyAnIndependentNarrowMix) {
    // Two MIX producers (3 and 1 clusters) and one Cube producer
    // fill a wave. V3 feeds both MIX2 and MIX5. A synchronized MIX2
    // still needs the regular admission protocol.
    for (bool sync : {false, true}) {
        SCOPED_TRACE(sync);
        const auto phase = wave_phase(
            {mix_wave(5, {}, true), mix_wave(3, {0}, true), vector_wave(9, {1}), vector_wave(3, {2}), mix_wave(3, {3}),
             vector_wave(3, {4}), mix_wave(5, {5}), mix_wave(1, {3}), vector_wave(1, {7}), mix_wave(2, {5}, sync),
             cube_wave(1, {3}), mix_wave(5, {9}, true), cube_wave(1, {2})}
        );
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 5, prepared, {.stable_mix_blocks = true}));
        const auto &layout = prepared.layout;
        unsigned observers = 0;
        for (size_t i = 0; i < layout.partial.size(); ++i) {
            if (percounter_order_task_id(layout.rows[i].entry) != 9) continue;
            if (layout.partial[i].relay_source == 5) ++observers;
            if (!sync) EXPECT_EQ(layout.rows[i].local_join, CALENDAR_NO_JOIN);
        }
        EXPECT_EQ(observers, sync ? 0U : 2U);
    }
}

TEST(CalendarPhases, SynchronizedCubeConsumersNeedProofForEveryPreviousCall) {
    // t5 uses two Cubes. One previously ran t0. Release both from
    // the Vector cut at t2 only when t0 is an ancestor of t2.
    for (bool independent : {false, true}) {
        SCOPED_TRACE(independent);
        std::vector<int32_t> inputs;
        if (!independent) inputs.push_back(0);
        const auto phase = wave_phase(
            {cube_wave(2), vector_wave(3, inputs), vector_wave(3, {1}), vector_wave(5, {2}), vector_wave(1, {2}),
             cube_wave(2, {2}, true)}
        );
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 3, prepared));
        unsigned observers = 0;
        for (uint32_t i = 0; i < prepared.layout.indexes[3]; ++i) {
            if (percounter_order_task_id(prepared.layout.rows[i].entry) != 5) continue;
            const auto row = prepared.row(i);
            EXPECT_NE(row.flags & CALENDAR_EXEC_SYNC_START, 0U);
            EXPECT_EQ((row.flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0, !independent);
            EXPECT_EQ(row.wait_count, independent ? 1U : 0U);
            ++observers;
        }
        EXPECT_EQ(observers, 2U);
    }
}

TEST(CalendarPhases, IndependentCubeTailFitsOnIdleVectorsOfANarrowerMix) {
    // A full MIX feeds three of four clusters. The independent Cube
    // branch can use the two free Vectors until the branches meet.
    for (int width : {2, 3}) {
        SCOPED_TRACE(width);
        const auto phase = wave_phase(
            {vector_wave(8), vector_wave(4, {0}), cube_wave(2, {0}), vector_wave(width, {2}), mix_wave(4, {1}),
             mix_wave(3, {4}), vector_wave(8, {5}), mix_wave(4, {3, 6})}
        );
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 4, prepared));
        const auto &layout = prepared.layout;
        int tails = 0, members = 0;
        for (uint32_t w = 0; w < layout.worker_count; ++w) {
            for (uint32_t i = layout.indexes[w]; i < layout.indexes[w + 1]; ++i) {
                const int id = percounter_order_task_id(layout.rows[i].entry);
                if (id == 3) {
                    ++tails;
                    ASSERT_GT(i, layout.indexes[w]);
                    EXPECT_EQ(percounter_order_task_id(layout.rows[i - 1].entry), width == 2 ? 4 : 0);
                    if (width == 2) EXPECT_EQ(layout.partial.at(i).exit, 5);
                } else if (id == 5) {
                    ++members;
                    if (width == 2) EXPECT_EQ(layout.rows[i].local_join, CALENDAR_NO_JOIN);
                }
            }
        }
        EXPECT_EQ(tails, width);
        EXPECT_EQ(members, 9);
    }
}

TEST(CalendarPhases, LateVectorBranchSharesAForkWithoutAddingAnInput) {
    // t1 and t2 are full sibling waves. t1 feeds MIX t3 immediately.
    // The two branches using t2 start beyond the t5 -> {t6, t7} fork.
    for (bool sync : {false, true}) {
        SCOPED_TRACE(sync);
        const auto phase = wave_phase(
            {mix_wave(3), vector_wave(6, {0}), vector_wave(6, {0}, sync), mix_wave(2, {1}), vector_wave(2, {3}),
             vector_wave(2, {4}), cube_wave(1, {5}), cube_wave(1, {5}), vector_wave(3, {2}), vector_wave(3, {2}),
             mix_wave(3, {6, 7, 8, 9}, true)}
        );
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 3, prepared, {.stable_mix_blocks = true}));
        EXPECT_EQ(phase.fanins[2], std::vector<int32_t>{0});
        unsigned vectors = 0;
        for (uint32_t worker = 3; worker < 9; ++worker) {
            for (uint32_t i = prepared.layout.indexes[worker] + 1; i < prepared.layout.indexes[worker + 1]; ++i) {
                if (percounter_order_task_id(prepared.layout.rows[i].entry) != 3) continue;
                EXPECT_EQ(percounter_order_task_id(prepared.layout.rows[i - 1].entry), sync ? 2 : 1);
                ++vectors;
            }
        }
        EXPECT_EQ(vectors, 4U);
    }
}

TEST(CalendarPhases, ConsecutiveFullVectorsReleaseOnlyAnIndependentCubeReader) {
    // t1 runs after the exit of t0. t3 may use Vector lanes before the final MIX.
    for (bool sync : {false, true}) {
        SCOPED_TRACE(sync);
        const auto phase = wave_phase(
            {vector_wave(6), vector_wave(6, {0}, sync), cube_wave(2, {1}), vector_wave(1), mix_wave(3, {2, 3}, true)}
        );
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 3, prepared, {.stable_mix_blocks = true}));
        unsigned waits = 0, relays = 0;
        const auto &layout = prepared.layout;
        for (uint32_t i = 0; i < layout.rows.size(); ++i) {
            if (percounter_order_task_id(layout.rows[i].entry) != 2) continue;
            if (!layout.partial.empty() && layout.partial[i].relay_source == 1) ++relays;
            waits += prepared.row(i).wait_count;
        }
        EXPECT_EQ(relays, sync ? 0U : 2U);
        EXPECT_EQ(waits, sync ? 2U : 0U);
    }
}

TEST(CalendarPhases, VectorWaveAfterMixCanReleaseANarrowMixBesideAnIndependentBranch) {
    // After MIX2 all six Vectors execute t2. Only two then run MIX1.
    // The other four have a side branch which does not consume t2.
    for (bool sync : {false, true}) {
        SCOPED_TRACE(sync);
        const auto phase = wave_phase(
            {mix_wave(3, {}, true), mix_wave(2, {0}), vector_wave(6, {1}, sync), mix_wave(1, {2}), vector_wave(4, {1}),
             mix_wave(3, {3, 4}, true)}
        );
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 3, prepared, {.stable_mix_blocks = true}));
        const auto &layout = prepared.layout;
        unsigned exits = 0, relays = 0, waits = 0;
        for (uint32_t i = 0; i < layout.rows.size(); ++i) {
            if (layout.partial.at(i).exit == 2) ++exits;
            if (percounter_order_task_id(layout.rows[i].entry) != 3) continue;
            if (layout.partial.at(i).relay_source == 2) ++relays;
            waits += prepared.row(i).wait_count;
        }
        EXPECT_EQ(exits, sync ? 0U : 6U);
        EXPECT_EQ(relays, sync ? 0U : 1U);
        EXPECT_EQ(waits, sync ? 1U : 0U);
    }
}

TEST(CalendarPhases, CompleteVectorEntryCanReleaseASecondVectorWithoutADoneCredit) {
    // t2 consumes two separate inputs. All Vectors cross the same
    // entry, then only the Vector running t3 consumes t2 directly.
    const auto phase = wave_phase(
        {vector_wave(1), vector_wave(1), vector_wave(6, {0, 1}), vector_wave(1, {2}), vector_wave(5, {0}),
         mix_wave(3, {3, 4}, true)}
    );
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_waves(phase, 3, prepared, {.stable_mix_blocks = true}));
    unsigned exits = 0;
    for (uint32_t i = 0; i < prepared.layout.rows.size(); ++i) {
        if (prepared.layout.partial.at(i).exit == 2) ++exits;
        if (percounter_order_task_id(prepared.layout.rows[i].entry) == 3) EXPECT_EQ(prepared.row(i).wait_count, 0U);
    }
    EXPECT_EQ(exits, 6U);
}

void check_peer_publication(const CalendarPhase &phase) {
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_waves(phase, 3, prepared, {.stable_mix_blocks = true}));
    const auto &layout = prepared.layout;
    unsigned senders = 0, readers = 0;
    for (uint32_t i = 0; i < layout.rows.size(); ++i) {
        const auto task = percounter_order_task_id(layout.rows[i].entry);
        if (task == 2) EXPECT_EQ(prepared.row(i).flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0);
        if (task == 3) {
            EXPECT_EQ(prepared.row(i).wait_count, 1);
            ++readers;
        }
        if (task == 4) {
            EXPECT_EQ(prepared.row(i).flags & CALENDAR_EXEC_BARRIER_RECEIVE, 0);
            ++senders;
        }
    }
    EXPECT_EQ(readers, 1U);
    EXPECT_EQ(senders, 5U);
}

TEST(CalendarPhases, RecordedGraphKeepsPeerPublicationIndependentOfFullVectorExit) {
    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    std::vector<char> heap(4096);
    std::vector<std::byte> staging(65536);
    auto state =
        make_graph_host_state({staging.data(), staging.size(), sizeof(GraphImageHeader), GRAPH_IMAGE_OBJECT_ALIGN});
    ASSERT_NE(state, nullptr);
    OrchestratorState orch{};
    ASSERT_TRUE(orch.init(sm->sm_base, heap.data(), heap.size(), CHIP_DEFAULT_GRAPH_TASKS));
    orch.graph_host_state = state.get();
    orch.begin_scope();
    GraphTaskArgs args;
    const auto graph = orch.graph_begin(1, args);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, args));
    const auto submit = [&](int blocks, const TaskId *inputs, int count, bool anchor = false) {
        CoreTaskArgs task;
        task.launch_spec.set_phase_anchor(anchor);
        task.launch_spec.set_block_num(blocks);
        if (count) task.set_dependencies(inputs, count);
        return orch.submit_task(MixedKernels{INVALID_KERNEL_ID, 0, INVALID_KERNEL_ID}, task).task_id();
    };
    const TaskId roots[] = {submit(1, nullptr, 0), submit(1, nullptr, 0)};
    const auto wave = submit(6, roots, 2, true);
    const TaskId branches[] = {submit(1, &wave, 1), submit(5, roots, 1, true)};
    CoreTaskArgs join;
    join.launch_spec.set_block_num(3);
    join.launch_spec.set_require_sync_start(true);
    join.set_dependencies(branches, 2);
    ASSERT_TRUE(orch.submit_task(MixedKernels{1, 2, 2}, join).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());
    const auto images = graph_host_images(*state);
    ASSERT_EQ(images.size(), 1U);
    ASSERT_NE(images[0].object_offset, GRAPH_NO_OBJECT_OFFSET);
    const GraphImageView view{staging.data(), static_cast<uint32_t>(staging.size())};
    GraphImageValue object{};
    object.image_offset = images[0].object_offset + sizeof(GraphImageHeader);
    ASSERT_TRUE(view.load(object.image_offset, &object.graph));
    HostGraphTemplate body;
    ASSERT_EQ(read_graph_template(view, object, 9, &body).status, TemplateStatus::OK);
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(calendar_phase_detail::build_graph_phase(body, 0, phases));
    const auto &phase = phases.front();
    ASSERT_EQ(phase.tasks.size(), 6U);
    for (size_t i = 0; i < phase.tasks.size(); ++i)
        EXPECT_EQ(phase.tasks[i].phase_anchor, i == 2 || i == 4) << i;
    check_peer_publication(phase);
    arena.release();
}

TEST(CalendarPhases, IndependentPeerPublisherCanProceedPastAnAnchoredVectorWave) {
    // One t2 block can wait for the peer's t4. Only t3 needs all six t2 blocks.
    for (unsigned anchors : {1U, 2U, 3U}) {
        SCOPED_TRACE(anchors);
        auto phase = wave_phase(
            {vector_wave(1), vector_wave(1), vector_wave(6, {0, 1}), vector_wave(1, {2}), vector_wave(5, {0}),
             mix_wave(3, {3, 4}, true)}
        );
        phase.tasks[2].phase_anchor = (anchors & 1) != 0;
        phase.tasks[4].phase_anchor = (anchors & 2) != 0;
        check_peer_publication(phase);
    }
}

TEST(CalendarPhases, PartialVectorReleaseBypassesOnlyOrderedLocalJoins) {
    for (bool independent : {false, true}) {
        SCOPED_TRACE(independent);
        // On C0, t0 must precede the Vector producer t2. Otherwise the
        // independent Cube call must keep its ordinary admission path.
        std::vector<int32_t> inputs;
        if (!independent) inputs.push_back(0);
        auto phase = wave_phase(
            {cube_wave(1), vector_wave(2, inputs), vector_wave(2, {1}), mix_wave(1, {2}), vector_wave(2, {2})}
        );
        phase.tasks[0].barrier_resources_available = phase.tasks[3].barrier_resources_available = false;
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_fixed_waves(phase, 2, {0, 2, 0, 0, 2}, prepared));
        const auto &layout = prepared.layout;
        ASSERT_FALSE(layout.partial.empty());
        ASSERT_EQ(layout.partial[2].exit, 2);
        EXPECT_EQ(layout.rows[1].local_join, independent ? 0U : CALENDAR_NO_JOIN);
        EXPECT_EQ(layout.rows[3].local_join, layout.rows[1].local_join);
        EXPECT_EQ(layout.rows[5].local_join, layout.rows[1].local_join);
        EXPECT_EQ((prepared.row(1).flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0, !independent);
        EXPECT_EQ(layout.barrier_waits.task_fanins[3].empty(), !independent);
    }
}

TEST(CalendarPhases, ARejectedCutDistinguishesAnEmptyScheduleFromACyclicLayout) {
    for (const bool cyclic_without_cut : {false, true}) {
        SCOPED_TRACE(cyclic_without_cut);
        CalendarPhase phase;
        phase.fanins = {{}, {0}, {}, {2}, {3}};
        if (cyclic_without_cut) phase.fanins[2] = {1};
        phase.tasks = cube_tasks(phase.fanins);
        phase.tasks[1].barrier_resources_available = true;
        phase.tasks[1].block_num = 2;
        phase.tasks[3].active_mask = 2;
        phase.tasks[3].core_type_index = 1;

        // The entry at t1 would join its two blocks. C0:t1 -> t2 -> V0:t3 ->
        // C1:t4 must finish before C1:t1. A data edge t1 -> t2 alone also closes that cycle.
        range_calendar_detail::RangeCalendarTemplate table;
        table.worker_count = 6;
        table.indexes = {0, 3, 5, 6, 6, 6, 6};
        std::vector<uint32_t> next_block(phase.tasks.size());
        for (const uint32_t id : {0, 1, 2, 4, 1, 3}) {
            const uint32_t block = next_block[id]++;
            table.rows.push_back({percounter_order_entry(id, block, phase.tasks[id].block_num), CALENDAR_NO_JOIN});
        }
        size_t checks = 0;
        EXPECT_EQ(
            range_calendar_detail::plan_calendar_barriers(phase, phase.fanins, table, table.barrier_schedule, &checks),
            !cyclic_without_cut
        );
        EXPECT_TRUE(table.barrier_schedule.empty());
        EXPECT_LE(checks, 3U);
        EXPECT_GE(checks, 2U);
    }
}

TEST(CalendarPhases, FullCubeBarrierKeepsDeferredAndIndependentInputs) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}};
    for (const bool producer_may_defer : {false, true}) {
        SCOPED_TRACE(producer_may_defer);
        auto tasks = cube_tasks(fanins);
        tasks[0].may_defer = producer_may_defer;
        tasks[0].block_num = tasks[2].block_num = clusters;
        tasks[0].sync_start = tasks[2].sync_start = true;
        tasks[0].barrier_resources_available = true;
        tasks[1].core_type_index = 1;
        tasks[1].active_mask = 2;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
        const auto header = image.load<CalendarRangeHeader>(0);
        ASSERT_EQ(header.barrier_count, 1U);
        EXPECT_EQ(header.has_deferred_tasks, producer_may_defer);
        EXPECT_EQ(image.load<CalendarBarrierKind>(header.barrier_kinds_offset), CalendarBarrierKind::Cube);
        struct Tables {
            PercounterControl control{};
            std::array<PercounterCounter, 3> counters{};
        } tables;
        PercounterLayout layout{};
        layout.task_count = tasks.size();
        layout.counters_offset = offsetof(Tables, counters);
        std::vector<uint64_t> slots(header.notify_slots_count);
        for (size_t i = 0; i < slots.size(); ++i)
            slots[i] = 0x1000 + i * 32;
        ASSERT_TRUE(bind_range_calendar(image, layout, &tables, slots));

        for (uint32_t worker = 0; worker < clusters; ++worker) {
            const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
            ASSERT_EQ(range.row_count, 2U);
            const auto producer = image.load<CalendarExecutionRow>(range.rows_offset);
            EXPECT_NE(producer.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
            const auto consumer = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
            EXPECT_NE(producer.flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
            EXPECT_EQ(consumer.flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
            EXPECT_EQ(consumer.wait_count, 1U);
            const auto dispatch = image.load<CalendarDispatch>(
                range.binding_offset + calendar_dispatch_offset(consumer.dispatch_and_barriers)
            );
            const auto independent = image.load<CalendarWait>(range.binding_offset + dispatch.waits_offset);
            const auto &independent_counter = tables.counters[1];
            EXPECT_EQ(independent.read_cmd, independent_counter.completion_notify_address | CALENDAR_WAIT_NOTIFY);
            EXPECT_EQ(independent.target, independent_counter.completion_notify_target);
            const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
            EXPECT_EQ(extra.may_defer, 0U);
            EXPECT_EQ(extra.barrier_defer_wait_count, producer_may_defer);
            if (producer_may_defer) {
                ASSERT_NE(extra.barrier_defer_wait_offset, 0U);
                const auto deferred = image.load<CalendarWait>(extra.barrier_defer_wait_offset);
                EXPECT_EQ(deferred.read_cmd, CALENDAR_WAIT_GM_TARGET);
                EXPECT_EQ(deferred.target, clusters);
            } else {
                EXPECT_EQ(extra.barrier_defer_wait_offset, 0U);
            }
            EXPECT_EQ(tables.counters[0].completion_notify_address, 0U);
            EXPECT_EQ(
                image
                    .load<CalendarDispatch>(
                        range.binding_offset + calendar_dispatch_offset(producer.dispatch_and_barriers)
                    )
                    .done_add_cmd,
                0U
            );
        }
    }
}

TEST(CalendarPhases, FullCubeBarrierKeepsCreditsForConsumerOutsideItsGroup) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].block_num = tasks[1].block_num = clusters;
    tasks[0].sync_start = tasks[1].sync_start = true;
    tasks[0].barrier_resources_available = true;
    tasks[2].active_mask = 2;
    tasks[2].core_type_index = 1;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    EXPECT_EQ(image.barrier_count, 1U);
    EXPECT_FALSE(image.barrier_only_completion[0]);
    EXPECT_NE(image.completion.tasks[0].slot, UINT32_MAX);
    const auto header = image.load<CalendarRangeHeader>(0);
    for (uint32_t worker = 0; worker < clusters; ++worker) {
        const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
        const auto producer = image.load<CalendarExecutionRow>(range.rows_offset);
        EXPECT_NE(producer.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
        EXPECT_EQ(producer.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION, 0U);
    }
}

TEST(CalendarPhases, CompletionBarrierCoversConsumersBehindAnEarlierRow) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0}};
    for (const bool mix : {false, true}) {
        SCOPED_TRACE(mix);
        auto tasks = cube_tasks(fanins);
        for (auto &task : tasks) {
            task.block_num = clusters;
        }
        tasks[0].sync_start = true;
        tasks[0].barrier_resources_available = true;
        if (mix) {
            tasks[0].is_mix = true;
            tasks[0].active_mask = 7;
            tasks[0].subtask_count = 3;
        }

        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));

        auto prepared = std::make_shared<range_calendar_detail::PreparedOrdinaryCalendar>();
        ASSERT_TRUE(prepare_ordinary_calendar(phases[0], *plan, clusters, *prepared));
        plan->prepared = prepared;
        RangeCalendarImage cached;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &cached));
        for (const auto *bound : {&image, &cached}) {
            const auto header = bound->load<CalendarRangeHeader>(0);
            ASSERT_EQ(header.barrier_count, 1U);
            EXPECT_TRUE(bound->barrier_only_completion[0]);
            EXPECT_EQ(bound->completion.tasks[0].slot, UINT32_MAX);
            ASSERT_EQ(header.range_count, mix ? 3 * clusters : clusters);
            for (uint32_t worker = 0; worker < header.range_count; ++worker) {
                const auto range = bound->load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
                ASSERT_EQ(range.row_count, worker < clusters ? 3U : 1U);
                const auto producer = bound->load<CalendarExecutionRow>(range.rows_offset);
                EXPECT_NE(producer.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION, 0U);
                EXPECT_EQ(producer.flags, prepared->row(plan->indices[worker]).flags);
                for (uint32_t row = 1; row < range.row_count; ++row) {
                    const auto consumer =
                        bound->load<CalendarExecutionRow>(range.rows_offset + row * sizeof(CalendarExecutionRow));
                    EXPECT_EQ(consumer.wait_count, 0U);
                    EXPECT_EQ(consumer.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION, 0U);
                }
            }
        }
    }
}

TEST(CalendarPhases, CompletionBarrierAddsNoDeferredCheckForAnImpliedEdge) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0, 1}};
    auto tasks = cube_tasks(fanins);
    for (auto &task : tasks) {
        task.block_num = clusters;
        task.sync_start = true;
    }
    tasks[0].barrier_resources_available = true;
    tasks[0].may_defer = true;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));

    const auto consumer = std::find_if(image.extras.begin(), image.extras.end(), [](const auto &extra) {
        return extra.global_task == 2;
    });
    ASSERT_NE(consumer, image.extras.end());
    EXPECT_EQ(image.load<CalendarExecutionExtra>(consumer->offset).barrier_defer_wait_offset, 0U);
}

TEST(CalendarPhases, FullVectorBarrierCoversBothVectorLanesOfEveryCluster) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    for (auto &task : tasks) {
        task.active_mask = 2;
        task.core_type_index = 1;
        task.block_num = 2 * clusters;
        task.sync_start = true;
    }
    tasks[0].barrier_resources_available = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.barrier_count, 1U);
    EXPECT_EQ(image.load<CalendarBarrierKind>(header.barrier_kinds_offset), CalendarBarrierKind::Vector);
    ASSERT_EQ(header.range_count, 2 * clusters);
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        ASSERT_EQ(range.row_count, 2U);
        const auto producer = image.load<CalendarExecutionRow>(range.rows_offset);
        EXPECT_NE(producer.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
        const auto consumer = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
        EXPECT_EQ(consumer.wait_count, 0U);
    }
}

TEST(CalendarPhases, FullWaveCanOrderOneConsumerWhenOtherLanesAreFinished) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].block_num = clusters;
    tasks[0].sync_start = true;
    tasks[0].barrier_resources_available = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    EXPECT_EQ(image.load<CalendarRangeHeader>(0).barrier_count, 1U);
}

TEST(CalendarPhases, FullWaveChainUsesEachHardwareGroupAndRetainsTheNarrowProducer) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {2}, {3}, {4}};
    auto tasks = cube_tasks(fanins);
    const std::array<uint32_t, 6> blocks{clusters, clusters, 2 * clusters, clusters, 1, clusters};
    const std::array<uint32_t, 6> masks{1, 7, 2, 7, 3, 7};
    for (size_t task = 0; task < tasks.size(); ++task) {
        auto &input = tasks[task];
        input.block_num = blocks[task];
        input.active_mask = masks[task];
        input.subtask_count = __builtin_popcount(masks[task]);
        input.is_mix = input.subtask_count > 1;
        input.core_type_index = task == 2 ? 1 : 0;
        input.sync_start = blocks[task] > 1;
        input.barrier_resources_available = task < 4;
        input.may_defer = task < 4;
    }

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    const std::array kinds{
        CalendarBarrierKind::Mix, CalendarBarrierKind::Mix, CalendarBarrierKind::Mix, CalendarBarrierKind::Mix
    };
    ASSERT_EQ(header.barrier_count, kinds.size());
    for (uint32_t i = 0; i < kinds.size(); ++i)
        EXPECT_EQ(
            image.load<CalendarBarrierKind>(header.barrier_kinds_offset + i * sizeof(CalendarBarrierKind)), kinds[i]
        );

    std::array<uint32_t, 6> polled{};
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        for (uint32_t j = 0; j < range.row_count; ++j) {
            const uint32_t offset = range.rows_offset + j * sizeof(CalendarExecutionRow);
            const auto row = image.load<CalendarExecutionRow>(offset);
            const auto dispatch = image.load<CalendarDispatch>(
                range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
            );
            const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
            const uint32_t task = extra.task_id;
            ASSERT_LT(task, tasks.size());
            const bool receives = task == 1 || task == 3;
            EXPECT_EQ((row.flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0, receives);
            EXPECT_EQ((row.flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0, task == 1 || task == 3);
            const auto kind = receives ? CalendarBarrierKind::Mix : CalendarBarrierKind::None;
            const bool cube = (row.flags & CALENDAR_EXEC_ROLE_MASK) == 0;
            EXPECT_EQ(calendar_decode_barrier(row.dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, cube, true), kind);
            EXPECT_EQ(
                calendar_decode_barrier(
                    (row.dispatch_and_barriers >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK, cube, false
                ),
                kind
            );
            EXPECT_EQ(extra.barrier_defer_wait_offset != 0, task >= 1 && task <= 4);
            if (task == 1 || task == 3 || task == 4) {
                EXPECT_NE(row.flags & CALENDAR_EXEC_ZERO_MIX_DELTA, 0U);
                EXPECT_EQ(row.mix_delta & ~(CALENDAR_WINDOW_MASK << CALENDAR_WINDOW_SHIFT), 0U);
            }
            polled[task] += row.wait_count;
        }
    }
    EXPECT_EQ((std::array<uint32_t, 6>{0, 0, 0, 0, 0, clusters}), polled);
    EXPECT_TRUE(image.barrier_only_completion[0]);
    EXPECT_TRUE(image.barrier_only_completion[2]);
}

TEST(CalendarPhases, FullCubeToMixUsesOnlyProvenInputs) {
    constexpr uint32_t clusters = 2;
    for (const bool side_precedes_cube : {false, true}) {
        SCOPED_TRACE(side_precedes_cube);
        // The AIC-to-MIX handoff can cover both inputs when the AIV task
        // precedes the AIC task. Otherwise MIX needs an all-role entry.
        std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}};
        if (side_precedes_cube) fanins[1].push_back(0);
        auto tasks = cube_tasks(fanins);
        tasks[0].may_defer = tasks[1].may_defer = true;
        tasks[0].active_mask = 2;
        tasks[0].core_type_index = 1;
        tasks[0].block_num = 2 * clusters;
        tasks[0].sync_start = true;
        tasks[1].block_num = clusters;
        tasks[1].sync_start = true;
        tasks[1].barrier_resources_available = true;
        tasks[2].active_mask = 7;
        tasks[2].subtask_count = 3;
        tasks[2].block_num = clusters;
        tasks[2].sync_start = true;
        tasks[2].is_mix = true;
        tasks[2].barrier_resources_available = true;

        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));

        const auto header = image.load<CalendarRangeHeader>(0);
        ASSERT_EQ(header.barrier_count, 1U);
        EXPECT_EQ(
            image.load<CalendarBarrierKind>(header.barrier_kinds_offset),
            side_precedes_cube ? CalendarBarrierKind::CubeToMix : CalendarBarrierKind::Mix
        );
        ASSERT_EQ(header.range_count, 3 * clusters);
        for (uint32_t worker = 0; worker < header.range_count; ++worker) {
            const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
            ASSERT_EQ(range.row_count, 2U);
            const auto row = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
            const auto dispatch = image.load<CalendarDispatch>(
                range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
            );
            const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
            ASSERT_EQ(extra.task_id, 2U);
            ASSERT_NE(extra.barrier_defer_wait_offset, 0U);
            std::vector<uint32_t> deferred;
            for (const auto &patch : image.waits)
                if (patch.offset >= extra.barrier_defer_wait_offset &&
                    patch.offset <
                        extra.barrier_defer_wait_offset + extra.barrier_defer_wait_count * sizeof(CalendarWait)) {
                    EXPECT_EQ(patch.kind, RangeCalendarImage::WaitKind::BARRIER_DEFER);
                    deferred.push_back(patch.index);
                }
            std::sort(deferred.begin(), deferred.end());
            EXPECT_EQ(deferred, side_precedes_cube ? (std::vector<uint32_t>{1}) : (std::vector<uint32_t>{0, 1}));
            EXPECT_EQ(row.mix_delta, 0U);

            const auto role = row.flags & CALENDAR_EXEC_ROLE_MASK;
            EXPECT_EQ((row.flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0, !side_precedes_cube || role != 0);
            const auto kind = side_precedes_cube ?
                                  (role == 0 ? CalendarBarrierKind::None : CalendarBarrierKind::CubeToMix) :
                                  CalendarBarrierKind::Mix;
            EXPECT_EQ(
                calendar_decode_barrier(row.dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, role == 0, true), kind
            );
            EXPECT_EQ(row.wait_count, 0U);
        }
    }
}

TEST(CalendarPhases, SoftwareSynchronizationOrdersMixBehindSynchronousCubePredecessor) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0, 1}};
    auto tasks = cube_tasks(fanins);
    tasks[0].active_mask = 2;
    tasks[0].core_type_index = 1;
    tasks[0].block_num = 2 * clusters;
    tasks[0].may_defer = true;
    tasks[1].block_num = clusters;
    tasks[1].barrier_resources_available = true;
    tasks[2].active_mask = 7;
    tasks[2].subtask_count = 3;
    tasks[2].block_num = clusters;
    tasks[2].is_mix = true;
    tasks[2].barrier_resources_available = true;
    for (auto &task : tasks)
        task.sync_start = true;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto &phase = phases.front();
    phase.allow_cross_group_handoffs = false;
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, tasks.size(), clusters, &image));

    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.range_count, 3 * clusters);
    for (uint32_t worker = clusters; worker < header.range_count; ++worker) {
        const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
        ASSERT_EQ(range.row_count, 2U);
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
        if ((row.flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) {
            EXPECT_EQ(
                calendar_decode_barrier(row.dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, false, true),
                CalendarBarrierKind::Mix
            );
        } else {
            EXPECT_NE(row.mix_delta, 0U);
        }
    }
}

TEST(CalendarPhases, MixEntryCanAbsorbVectorExitWithAnAlreadyOrderedInput) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0, 1}};
    auto tasks = cube_tasks(fanins);
    tasks[0].block_num = clusters;
    tasks[1].active_mask = 2;
    tasks[1].core_type_index = 1;
    tasks[1].block_num = 2 * clusters;
    tasks[1].sync_start = tasks[1].barrier_resources_available = true;
    tasks[2].active_mask = 7;
    tasks[2].subtask_count = 3;
    tasks[2].block_num = clusters;
    tasks[2].is_mix = tasks[2].sync_start = tasks[2].barrier_resources_available = true;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));

    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.barrier_count, 1U);
    EXPECT_EQ(image.load<CalendarBarrierKind>(header.barrier_kinds_offset), CalendarBarrierKind::Mix);
    ASSERT_EQ(header.range_count, 3U * clusters);
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        ASSERT_EQ(range.row_count, 2U);
        const auto producer = image.load<CalendarExecutionRow>(range.rows_offset);
        EXPECT_EQ(producer.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
        const auto consumer = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
        EXPECT_NE(consumer.flags & CALENDAR_EXEC_BARRIER_RECEIVE, 0U);
        EXPECT_EQ(consumer.wait_count, 0U);
    }
}

TEST(CalendarPhases, TaskTimingSlotKeepsTheSoftwareMixRelease) {
    constexpr uint32_t clusters = 2;
    constexpr int32_t timing_slot = NUM_TASK_TIMING_SLOTS - 1;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].block_num = tasks[1].block_num = clusters;
    tasks[0].sync_start = tasks[1].sync_start = true;
    tasks[0].barrier_resources_available = true;
    tasks[1].active_mask = 7;
    tasks[1].subtask_count = 3;
    tasks[1].is_mix = true;
    tasks[1].timing_slot = timing_slot;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));

    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.barrier_count, 1U);
    EXPECT_EQ(image.load<CalendarBarrierKind>(header.barrier_kinds_offset), CalendarBarrierKind::Cube);
    EXPECT_TRUE(image.has_task_timing);
    ASSERT_EQ(header.range_count, 3 * clusters);
    for (uint32_t worker = 0; worker < header.range_count; ++worker) {
        const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
        const uint32_t expected_rows = worker < clusters ? 2U : 1U;
        ASSERT_EQ(range.row_count, expected_rows);
        const auto row =
            image.load<CalendarExecutionRow>(range.rows_offset + (expected_rows - 1) * sizeof(CalendarExecutionRow));
        const auto dispatch =
            image.load<CalendarDispatch>(range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers));
        const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
        EXPECT_EQ(extra.timing_slot, timing_slot);
        EXPECT_EQ(row.flags & CALENDAR_EXEC_BARRIER_RECEIVE, 0U);
        EXPECT_NE(row.mix_delta, 0U);
    }
}

TEST(CalendarPhases, ImageAndEventScoringRejectMismatchedWaitTableDimensions) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    const auto tasks = cube_tasks(fanins);
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    const auto &phase = phases.front();
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, tasks.size(), 1, &image));
    uint64_t cycles = 0;
    ASSERT_TRUE(evaluate_calendar_events(phase.tasks, 1, *plan, {}, {}, &cycles));

    using range_calendar_detail::CalendarWaitPlan;
    const auto expect_rejected = [&](const char *name, auto member, size_t size = 0) {
        SCOPED_TRACE(name);
        auto malformed = std::make_shared<CalendarPlan>(*plan);
        (malformed->waits.*member).resize(size);
        RangeCalendarImage rejected;
        EXPECT_FALSE(build_range_calendar({{&phase, malformed, false}}, {}, tasks.size(), 1, &rejected));
        EXPECT_FALSE(evaluate_calendar_events(phase.tasks, 1, *malformed, {}, {}, &cycles));
    };
    expect_rejected("row_waits", &CalendarWaitPlan::row_waits);
    expect_rejected("row_assignments", &CalendarWaitPlan::row_assignments);
    expect_rejected("row_input_owners", &CalendarWaitPlan::row_input_owners);
    expect_rejected("task_fanins", &CalendarWaitPlan::task_fanins);
    expect_rejected("summarized_fanins", &CalendarWaitPlan::summarized_fanins);
    expect_rejected("fused_fanin_credits", &CalendarWaitPlan::fused_fanin_credits, tasks.size() - 1);

    for (const size_t size : {size_t{0}, tasks.size()}) {
        SCOPED_TRACE(size);
        plan->waits.fused_fanin_credits.assign(size, 0);
        EXPECT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, tasks.size(), 1, &image));
        EXPECT_TRUE(evaluate_calendar_events(phase.tasks, 1, *plan, {}, {}, &cycles, true));
    }
}

TEST(CalendarPhases, RejectsMismatchedWaitTablesBeforeExtendingImage) {
    std::vector<TaskInput> tasks(1);
    tasks[0].is_mix = true;
    tasks[0].active_mask = 3;
    tasks[0].subtask_count = 2;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    ASSERT_EQ(phases.size(), 1U);
    const auto &phase = phases.front();
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, &plan));
    ASSERT_FALSE(plan.joins.empty());
    plan.waits.row_waits.clear();

    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    range_calendar_detail::RangeCalendarTemplate result;
    EXPECT_FALSE(range_calendar_detail::emit_template(image, phase, plan, 1, result));
    EXPECT_EQ(image.bytes.size(), sizeof(CalendarRangeHeader));
}

TEST(CalendarPhases, DiamondPreservesBothCounterWaits) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0}, {1, 2}};
    auto tasks = cube_tasks(fanins);
    for (const int id : {1, 2}) {
        tasks[id].core_type_index = 1;
        tasks[id].active_mask = 2;
    }
    constexpr uint32_t clusters = 4;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    const std::vector<RangeCalendarInput> inputs{{&phases[0], plan, false}};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, {}, tasks.size(), clusters, &image));
    // The diamond uses AIC0/1 and the first two Vector workers.
    EXPECT_EQ(image.range_worker_end[0], 2U);
    EXPECT_EQ(image.range_worker_end[1], clusters + 2U);
    EXPECT_TRUE(image.fused_fanins.empty());

    using namespace range_calendar_detail;
    auto prepared_plan = std::make_shared<CalendarPlan>(*plan);
    auto prepared = std::make_shared<PreparedOrdinaryCalendar>();
    const auto &phase = phases[0];
    ASSERT_TRUE(prepare_ordinary_calendar(phase, *plan, clusters, *prepared));
    prepared_plan->prepared = prepared;
    RangeCalendarImage reused;
    ASSERT_TRUE(build_range_calendar({{&phase, prepared_plan, false}}, {}, tasks.size(), clusters, &reused));
    ASSERT_EQ(reused.bytes.size(), image.bytes.size());
    EXPECT_TRUE(std::equal(reused.bytes.begin(), reused.bytes.begin() + prepared->prefix.size(), image.bytes.begin()));
    image = std::move(reused);

    struct Tables {
        PercounterControl control{};
        std::array<PercounterCounter, 4> counters{};
    } tables;
    PercounterLayout layout{};
    layout.counters_offset = offsetof(Tables, counters);
    layout.task_count = 4;
    std::vector<uint64_t> slots(image.load<CalendarRangeHeader>(0).notify_slots_count);
    for (size_t i = 0; i < slots.size(); ++i)
        slots[i] = 0x1000 + i * 32;
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, slots));

    const auto bound_waits = [](const RangeCalendarImage &bound, uint32_t task) {
        const auto header = bound.load<CalendarRangeHeader>(0);
        const auto range = bound.load<CalendarRange>(header.range_offset);
        const auto offset = bound.dispatches[task].offset;
        const auto dispatch = bound.load<CalendarDispatch>(offset);
        for (uint32_t i = 1; i < CALENDAR_DISPATCH_REPLICAS; ++i) {
            const uint32_t delta = i * range.dispatch_replica_stride;
            const auto copy = bound.load<CalendarDispatch>(offset + delta);
            EXPECT_EQ(copy.waits_offset, dispatch.waits_offset);
            EXPECT_EQ(copy.extra_offset, dispatch.extra_offset);
        }
        return dispatch.waits_offset;
    };
    for (uint32_t id = 1; id <= 2; ++id) {
        const uint32_t offset = (id - 1) * sizeof(CalendarWait);
        const auto wait = image.load<CalendarWait>(bound_waits(image, 3) + offset);
        EXPECT_EQ(wait.read_cmd, tables.counters[id].completion_notify_address | CALENDAR_WAIT_NOTIFY);
        EXPECT_EQ(wait.target, tables.counters[id].completion_notify_target);
        EXPECT_EQ(wait.read_cmd & CALENDAR_WAIT_TAG_MASK, CALENDAR_WAIT_NOTIFY);
    }
}

TEST(CalendarPhases, DeferredInputsKeepSingleAndMultiBlockWaitsUnpaced) {
    for (const int blocks : {1, 2}) {
        for (bool deferred : {false, true}) {
            SCOPED_TRACE(testing::Message() << "producer blocks=" << blocks << " deferred=" << deferred);
            auto phase = wave_phase({vector_wave(blocks), cube_wave(1, {0})}, false);
            phase.tasks[0].may_defer = deferred;
            PreparedOrdinaryCalendar prepared;
            ASSERT_TRUE(prepare_fixed_waves(phase, 3, {0, 2}, prepared));
            const auto row = prepared.row(prepared.layout.indexes[2]);
            ASSERT_EQ(row.wait_count, 1U);
            EXPECT_EQ((row.flags & CALENDAR_EXEC_PACED_WAIT) != 0, !deferred);
        }
    }
}

TEST(CalendarPhases, EitherDeferredInputPreventsPacingThePair) {
    for (const int deferred : {-1, 0, 1}) {
        SCOPED_TRACE(deferred);
        auto phase = wave_phase({vector_wave(1), vector_wave(1), cube_wave(1, {0, 1})}, false);
        if (deferred >= 0) phase.tasks[deferred].may_defer = true;
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_fixed_waves(phase, 3, {0, 2, 2}, prepared));
        const auto row = prepared.row(prepared.layout.indexes[2]);
        ASSERT_EQ(row.wait_count, 2U);
        EXPECT_EQ((row.flags & CALENDAR_EXEC_PACED_WAIT) != 0, deferred < 0);
    }
}

TEST(CalendarPhases, CubeFanoutUsesPacedCounterPolling) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0}};
    auto tasks = cube_tasks(fanins);
    calendar_detail::PlacementState placement;
    placement.workers.resize(clusters * PLATFORM_CORES_PER_BLOCKDIM);
    placement.workers[0].push_back({{percounter_order_entry(0, 0, 1), CALENDAR_NO_JOIN, 0}, 0});
    for (uint32_t task = 1; task <= 2; ++task) {
        tasks[task].active_mask = 2;
        tasks[task].core_type_index = 1;
        placement.workers[clusters + (task - 1) * 2].push_back(
            {{percounter_order_entry(task, 0, 1), CALENDAR_NO_JOIN, 0}, task}
        );
    }
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(calendar_detail::pack(placement, phases[0].tasks, tasks.size(), plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    for (const uint32_t worker : {clusters, clusters + 2}) {
        const auto range_index = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        const auto range = image.load<CalendarRange>(header.range_offset + range_index * sizeof(CalendarRange));
        ASSERT_EQ(range.row_count, 1U);
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset);
        EXPECT_EQ(row.wait_count, 1U);
        EXPECT_NE(row.flags & CALENDAR_EXEC_PACED_WAIT, 0U);
    }
}

TEST(CalendarPhases, OnlyTheFirstRemoteVectorWaitIsPacedOnTheSameCube) {
    constexpr uint32_t clusters = 1;
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0}, {1}};
    auto tasks = cube_tasks(fanins);
    calendar_detail::PlacementState placement;
    placement.workers.resize(PLATFORM_CORES_PER_BLOCKDIM);
    for (uint32_t task = 0; task < 2; ++task) {
        tasks[task].active_mask = 2;
        tasks[task].core_type_index = 1;
        placement.workers[1 + task].push_back({{percounter_order_entry(task, 0, 1), CALENDAR_NO_JOIN, 0}, 0});
        placement.workers[0].push_back({{percounter_order_entry(task + 2, 0, 1), CALENDAR_NO_JOIN, 0}, task + 1});
    }
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(calendar_detail::pack(placement, phases[0].tasks, tasks.size(), plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto range = image.load<CalendarRange>(header.range_offset);
    ASSERT_EQ(range.row_count, 2U);
    for (uint32_t row = 0; row < range.row_count; ++row) {
        const auto entry = image.load<CalendarExecutionRow>(range.rows_offset + row * sizeof(CalendarExecutionRow));
        EXPECT_EQ(entry.wait_count, 1U);
        EXPECT_EQ((entry.flags & CALENDAR_EXEC_PACED_WAIT) != 0, row == 0);
    }
}

TEST(CalendarPhases, TwoCubePublishersKeepIndividualCompletionWaits) {
    constexpr uint32_t clusters = 4;
    for (bool other_consumer : {false, true}) {
        SCOPED_TRACE(other_consumer);
        std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}};
        if (other_consumer) fanins.push_back({0});
        auto tasks = cube_tasks(fanins);
        tasks[1].may_defer = true;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        // Each task occupies a different cube, so the join must wait for both producers.
        calendar_detail::PlacementState placement;
        placement.workers.resize(clusters * PLATFORM_CORES_PER_BLOCKDIM);
        for (uint32_t i = 0; i < tasks.size(); ++i)
            placement.workers[i].push_back({{percounter_order_entry(i, 0, 1), CALENDAR_NO_JOIN, 0}, i});
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(calendar_detail::pack(placement, phases[0].tasks, tasks.size(), plan.get()));
        ASSERT_EQ(plan->waits.task_fanins[2], fanins[2]);

        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.notify_slots_count, 2U);
        EXPECT_EQ(image.fanin_slot_count, 0U);
        EXPECT_TRUE(image.fused_fanins.empty());

        struct Tables {
            PercounterControl control{};
            std::array<PercounterCounter, 4> counters{};
        } tables;
        PercounterLayout layout{};
        layout.task_count = tasks.size();
        layout.counters_offset = offsetof(Tables, counters);
        ASSERT_TRUE(bind_range_calendar(image, layout, &tables, {0x1000, 0x1020}));
        const auto index = image.load<uint32_t>(header.worker_index_offset + 2 * sizeof(uint32_t));
        const auto range = image.load<CalendarRange>(header.range_offset + index * sizeof(CalendarRange));
        ASSERT_EQ(range.row_count, 1U);
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset);
        ASSERT_EQ(row.wait_count, 2U);
        const auto dispatch =
            image.load<CalendarDispatch>(range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers));
        for (uint32_t i = 0; i < 2; ++i) {
            const auto wait =
                image.load<CalendarWait>(range.binding_offset + dispatch.waits_offset + i * sizeof(CalendarWait));
            if (i == 0) {
                EXPECT_EQ(wait.read_cmd, 0x1000U | CALENDAR_WAIT_NOTIFY);
                EXPECT_EQ(wait.target, 1U);
            } else {
                EXPECT_EQ(wait.read_cmd, 0x1020U | CALENDAR_WAIT_DEFER);
                EXPECT_EQ(wait.target, (uint64_t{1} << 32) | (uint64_t{24} << 24) | 1);
            }
        }
    }
}

TEST(CalendarPhases, ConsumersKeepTheSharedPredecessorThreshold) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {1}, {2, 3}};
    auto tasks = cube_tasks(fanins);
    for (const auto id : {1, 2}) {
        tasks[id].active_mask = 2;
        tasks[id].core_type_index = 1;
    }
    constexpr uint32_t clusters = 4;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    struct Tables {
        PercounterControl control{};
        std::array<PercounterCounter, 5> counters{};
    } tables;
    PercounterLayout layout{};
    layout.task_count = tasks.size();
    layout.counters_offset = offsetof(Tables, counters);
    const auto header = image.load<CalendarRangeHeader>(0);
    std::vector<uint64_t> slots(header.notify_slots_count);
    for (size_t i = 0; i < slots.size(); ++i)
        slots[i] = 0x1000 + i * 32;
    constexpr uint32_t tensor_count = 3;
    constexpr uint32_t scalar_count = 6;
    constexpr size_t stride = calendar_argument_copy_bytes(tensor_count);
    alignas(128) uint8_t replicas[(CALENDAR_DISPATCH_REPLICAS - 1) * stride];
    std::memset(replicas, 0xa5, sizeof(replicas));
    simpler::hbg::Tensor descriptors[tensor_count]{};
    uint64_t args[tensor_count + scalar_count]{};
    for (uint32_t j = 0; j < tensor_count; ++j) {
        descriptors[j].buffer.addr = 0x10000 + j * 128;
        descriptors[j].start_offset = j;
        args[j] = reinterpret_cast<uint64_t>(&descriptors[j]);
    }
    args[tensor_count] = 0x1122334455667788ULL;
    tables.counters[2].argument_replica_base = reinterpret_cast<uint64_t>(replicas);
    for (uint32_t n = 0; n < CALENDAR_DISPATCH_REPLICAS - 1; ++n) {
        auto *dst = replicas + n * stride;
        calendar_copy_arguments(dst, reinterpret_cast<uint64_t>(dst), descriptors, args, tensor_count, scalar_count);
    }
    tables.counters[2].arguments_address = 0x8000;
    tables.counters[2].function_addresses[1] = 0x9000;
    tables.counters[2].prefetch = calendar_argument_prefetch(3, 6, 8192);
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, slots));
    const auto range = image.load<CalendarRange>(header.range_offset);
    unsigned inline_rows = 0;
    for (uint32_t r = 0; r < header.range_count; ++r) {
        const auto worker = image.load<CalendarRange>(header.range_offset + r * sizeof(CalendarRange));
        for (uint32_t i = 0; i < worker.row_count; ++i) {
            const auto row = image.load<CalendarExecutionRow>(worker.rows_offset + i * sizeof(CalendarExecutionRow));
            const auto offset = worker.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers);
            const auto dispatch = image.load<CalendarDispatch>(offset);
            const bool polls = row.wait_count != 0 || (row.flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0;
            const bool packed =
                worker.binding_offset + dispatch.waits_offset == offset + offsetof(CalendarDispatch, inline_wait);
            EXPECT_EQ((row.flags & CALENDAR_EXEC_INLINE_WAIT) != 0, polls && packed);
            inline_rows += polls && packed;
        }
    }
    EXPECT_GT(inline_rows, 0U);
    for (const uint32_t consumer : {2U, 3U}) {
        ASSERT_EQ(image.dispatches[consumer].global_task, consumer);
        const auto dispatch_offset = image.dispatches[consumer].offset;
        EXPECT_EQ(dispatch_offset % CALENDAR_PREFETCH_LINE_BYTES, 0U);
        const auto dispatch = image.load<CalendarDispatch>(dispatch_offset);
        ASSERT_GT(range.dispatch_replica_stride, 0U);
        EXPECT_EQ(range.dispatch_replica_stride % alignof(CalendarDispatchLine), 0U);
        EXPECT_EQ(image.dispatches.front().offset % alignof(CalendarDispatchLine), 0U);
        for (uint32_t i = 1; i < CALENDAR_DISPATCH_REPLICAS; ++i) {
            const uint32_t delta = i * range.dispatch_replica_stride;
            const auto copy = image.load<CalendarDispatch>(dispatch_offset + delta);
            if (consumer == 2) {
                const auto *words = reinterpret_cast<const uint64_t *>(copy.args_address);
                const uint64_t first = reinterpret_cast<uint64_t>(replicas + (i - 1) * stride);
                EXPECT_EQ(copy.args_address, first + sizeof(descriptors));
                EXPECT_EQ(calendar_decode_argument_prefetch(copy.prefetch_word).tensor_distance, sizeof(descriptors));
                for (uint32_t j = 0; j < tensor_count; ++j) {
                    ASSERT_EQ(words[j], first + j * sizeof(descriptors[j]));
                    EXPECT_EQ(
                        std::memcmp(reinterpret_cast<const void *>(words[j]), &descriptors[j], sizeof(descriptors[j])),
                        0
                    );
                }
                EXPECT_EQ(words[tensor_count], args[tensor_count]);
                const auto *tail = reinterpret_cast<const uint8_t *>(words + tensor_count + scalar_count);
                const auto *end = reinterpret_cast<const uint8_t *>(words) + sizeof(DispatchPayload);
                EXPECT_TRUE(std::all_of(tail, end, [](uint8_t byte) {
                    return byte == 0;
                }));
            } else {
                EXPECT_EQ(copy.args_address, dispatch.args_address);
                EXPECT_EQ(copy.prefetch_word, dispatch.prefetch_word);
            }
            EXPECT_EQ(copy.kernel_entry, dispatch.kernel_entry);
            EXPECT_EQ(copy.done_add_cmd, dispatch.done_add_cmd);
            EXPECT_EQ(copy.inline_wait.read_cmd, dispatch.inline_wait.read_cmd);
            EXPECT_EQ(copy.inline_wait.target, dispatch.inline_wait.target);
            EXPECT_EQ(copy.waits_offset, dispatch.waits_offset + delta);
            EXPECT_EQ(copy.extra_offset, dispatch.extra_offset);
        }
        EXPECT_EQ(
            range.binding_offset + dispatch.waits_offset, dispatch_offset + offsetof(CalendarDispatch, inline_wait)
        );
        EXPECT_EQ(dispatch.inline_wait.read_cmd, 0x1000U | CALENDAR_WAIT_NOTIFY);
        EXPECT_EQ(dispatch.inline_wait.target, 2U);
        const auto prefetch = calendar_decode_argument_prefetch(dispatch.prefetch_word);
        EXPECT_EQ(prefetch.argument_bytes, consumer == 2 ? 128U : 0U);
        EXPECT_EQ(prefetch.tensor_bytes, consumer == 2 ? 384U : 0U);
    }
}

TEST(CalendarPhases, FusesAnExclusivePairAndPreservesOtherCompletionCounters) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}, {2}};
    auto tasks = cube_tasks(fanins);
    tasks[0].barrier_resources_available = true;
    tasks[2].block_num = 2;
    const GraphPlanInput graphs{};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, graphs, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 2, {}, plan.get()));
    ASSERT_TRUE(plan->waits.summarized_fanins[2]);

    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, graphs, tasks.size(), 2, &image));
    ASSERT_EQ(image.fused_fanins.size(), 1U);
    EXPECT_EQ(image.fused_fanins[0].producers, (std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS>{0, 1}));
    EXPECT_EQ(image.fused_fanins[0].producer_count, 2U);
    EXPECT_EQ(image.fused_fanins[0].credits, 2U);
    EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_EQ(image.completion.tasks[1].slot, UINT32_MAX);
    EXPECT_NE(image.completion.tasks[2].slot, UINT32_MAX);
    EXPECT_NE(image.completion.tasks[3].slot, UINT32_MAX);
    EXPECT_EQ(image.load<CalendarRangeHeader>(0).boundary_count, 0U);

    struct HostTables {
        PercounterControl control{};
        std::array<PercounterCounter, 4> counters{};
    } tables;
    PercounterLayout layout{};
    layout.task_count = tasks.size();
    layout.control_offset = offsetof(HostTables, control);
    layout.counters_offset = offsetof(HostTables, counters);
    std::vector<uint64_t> notifications(image.load<CalendarRangeHeader>(0).notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = 0x1000 + i * 32;
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notifications));
    const auto &a = tables.counters[0];
    const auto &b = tables.counters[1];
    EXPECT_NE(a.completion_notify_address, 0U);
    EXPECT_EQ(a.completion_notify_address, b.completion_notify_address);
    EXPECT_NE(a.completion_notify_address, tables.counters[2].completion_notify_address);
    EXPECT_EQ(a.calendar_defer_bit, 0U);
    EXPECT_EQ(b.calendar_defer_bit, 0U);
    EXPECT_EQ(a.completion_notify_target, 2U);
    EXPECT_EQ(b.completion_notify_target, 2U);

    CalendarEventCosts costs;
    costs.fanin_credit_cycles = 4;
    costs.fanin_observe_cycles = 2;
    uint64_t ordinary_cycles = 0;
    uint64_t fused_cycles = 0;
    ASSERT_TRUE(evaluate_calendar_events(phases[0].tasks, 2, *plan, {}, costs, &ordinary_cycles));
    ASSERT_TRUE(evaluate_calendar_events(phases[0].tasks, 2, *plan, {}, costs, &fused_cycles, true));
    EXPECT_EQ(fused_cycles, 5U);
    EXPECT_EQ(ordinary_cycles, 9U);
}

TEST(CalendarPhases, FusesWiderGroupsOnlyWithOneHelperPerProducer) {
    constexpr uint32_t clusters = 4;
    for (const uint32_t producers : {3U, 4U}) {
        const uint32_t consumer = producers;
        const uint32_t task_count = producers + 2;
        std::vector<std::vector<int32_t>> fanins(task_count);
        for (uint32_t producer = 0; producer < producers; ++producer)
            fanins[consumer].push_back(static_cast<int32_t>(producer));
        fanins.back().push_back(static_cast<int32_t>(consumer));

        auto plan = std::make_shared<CalendarPlan>();
        for (const uint32_t helpers : {producers, 2U}) {
            SCOPED_TRACE(testing::Message() << "producers=" << producers << ", helpers=" << helpers);
            auto tasks = cube_tasks(fanins);
            tasks[1].may_defer = true;
            tasks[consumer].block_num = helpers;
            std::vector<CalendarPhase> phases;
            ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
            ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
            ASSERT_TRUE(plan->waits.summarized_fanins[consumer]);

            RangeCalendarImage image;
            ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, task_count, clusters, &image));
            if (helpers != producers) {
                EXPECT_TRUE(
                    std::any_of(
                        plan->waits.row_assignments.begin(), plan->waits.row_assignments.end(),
                        [](const auto &assignment) {
                            return assignment.count > 1;
                        }
                    )
                );
                EXPECT_TRUE(plan->waits.fused_fanin_credits.empty());
                EXPECT_TRUE(image.fused_fanins.empty());
                EXPECT_EQ(image.fanin_slot_count, 1U);
                continue;
            }

            ASSERT_EQ(plan->waits.fused_fanin_credits.size(), task_count);
            EXPECT_EQ(plan->waits.fused_fanin_credits[consumer], producers);
            ASSERT_EQ(image.fused_fanins.size(), 1U);
            EXPECT_EQ(image.fused_fanins[0].producer_count, producers);
            EXPECT_EQ(image.fused_fanins[0].credits, producers);
            struct HostTables {
                PercounterControl control{};
                std::array<PercounterCounter, clusters + 2> counters{};
            } tables;
            PercounterLayout layout{};
            layout.task_count = task_count;
            layout.control_offset = offsetof(HostTables, control);
            layout.counters_offset = offsetof(HostTables, counters);
            std::vector<uint64_t> notifications(image.load<CalendarRangeHeader>(0).notify_slots_count);
            for (size_t i = 0; i < notifications.size(); ++i)
                notifications[i] = 0x1000 + i * 32;
            ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notifications));

            const auto group_wait = std::find_if(image.waits.begin(), image.waits.end(), [](const auto &wait) {
                return wait.kind == RangeCalendarImage::WaitKind::FUSED_FANIN;
            });
            ASSERT_NE(group_wait, image.waits.end());
            const auto header = image.load<CalendarWait>(group_wait->offset);
            EXPECT_EQ(header.read_cmd & CALENDAR_WAIT_TAG_MASK, CALENDAR_WAIT_FUSED_FANIN);
            EXPECT_EQ(header.target, (uint64_t{producers} << 32) | producers);
            for (uint32_t producer = 0; producer < producers; ++producer) {
                const auto &counter = tables.counters[producer];
                EXPECT_EQ(counter.completion_notify_address, header.read_cmd & ~CALENDAR_WAIT_TAG_MASK);
                EXPECT_EQ(counter.completion_notify_target, producers);
                EXPECT_EQ(counter.calendar_defer_bit, producer == 1 ? 1U << 25 : 0U);
            }
        }
    }
}

TEST(CalendarPhases, ABypassCompletionObserverPreventsFusion) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}, {0}, {2, 3}};
    auto tasks = cube_tasks(fanins);
    tasks[2].block_num = 2;
    // Use a lane that never performed the original two-input wait.
    tasks[3].active_mask = 2;
    tasks[3].core_type_index = 1;
    const GraphPlanInput graphs{};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, graphs, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 2, {}, plan.get()));
    ASSERT_TRUE(plan->waits.summarized_fanins[2]);
    ASSERT_EQ(plan->waits.task_fanins[3], (std::vector<int32_t>{0}));
    EXPECT_TRUE(plan->waits.fused_fanin_credits.empty());
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, graphs, tasks.size(), 2, &image));
    EXPECT_TRUE(image.fused_fanins.empty());
    EXPECT_NE(image.completion.tasks[0].slot, image.completion.tasks[1].slot);
}

TEST(CalendarPhases, ClusterFaninsComposeUnlessTheFallbackObservesAPairedProducer) {
    for (const bool shares_producer : {false, true}) {
        const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}, {}, {shares_producer ? 0 : 3}, {2, 4}};
        auto tasks = cube_tasks(fanins);
        tasks[2].block_num = 2;
        tasks[4].active_mask = 2;
        tasks[4].core_type_index = 1;
        tasks[4].block_num = 4;
        const GraphPlanInput graphs{};
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, graphs, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, 2, {}, plan.get()));
        ASSERT_TRUE(plan->waits.summarized_fanins[2]);
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, graphs, tasks.size(), 2, &image));
        ASSERT_TRUE(image.uses_cluster_input_share);
        if (shares_producer) {
            EXPECT_TRUE(image.fused_fanins.empty());
            EXPECT_NE(image.completion.tasks[0].slot, UINT32_MAX);
        } else {
            ASSERT_EQ(image.fused_fanins.size(), 1U);
            EXPECT_EQ(
                image.fused_fanins[0].producers, (std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS>{0, 1})
            );
        }
    }
}

TEST(CalendarPhases, SchedulesGraphAncestorsAndKeepsUnrelatedWorkInTail) {
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}};
    const int32_t body_offsets[] = {0, 0};
    const int32_t empty_fanin[] = {0};
    ASSERT_EQ(build_graph_template(shapes, 1, body_offsets, empty_fanin, 0, 6, &body).status, TemplateStatus::OK);

    // 0 is already complete, 1 is independent, 2 -> 3 -> Graph 4.
    // 4 -> 5 -> Graph 6, and Graph 6 -> 7 -> 8. Task 8 also waits for 1.
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0}, {2}, {3}, {4}, {5}, {6}, {1, 7}};
    auto outer = cube_tasks(fanins);
    outer[0].inline_completed = true;
    // Invocations need not be stored in outer table order.
    const GraphInvocationInput invocations[] = {{6, 0}, {4, 0}};
    outer[4].graph_invocation = 1;
    outer[6].graph_invocation = 0;
    const GraphPlanInput graph{&body, 1, invocations, 2};

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
    ASSERT_EQ(phases.size(), 5U);

    EXPECT_EQ(phases[0].invocation, -1);
    EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{2, 3}));
    EXPECT_EQ(phases[0].tasks[0].fanin_count, 0);
    ASSERT_EQ(phases[0].tasks[1].fanin_count, 1);
    EXPECT_EQ(phases[0].tasks[1].fanin_ids[0], 0);
    EXPECT_EQ(phases[1].invocation, 1);
    EXPECT_EQ(phases[1].task_ids, (std::vector<uint32_t>{0}));
    EXPECT_EQ(phases[2].invocation, -1);
    EXPECT_EQ(phases[2].task_ids, (std::vector<uint32_t>{5}));
    EXPECT_EQ(phases[2].tasks[0].fanin_count, 0);
    EXPECT_EQ(phases[3].invocation, 0);
    EXPECT_EQ(phases[3].task_ids, (std::vector<uint32_t>{0}));
    EXPECT_EQ(phases[4].invocation, -1);
    EXPECT_EQ(phases[4].task_ids, (std::vector<uint32_t>{1, 7, 8}));
    EXPECT_EQ(phases[4].tasks[1].fanin_count, 0);
    ASSERT_EQ(phases[4].tasks[2].fanin_count, 2);
    EXPECT_EQ(phases[4].tasks[2].fanin_ids[0], 0);
    EXPECT_EQ(phases[4].tasks[2].fanin_ids[1], 1);
}

TEST(CalendarPhases, PlacesSampledIndependentWorkBeforeGraphWhenEarlierLanesAreFree) {
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0};
    const int32_t unused[] = {0};
    ASSERT_EQ(build_graph_template(shapes, 1, offsets, unused, 0, 3, &body).status, TemplateStatus::OK);

    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {}, {1}, {2, 3}};
    auto outer = cube_tasks(fanins);
    outer[0].core_type_index = 1;
    outer[0].active_mask = 2;
    outer[1].graph_invocation = 0;
    outer[4].graph_invocation = 1;
    const GraphInvocationInput invocations[] = {{1, 0}, {4, 0}};
    const GraphPlanInput graph{&body, 1, invocations, 2};

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
    ASSERT_EQ(phases.size(), 4U);
    ASSERT_EQ(phases[0].task_ids, (std::vector<uint32_t>{0}));
    ASSERT_EQ(phases[2].task_ids, (std::vector<uint32_t>{2, 3}));

    std::vector<std::vector<CalendarRowCost>> task_costs;
    std::vector<uint32_t> positions;
    calendar_phase_detail::compute_single_rank_ordinary_placement(
        outer, phases, graph, 1, {{{100000, 0}}, {{35000, 0}, {35000, 0}}}, {nullptr, nullptr}, &task_costs, &positions
    );
    calendar_phase_detail::apply_ordinary_placement(outer, positions, phases);
    ASSERT_EQ(phases.size(), 4U);
    EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{0, 2}));
    EXPECT_EQ(phases[1].invocation, 0);
    EXPECT_EQ(phases[2].task_ids, (std::vector<uint32_t>{3}));
    EXPECT_EQ(phases[3].invocation, 1);
}

TEST(CalendarPhases, MovesBothParallelTasksWhenOnlyTheirJointMoveShortensThePhase) {
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0};
    const int32_t unused[] = {0};
    ASSERT_EQ(build_graph_template(shapes, 1, offsets, unused, 0, 3, &body).status, TemplateStatus::OK);

    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {}, {}, {1}, {2, 3, 4}};
    auto outer = cube_tasks(fanins);
    for (const auto id : {2U, 3U}) {
        outer[id].core_type_index = 1;
        outer[id].active_mask = 2;
    }
    outer[1].graph_invocation = 0;
    outer[5].graph_invocation = 1;
    const GraphInvocationInput invocations[] = {{1, 0}, {5, 0}};
    const GraphPlanInput graph{&body, 1, invocations, 2};

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
    ASSERT_EQ(phases.size(), 4U);
    ASSERT_EQ(phases[0].task_ids, (std::vector<uint32_t>{0}));
    ASSERT_EQ(phases[2].task_ids, (std::vector<uint32_t>{2, 3, 4}));

    std::vector<std::vector<CalendarRowCost>> task_costs;
    std::vector<uint32_t> positions;
    calendar_phase_detail::compute_single_rank_ordinary_placement(
        outer, phases, graph, 1, {{{100000, 0}}, {{35000, 0}, {35000, 0}, {5000, 0}}}, {nullptr, nullptr}, &task_costs,
        &positions
    );
    calendar_phase_detail::apply_ordinary_placement(outer, positions, phases);

    ASSERT_EQ(phases.size(), 4U);
    EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{0, 2, 3}));
    EXPECT_EQ(phases[1].invocation, 0);
    EXPECT_EQ(phases[2].task_ids, (std::vector<uint32_t>{4}));
    EXPECT_EQ(phases[3].invocation, 1);
}

TEST(CalendarPhases, ExternalOrderingAnchorsKeepTheirSubmittedGraphPhase) {
    using namespace calendar_phase_detail;
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0};
    const int32_t unused[] = {0};
    ASSERT_EQ(build_graph_template(shapes, 1, offsets, unused, 0, 3, &body).status, TemplateStatus::OK);
    // On each rank: a publisher without local Graph consumers, Graph publication,
    // two ordinary synchronous peer waiters and a Graph-dependent successor.
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0}, {}, {}, {2}, {5}};
    auto outer = cube_tasks(fanins);
    outer[1].phase_anchor = true;
    outer[2].graph_invocation = 0;
    outer[6].graph_invocation = 1;
    for (uint32_t id : {3U, 4U}) {
        outer[id].core_type_index = 1;
        outer[id].active_mask = 2;
        outer[id].phase_anchor = true;
        ASSERT_FALSE(outer[id].may_defer);
    }
    const GraphInvocationInput invocations[] = {{2, 0}, {6, 0}};
    const GraphPlanInput graph{&body, 1, invocations, 2};
    // Two independent rank caches, each with a cold plan, trained costs that
    // favor pulling both waiters forward, and a cached hot plan. Their peer
    // signals are observable only once both Graph publications can execute.
    std::array<CalendarCache, 2> caches;
    std::array<std::vector<CalendarPhase>, 2> phases;
    constexpr uint64_t outer_hash = 17;
    for (uint32_t round = 0; round < 3; ++round) {
        for (uint32_t rank = 0; rank < 2; ++rank) {
            ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases[rank]));
            ASSERT_EQ(phases[rank].size(), 4U);
            ASSERT_EQ(phases[rank][0].task_ids, (std::vector<uint32_t>{0, 1}));
            ASSERT_EQ(phases[rank][2].task_ids, (std::vector<uint32_t>{3, 4, 5}));
            if (round == 1) {
                std::vector<std::vector<CalendarRowCost>> task_costs;
                std::vector<uint32_t> positions;
                compute_single_rank_ordinary_placement(
                    outer, phases[rank], graph, 1, {{{100000, 0}, {1000, 0}}, {{35000, 0}, {35000, 0}, {5000, 0}}},
                    {nullptr, nullptr}, &task_costs, &positions
                );
                auto plan = std::make_shared<OuterCalendarPlan>();
                plan->initial_phase_count = 4;
                plan->placed_phase_count = 4;
                plan->positions = std::move(positions);
                caches[rank].outer_calendars.emplace(outer_hash, OuterCalendarEntry{std::move(plan)});
            }
            if (const auto *found = caches[rank].outer_calendars.find(outer_hash); found != nullptr) {
                apply_ordinary_placement(outer, found->plan->positions, phases[rank]);
            }
        }
        std::array<std::atomic<bool>, 2> published{};
        std::array<bool, 2> completed{};
        const auto execute = [&](uint32_t rank) {
            for (const auto &phase : phases[rank]) {
                if (phase.invocation == 0) published[rank].store(true, std::memory_order_release);
                for (uint32_t id : phase.task_ids) {
                    if (phase.invocation >= 0 || (id != 3 && id != 4)) continue;
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
                    while (!published[1 - rank].load(std::memory_order_acquire)) {
                        if (std::chrono::steady_clock::now() >= deadline) return;
                        std::this_thread::yield();
                    }
                }
            }
            completed[rank] = true;
        };
        std::thread peer(execute, 1);
        execute(0);
        peer.join();
        EXPECT_TRUE(completed[0]);
        EXPECT_TRUE(completed[1]);
        for (uint32_t rank = 0; rank < 2; ++rank) {
            EXPECT_EQ(phases[rank][0].task_ids, (std::vector<uint32_t>{0, 1}));
            EXPECT_EQ(phases[rank][2].task_ids, (std::vector<uint32_t>{3, 4, 5}));
        }
    }
}

TEST(CalendarPhases, RevisitsSingleMovesWithinDependencyWindows) {
    using namespace calendar_phase_detail;
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0}, {2}, {1, 3}};
    auto outer = cube_tasks(fanins);
    for (auto id : {0U, 1U}) {
        outer[id].core_type_index = 1;
        outer[id].active_mask = 2;
        outer[id].block_num = 2;
        outer[id].barrier_resources_available = true;
    }
    outer[2].graph_invocation = 0;
    outer[4].graph_invocation = 1;
    const std::vector<uint32_t> slots{0, 2};
    const std::vector<std::vector<uint32_t>> consumers{{2}, {4}, {3}, {4}, {}};
    const std::vector<std::vector<CalendarRowCost>> costs{
        {{10000, 0}, {10000, 0}}, {{30000, 0}, {30000, 0}}, {}, {{100000, 0}}, {}
    };
    const std::vector<uint32_t> initial{0, 0, UINT32_MAX, 2, UINT32_MAX};
    const std::vector<uint32_t> dependencies{0, 0, 1, 2, 3};
    for (bool deferred : {false, true}) {
        outer[1].may_defer = deferred;
        auto positions = initial;
        auto dependency_phases = dependencies;
        std::vector<uint64_t> scores(4);
        std::vector<int32_t> local_ids(outer.size(), -1);
        const auto rescore = [&](uint32_t slot) {
            std::vector<uint32_t> ids;
            std::vector<CalendarRowCost> rows;
            for (uint32_t id = 0; id < positions.size(); ++id) {
                if (positions[id] != slot) continue;
                ids.push_back(id);
                rows.insert(rows.end(), costs[id].begin(), costs[id].end());
            }
            if (ids.empty()) return uint64_t{0};
            std::vector<CalendarPhase> phase;
            append_ordinary_phase(outer, std::move(ids), local_ids, phase, true);
            return score_ordinary_phase(phase.front(), 1, rows);
        };
        const auto result =
            refine_single_phase_moves(outer, slots, consumers, positions, dependency_phases, scores, rescore);
        EXPECT_EQ(result.moves, deferred ? 0U : 1U);
        EXPECT_EQ(positions[1], deferred ? 0U : 2U);
        EXPECT_EQ(positions[0], 0U);  // Required by the first Graph.
        EXPECT_EQ(positions[3], 2U);  // Depends on the first Graph.
        EXPECT_EQ(positions[2], UINT32_MAX);
        EXPECT_EQ(positions[4], UINT32_MAX);
        EXPECT_EQ(dependency_phases[1], positions[1]);
        if (!deferred) EXPECT_GT(result.savings, 0U);
    }
}

TEST(CalendarPhases, FixedDependencyWindowsRequireNoCandidatePhaseRebuilds) {
    using namespace calendar_phase_detail;
    // Task 0 must precede Graph 1, and all 1000 successors must stay after it.
    // No pair has a legal destination; enumeration still has a finite budget.
    constexpr uint32_t successor_count = 1000;
    std::vector<std::vector<int32_t>> fanins(successor_count + 2, {1});
    fanins[0].clear();
    fanins[1] = {0};
    auto outer = cube_tasks(fanins);
    outer[1].graph_invocation = 0;
    const std::vector<uint32_t> slots{0, 2};
    std::vector<uint32_t> initial(outer.size(), 2);
    initial[0] = 0;
    initial[1] = UINT32_MAX;
    auto positions = initial;
    auto dependencies = initial;
    dependencies[1] = 1;
    std::vector<std::vector<uint32_t>> consumers(outer.size());
    consumers[0] = {1};
    for (uint32_t id = 2; id < outer.size(); ++id)
        consumers[1].push_back(id);
    std::vector<uint64_t> scores{10000, 0, 10000};
    uint32_t calls = 0;
    const auto rescore = [&](uint32_t slot) {
        ++calls;
        EXPECT_EQ(positions, initial);
        return scores[slot];
    };
    EXPECT_EQ(place_earlier_phase_moves(outer, slots, positions, dependencies, scores, rescore).moves, 0U);
    const auto paired = refine_paired_phase_moves(outer, slots, consumers, positions, dependencies, scores, rescore);
    EXPECT_EQ(paired.moves, 0U);
    EXPECT_EQ(paired.rescores, 0U);
    EXPECT_EQ(paired.pair_checks, PHASE_PAIR_CHECK_LIMIT);
    EXPECT_EQ(calls, 0U);
    EXPECT_EQ(refine_single_phase_moves(outer, slots, consumers, positions, dependencies, scores, rescore).moves, 0U);
    // The only calls left are the two initial score refreshes in refinement.
    EXPECT_EQ(calls, slots.size());
    EXPECT_EQ(positions, initial);
}

TEST(CalendarPhases, RecomputeBudgetCountsBothOriginAndDestination) {
    using namespace calendar_phase_detail;
    constexpr uint32_t independent_count = 1024;
    std::vector<std::vector<int32_t>> fanins(independent_count + 2);
    fanins[1] = {0};
    auto outer = cube_tasks(fanins);
    outer[1].graph_invocation = 0;
    const std::vector<uint32_t> slots{0, 2};
    std::vector<uint32_t> initial(outer.size(), 2);
    initial[0] = 0;
    initial[1] = UINT32_MAX;
    auto positions = initial;
    auto dependencies = initial;
    dependencies[1] = 1;
    std::vector<std::vector<uint32_t>> consumers(outer.size());
    consumers[0] = {1};
    std::vector<uint64_t> scores{10000, 0, 10000};
    uint32_t calls = 0;
    // Every independent task can be considered for an earlier phase, but no
    // candidate reduces either score. All three searches reach their budget.
    const auto rescore = [&](uint32_t slot) {
        ++calls;
        return scores[slot];
    };
    const auto greedy = place_earlier_phase_moves(outer, slots, positions, dependencies, scores, rescore);
    EXPECT_EQ(greedy.moves, 0U);
    EXPECT_EQ(calls, 1024U);
    EXPECT_EQ(greedy.rescores, calls);

    calls = 0;
    const auto paired = refine_paired_phase_moves(outer, slots, consumers, positions, dependencies, scores, rescore);
    EXPECT_EQ(paired.moves, 0U);
    EXPECT_EQ(calls, 1024U);
    EXPECT_EQ(paired.rescores, calls);
    EXPECT_LE(paired.pair_checks, PHASE_PAIR_CHECK_LIMIT);

    calls = 0;
    const auto refined = refine_single_phase_moves(outer, slots, consumers, positions, dependencies, scores, rescore);
    EXPECT_EQ(refined.moves, 0U);
    EXPECT_EQ(calls, 1024U);
    EXPECT_EQ(refined.rescores, calls);
    EXPECT_EQ(positions, initial);
}

TEST(CalendarPhases, SummarizesFaninAcrossDistinctWaitingLanes) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {}, {}, {0, 1, 2, 3}};
    auto tasks = cube_tasks(fanins);
    tasks.back().block_num = 3;
    const std::vector<CalendarRow> rows{
        {percounter_order_entry(0, 0, 1), CALENDAR_NO_JOIN, 0}, {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(4, 0, 3), CALENDAR_NO_JOIN, 0}, {percounter_order_entry(2, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(3, 0, 1), CALENDAR_NO_JOIN, 0}, {percounter_order_entry(4, 1, 3), CALENDAR_NO_JOIN},
        {percounter_order_entry(4, 2, 3), CALENDAR_NO_JOIN, 0},
    };
    range_calendar_detail::CalendarWaitPlan plan;
    ASSERT_TRUE(range_calendar_detail::plan_calendar_waits(tasks, rows, {0, 3, 6, 7}, 0, plan));
    ASSERT_TRUE(plan.summarized_fanins.back());
    EXPECT_EQ(plan.row_assignments[2].begin, 0);
    EXPECT_EQ(plan.row_assignments[2].count, 1);
    EXPECT_EQ(plan.row_assignments[5].begin, 1);
    EXPECT_EQ(plan.row_assignments[5].count, 1);
    EXPECT_EQ(plan.row_assignments[6].begin, 2);
    EXPECT_EQ(plan.row_assignments[6].count, 2);
    EXPECT_EQ(plan.row_input_owners, std::vector<uint32_t>(rows.size(), CALENDAR_NO_INPUT_OWNER));
}

TEST(CalendarPhases, WindowedCubePublishesProgressOnlyForItsLocalVectorOwner) {
    const auto phase = wave_phase({cube_wave(1), vector_wave(4, {0})}, false);
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_waves(phase, 2, prepared));
    const auto producer = prepared.row(prepared.layout.indexes[0]);
    EXPECT_EQ(producer.wait_count, 0);
    EXPECT_NE(producer.dispatch_and_barriers & CALENDAR_CUBE_PROGRESS, 0U);
    for (uint32_t cluster = 0; cluster < 2; ++cluster) {
        unsigned owners = 0;
        for (uint32_t worker = 2 + 2 * cluster; worker < 4 + 2 * cluster; ++worker) {
            const auto consumer = prepared.row(prepared.layout.indexes[worker]);
            if (!(consumer.flags & CALENDAR_EXEC_INPUT_OWNER)) continue;
            ++owners;
            EXPECT_EQ(consumer.mix_delta, cluster == 0 ? 1U : 0U);
            EXPECT_EQ(consumer.wait_count, 1);
        }
        EXPECT_EQ(owners, 1U);
    }
}

TEST(CalendarPhases, OnlyTheLocalInputOwnerObservesCubeProgressBeforeDone) {
    const auto phase = wave_phase({vector_wave(1), cube_wave(1, {0}), vector_wave(4, {1})}, false);
    PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(prepare_waves(phase, 2, prepared));
    unsigned publishers = 0;
    unsigned observers = 0;
    for (uint32_t worker = 0; worker < 6; ++worker) {
        for (uint32_t i = prepared.layout.indexes[worker]; i < prepared.layout.indexes[worker + 1]; ++i) {
            const auto row = prepared.row(i);
            if (row.dispatch_and_barriers & CALENDAR_CUBE_PROGRESS) {
                ASSERT_LT(worker, 2U);
                EXPECT_NE(row.wait_count, 0);
                ++publishers;
            }
            if ((row.flags & CALENDAR_EXEC_INPUT_OWNER) == 0 || row.mix_delta == 0) continue;
            ASSERT_GE(worker, 2U);
            const auto cube = (worker - 2) / 2;
            ASSERT_LE(row.mix_delta, prepared.layout.indexes[cube + 1] - prepared.layout.indexes[cube]);
            const auto source = prepared.row(prepared.layout.indexes[cube] + row.mix_delta - 1);
            EXPECT_NE(source.dispatch_and_barriers & CALENDAR_CUBE_PROGRESS, 0U);
            EXPECT_EQ(row.wait_count, 1);
            EXPECT_EQ(calendar_resolve_row(row, 256, 512).mix_delta, row.mix_delta);
            ++observers;
        }
    }
    EXPECT_EQ(publishers, 1U);
    EXPECT_EQ(observers, 1U);
}

TEST(CalendarPhases, AivOwnerCanReleaseASiblingAfterTheWatchedProducer) {
    // MIX3 -> V4 on four clusters. One pair of Vectors follows its
    // own producer directly. The other pair starts on an idle cluster.
    auto phase = wave_phase({mix_wave(3), vector_wave(4, {0})}, false);
    for (bool deferred : {false, true}) {
        SCOPED_TRACE(deferred);
        phase.tasks[0].may_defer = deferred;
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 4, prepared));
        uint32_t compact = 0, escape = 0, owners = 0;
        for (uint32_t i = prepared.layout.indexes[4]; i < prepared.layout.indexes.back(); ++i) {
            if (percounter_order_task_id(prepared.layout.rows[i].entry) != 1) continue;
            const auto row = prepared.row(i);
            if (row.flags & CALENDAR_EXEC_INPUT_OWNER) {
                ++owners;
                EXPECT_EQ(row.wait_count, 1U);
            } else if (row.flags & CALENDAR_EXEC_INPUT_FOLLOWER) {
                ++escape;
            } else {
                ++compact;
                EXPECT_EQ(row.mix_delta, (2U << CALENDAR_JOIN_PAYLOAD_SHIFT) | CALENDAR_JOIN_RELEASE | 2U);
                EXPECT_EQ(row.wait_count, 0U);
            }
        }
        EXPECT_EQ(owners, 2U);
        EXPECT_EQ(compact, deferred ? 0U : 1U);
        EXPECT_EQ(escape, deferred ? 2U : 1U);
    }
}

TEST(CalendarPhases, ScoresAdjacentAivReleaseWithoutADoneProbe) {
    // The last Vector block is on the critical path. In the cold layout
    // it can start only after its sibling publishes the input release.
    auto phase = wave_phase({mix_wave(6), vector_wave(2, {0})});
    constexpr uint32_t clusters = 2;
    // Occupancy cycles in logical block order, three roles per MIX block.
    const std::vector<CalendarRowCost> samples{
        {940, 0}, {250, 0}, {1010, 0}, {910, 0},  {950, 0}, {490, 0}, {1010, 0}, {790, 0}, {610, 0}, {300, 0},
        {890, 0}, {130, 0}, {840, 0},  {1090, 0}, {990, 0}, {740, 0}, {1270, 0}, {280, 0}, {350, 0}, {2000, 0},
    };
    CalendarPlan cold, ranked;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, &cold));
    std::vector<CalendarRowCost> weights;
    ASSERT_TRUE(calendar_placement_costs(phase.tasks, clusters, samples, calendar_priority_costs, &weights));
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, weights, &ranked, ranked_calendar_options()));
    auto score = [&](const CalendarPlan &plan, CalendarEventCosts costs) {
        uint64_t cycles = 0;
        EXPECT_TRUE(evaluate_calendar_protocol(phase, clusters, plan, samples, costs, &cycles, true));
        return cycles;
    };
    const auto cold_cycles = score(cold, calendar_event_costs);
    auto delayed = calendar_event_costs;
    delayed.input_follower_poll_cycles = 100;
    EXPECT_EQ(score(cold, delayed), cold_cycles);
    EXPECT_LT(score(ranked, calendar_event_costs), cold_cycles);

    // The same placement with an ordinary follower can use an earlier DONE probe.
    phase.allow_cross_group_handoffs = false;
    EXPECT_LT(score(cold, calendar_event_costs), cold_cycles);
}

TEST(CalendarPhases, SharesAivInputsWithAClusterSibling) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].may_defer = true;
    tasks[1].active_mask = 2;
    tasks[1].core_type_index = 1;
    tasks[1].block_num = 4;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    ASSERT_EQ(phases.size(), 1U);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));

    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image));
    ASSERT_TRUE(image.uses_cluster_input_share);
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto aiv_row = [&](uint32_t worker, uint32_t row) {
        const auto lane = image.load<CalendarLane>(header.lanes_offset + worker * sizeof(CalendarLane));
        EXPECT_EQ(lane.row_count, 2U);
        return image.load<CalendarExecutionRow>(lane.rows_offset + row * sizeof(CalendarExecutionRow));
    };
    const auto owner = aiv_row(1, 0);
    const auto follower = aiv_row(2, 0);
    EXPECT_NE(owner.flags & CALENDAR_EXEC_INPUT_OWNER, 0);
    EXPECT_NE(follower.flags & CALENDAR_EXEC_INPUT_FOLLOWER, 0);
    EXPECT_EQ(owner.wait_count, 1);
    EXPECT_EQ(follower.wait_count, 0);
    EXPECT_EQ(owner.mix_delta, 0U);
    EXPECT_NE(owner.flags & CALENDAR_EXEC_ZERO_MIX_DELTA, 0U);
    EXPECT_EQ(follower.mix_delta, 1U);
    EXPECT_EQ(follower.flags & CALENDAR_EXEC_ZERO_MIX_DELTA, 0U);
    for (uint32_t worker : {1, 2}) {
        EXPECT_EQ(aiv_row(worker, 1).wait_count, 0);
        EXPECT_EQ(aiv_row(worker, 1).flags & (CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER), 0);
    }
    PercounterLayout layout;
    ASSERT_TRUE(plan_layout(tasks.size(), 5, &layout, 1, 0, {}, 0, 0, image.uses_cluster_input_share));
    EXPECT_TRUE(layout.requires_mix_init);
    EXPECT_EQ(layout.mix_task_count, 0U);

    struct Tables {
        PercounterControl control{};
        std::array<PercounterCounter, 4> counters{};
    } tables;
    layout.control_offset = offsetof(Tables, control);
    layout.counters_offset = offsetof(Tables, counters);
    std::vector<uint64_t> notifications(header.notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = 0x1000 + i * 32;
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notifications));

    const auto dispatch = image.load<CalendarDispatch>(calendar_dispatch_offset(follower.dispatch_and_barriers));
    ASSERT_NE(dispatch.waits_offset, 0U);
    const auto wait = image.load<CalendarWait>(dispatch.waits_offset);
    const auto &producer = tables.counters[0];
    ASSERT_NE(producer.completion_notify_address, 0U);
    ASSERT_NE(producer.calendar_defer_bit, 0U);
    EXPECT_EQ(wait.read_cmd, producer.completion_notify_address | CALENDAR_WAIT_DEFER);
    EXPECT_EQ(wait.target & CALENDAR_COUNT_MASK, producer.completion_notify_target);
    EXPECT_EQ(static_cast<uint8_t>(wait.target >> 24), __builtin_ctz(producer.calendar_defer_bit));
    EXPECT_EQ(wait.target >> 32, 0U);
}

TEST(CalendarPhases, SharesOnlyOrdinarySummaryFollowers) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}};
    auto tasks = cube_tasks(fanins);
    tasks[2].active_mask = 2;
    tasks[2].core_type_index = 1;
    tasks[2].block_num = 4;
    const std::vector<CalendarRow> rows{
        {percounter_order_entry(0, 0, 1), CALENDAR_NO_JOIN}, {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(2, 0, 4), CALENDAR_NO_JOIN}, {percounter_order_entry(2, 1, 4), CALENDAR_NO_JOIN},
        {percounter_order_entry(2, 2, 4), CALENDAR_NO_JOIN}, {percounter_order_entry(2, 3, 4), CALENDAR_NO_JOIN},
    };
    range_calendar_detail::CalendarWaitPlan waits;
    ASSERT_TRUE(range_calendar_detail::plan_calendar_waits(tasks, rows, {0, 1, 2, 3, 4, 5, 6}, 0, waits));
    ASSERT_TRUE(waits.summarized_fanins[2]);
    EXPECT_EQ(waits.row_assignments[2].count, 1U);
    EXPECT_EQ(waits.row_assignments[3].count, 1U);
    EXPECT_EQ(waits.row_input_owners[2], CALENDAR_NO_INPUT_OWNER);
    EXPECT_EQ(waits.row_input_owners[3], CALENDAR_NO_INPUT_OWNER);
    EXPECT_EQ(waits.row_input_owners[4], 4U);
    EXPECT_EQ(waits.row_input_owners[5], 4U);
}

TEST(CalendarPhases, KeepsInputSharingWithinAClusterAndOrdersItsOwnerFirst) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {1}, {0}};
    auto tasks = cube_tasks(fanins);
    for (size_t id : {2, 3}) {
        tasks[id].active_mask = 2;
        tasks[id].core_type_index = 1;
    }
    tasks[3].block_num = 2;
    const std::vector<CalendarRow> rows{
        {percounter_order_entry(0, 0, 1), CALENDAR_NO_JOIN}, {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(2, 0, 1), CALENDAR_NO_JOIN}, {percounter_order_entry(3, 0, 2), CALENDAR_NO_JOIN},
        {percounter_order_entry(3, 1, 2), CALENDAR_NO_JOIN},
    };
    range_calendar_detail::CalendarWaitPlan plan;
    // Task 3's first AIV has an earlier packed row but a later topological gate.
    ASSERT_TRUE(range_calendar_detail::plan_calendar_waits(tasks, rows, {0, 2, 4, 5}, 0, plan));
    EXPECT_EQ(plan.row_input_owners[3], 4U);
    EXPECT_EQ(plan.row_input_owners[4], 4U);

    // Leave the sibling in a different cluster. Both blocks still wait directly.
    range_calendar_detail::CalendarWaitPlan separate_clusters;
    ASSERT_TRUE(range_calendar_detail::plan_calendar_waits(tasks, rows, {0, 2, 2, 4, 4, 5, 5}, 0, separate_clusters));
    EXPECT_TRUE(separate_clusters.row_waits[3]);
    EXPECT_TRUE(separate_clusters.row_waits[4]);
    EXPECT_EQ(separate_clusters.row_input_owners, std::vector<uint32_t>(rows.size(), CALENDAR_NO_INPUT_OWNER));

    tasks[3].sync_start = true;
    range_calendar_detail::CalendarWaitPlan synchronized;
    ASSERT_TRUE(range_calendar_detail::plan_calendar_waits(tasks, rows, {0, 2, 4, 5}, 0, synchronized));
    EXPECT_EQ(synchronized.row_input_owners, std::vector<uint32_t>(rows.size(), CALENDAR_NO_INPUT_OWNER));
}

TEST(CalendarPhases, ReducesTransitiveWaitsButKeepsTheFirstObservers) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}, {0, 1, 2}};
    auto tasks = cube_tasks(fanins);
    tasks[3].block_num = 2;
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, 2, {}, &plan));
    EXPECT_EQ(plan.waits.task_fanins[2], (std::vector<int32_t>{0, 1}));
    EXPECT_EQ(plan.waits.task_fanins[3], (std::vector<int32_t>{2}));
    EXPECT_FALSE(plan.waits.summarized_fanins[3]);
    EXPECT_EQ(tasks[3].fanin_count, 3);
    EXPECT_EQ(tasks[3].fanin_ids, fanins[3].data());
}

TEST(CalendarPhases, KeepsControlWaitOnTheLaneThatDidNotExecuteIt) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].active_mask = 0;
    tasks[0].core_type_index = 1;
    tasks[1].active_mask = 2;
    tasks[1].core_type_index = 1;
    tasks[1].block_num = 2;
    tasks[1].sync_start = true;

    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, 1, {}, &plan));
    EXPECT_EQ(plan.waits.task_fanins[1], (std::vector<int32_t>{0}));
    EXPECT_EQ(plan.waits.row_waits, (std::vector<bool>{false, false, true}));
}

TEST(CalendarEvents, MeasuresCohortTailFromTheLastEntry) {
    CalendarTiming sample{};
    sample.start = 10;
    sample.end = 40;
    sample.defer_register = 42;
    sample.defer_completion = 58;

    const auto middle = calendar_sample_cost(sample, 30);
    ASSERT_TRUE(middle);
    EXPECT_EQ(middle->occupancy_cycles, 12U);
    EXPECT_EQ(middle->defer_tail_cycles, 16U);

    const auto late = calendar_sample_cost(sample, 50);
    ASSERT_TRUE(late);
    EXPECT_EQ(late->occupancy_cycles, 1U);
    EXPECT_EQ(late->defer_tail_cycles, 8U);
}

TEST(CalendarPhases, OuterCalendarTrainingPublishesCompletePhaseSkeletonWith129OrdinaryPhases) {
    constexpr size_t ordinary_count = CalendarCache::DEFAULT_MAX_OUTER + 1;
    // Construct 129 ordinary tasks separated by 128 Graph invocations: under
    // two-level OuterCalendarPlan, all 129 ordinary phases belong to ONE
    // outer_calendars[outer_hash] entry rather than fragmenting or self-evicting.
    std::vector<TaskInput> outer;
    outer.reserve(ordinary_count * 2 - 1);
    std::vector<HostGraphTemplate> bodies(1);
    decltype(bodies[0].tasks)::value_type body_task{};
    body_task.subtask_total = 1;
    body_task.active_mask = 1;
    body_task.block_num = 1;
    body_task.sink = true;
    bodies[0].tasks.push_back(body_task);
    bodies[0].fanin_offsets = {0, 0};
    std::vector<GraphInvocationInput> invocations;
    invocations.reserve(ordinary_count - 1);
    std::vector<int32_t> prev_ids(ordinary_count * 2 - 1, -1);
    for (size_t i = 0; i < ordinary_count * 2 - 1; ++i) {
        TaskInput task{};
        task.block_num = 1;
        task.subtask_count = 1;
        task.active_mask = 1;
        if (i > 0) {
            prev_ids[i] = static_cast<int32_t>(i - 1);
            task.fanin_count = 1;
            task.fanin_ids = &prev_ids[i];
        }
        if (i % 2 == 1) {
            const int32_t inv_idx = static_cast<int32_t>(invocations.size());
            task.graph_invocation = inv_idx;
            invocations.push_back(GraphInvocationInput{static_cast<int64_t>(i), 0});
        }
        outer.push_back(task);
    }

    GraphPlanInput graph_plan{bodies.data(), bodies.size(), invocations.data(), invocations.size()};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph_plan, &phases));
    ASSERT_EQ(phases.size(), ordinary_count * 2 - 1);

    auto cache = std::make_shared<CalendarCache>();
    OuterCalendarTraining training;
    training.cache = cache;
    training.outer_hash = 0x1234ULL;
    training.cluster_count = 1;
    training.copy_outer_graph(outer, graph_plan, phases);
    std::vector<std::vector<CalendarTiming>> timings(ordinary_count, std::vector<CalendarTiming>(1));
    std::vector<const void *> timing_ptrs;
    for (size_t s = 0; s < ordinary_count; ++s) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(
            phases[training.ordinary_phase_indices[s]].tasks, 1, {}, plan.get(), {.stable_mix_blocks = true}
        ));
        training.baselines.push_back(std::move(plan));
        timings[s][0].start = 100;
        timings[s][0].end = 200;
        timing_ptrs.push_back(timings[s].data());
    }

    HostApiOps ops{};
    ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
        std::memcpy(dest, src, bytes);
        return 0;
    };
    const HostApi api(nullptr, 0, 0, &ops);
    training.finish(api, timing_ptrs);

    ASSERT_EQ(cache->outer_calendars.size(), 1U);
    const auto &published = cache->outer_calendars.at(0x1234ULL).plan;
    ASSERT_NE(published, nullptr);
    EXPECT_NE(published->plan_uid, 0U);
    EXPECT_EQ(published->initial_phase_count, ordinary_count * 2 - 1);
    EXPECT_EQ(published->placed_phase_count, ordinary_count * 2 - 1);
    EXPECT_EQ(published->ordinary_plans.size(), ordinary_count);
    ASSERT_EQ(published->graph_slots.size(), ordinary_count - 1);
    for (size_t g = 0; g < published->graph_slots.size(); ++g) {
        EXPECT_EQ(published->graph_slots[g].phase_index, static_cast<uint32_t>(g * 2 + 1));
        EXPECT_EQ(published->graph_slots[g].shell_task_id, static_cast<int64_t>(g * 2 + 1));
    }
}

TEST(CalendarPhases, TransitiveWaitProofStopsAtTheBitmapBoundary) {
    std::vector<std::vector<int32_t>> fanins(66);
    fanins[63] = {0};
    fanins[64] = {0, 63};
    fanins[65] = {0, 64};
    const auto tasks = cube_tasks(fanins);
    std::vector<uint64_t> local;
    ASSERT_TRUE(range_calendar_detail::calendar_transitive_waits(tasks, local));
    EXPECT_EQ(local[63], 0U);
    EXPECT_EQ(local[64], UINT64_C(1) << 63);
    EXPECT_EQ(local[65], UINT64_C(1) << 1);
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, 1, {}, &plan));
    EXPECT_EQ(plan.waits.task_fanins[64], (std::vector<int32_t>{63}));
    EXPECT_EQ(plan.waits.task_fanins[65], (std::vector<int32_t>{64}));
}

TEST(CalendarPhases, ProvesLongWaitsUsingRealDependencyChains) {
    constexpr uint32_t chain_length = 72;
    constexpr uint32_t independent = 1;
    constexpr uint32_t consumer = chain_length + 2;
    std::vector<TaskInput> tasks(consumer + 1);
    std::vector<int32_t> previous(tasks.size());
    for (uint32_t id = 2; id < consumer; ++id) {
        previous[id] = id == 2 ? 0 : id - 1;
        tasks[id].fanin_count = 1;
        tasks[id].fanin_ids = &previous[id];
    }

    const int32_t fanin[]{0, static_cast<int32_t>(independent), static_cast<int32_t>(consumer - 1)};
    tasks[consumer].fanin_count = 3;
    tasks[consumer].fanin_ids = fanin;

    const range_calendar_detail::CalendarWaitChains chains(tasks);
    EXPECT_TRUE(chains.orders(consumer, 0));
    EXPECT_FALSE(chains.orders(consumer, independent));
    EXPECT_FALSE(chains.orders(consumer, consumer - 1));

    CalendarPlan plan;
    for (auto &task : tasks)
        task.active_mask = 1;
    ASSERT_TRUE(build_static_calendar(tasks, 1, {}, &plan));
    EXPECT_EQ(plan.waits.task_fanins[consumer], (std::vector<int32_t>{1, static_cast<int32_t>(consumer - 1)}));
}

TEST(CalendarPhases, ReusesACompletedWaitOnlyAfterAnUnconditionalRowOnThatLane) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[1].block_num = 2;
    CalendarPlan ordinary;
    ASSERT_TRUE(build_static_calendar(tasks, 1, {}, &ordinary));
    EXPECT_EQ(ordinary.waits.row_waits, (std::vector<bool>{false, true, false}));

    tasks[1].has_predicate = true;
    CalendarPlan predicated;
    ASSERT_TRUE(build_static_calendar(tasks, 1, {}, &predicated));
    EXPECT_EQ(predicated.waits.row_waits, (std::vector<bool>{false, true, true}));
}

TEST(CalendarPhases, ControlRetirementProofIsScopedToTheActualLane) {
    for (const uint32_t controls : {1, 65}) {
        std::vector<std::vector<int32_t>> predecessors(controls + 2);
        predecessors[controls] = predecessors[controls + 1] = {0};
        auto tasks = cube_tasks(predecessors);
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            tasks[id].core_type_index = 1;
            tasks[id].active_mask = id < controls ? 0U : 2U;
        }
        calendar_detail::Shape shape;
        ASSERT_TRUE(calendar_detail::describe(tasks, 1, {}, &shape));
        calendar_detail::PlacementState state;
        state.workers.resize(3);
        state.free_at.resize(3);
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            const uint32_t mask = id == controls + 1 ? 4U : 2U;
            calendar_detail::append_block(&state, 1, tasks[id], shape.tasks[id], id, 0, {0, mask, 0}, id, {});
        }
        CalendarPlan plan;
        ASSERT_TRUE(calendar_detail::pack(state, tasks, shape.row_count, &plan));
        EXPECT_TRUE(plan.waits.task_fanins[controls].empty());
        EXPECT_EQ(plan.waits.task_fanins[controls + 1], (std::vector<int32_t>{0}));
    }
}

TEST(CalendarPhases, BackfillPreservesTheSelectedCubeGroupAgainstMix) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0}, {}, {}, {1}};
    auto tasks = cube_tasks(fanins);
    for (const auto task : {0, 1}) {
        tasks[task].active_mask = 2;
        tasks[task].core_type_index = 1;
    }
    for (const auto task : {4, 5}) {
        tasks[task].active_mask = 3;
        tasks[task].is_mix = true;
        tasks[task].subtask_count = 2;
    }
    const std::vector<CalendarRowCost> costs{{1, 9}, {1, 14}, {10, 0}, {7, 0}, {1, 0}, {1, 0}, {30, 0}, {30, 0}};
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, 1, costs, &plan, {.priority_window_cycles = 10, .fill_wait_gaps = true}));
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(tasks, 1, costs, &shape));
    ASSERT_TRUE(calendar_detail::validate_calendar_layout(tasks, 1, shape, plan));
    ASSERT_GE(plan.indices[1], 2U);
    EXPECT_EQ(percounter_order_task_id(plan.rows[0].entry), 3);
    EXPECT_EQ(percounter_order_task_id(plan.rows[1].entry), 2);
}

TEST(CalendarPhases, UnmeasuredVectorWaveUsesDistinctLanesWithoutAddingSyncStart) {
    for (int blocks : {3, 5}) {
        const auto phase = wave_phase({vector_wave(1), vector_wave(2, {0}), vector_wave(blocks, {0})}, false);
        PreparedOrdinaryCalendar prepared;
        ASSERT_TRUE(prepare_waves(phase, 2, prepared));
        unsigned lanes = 0;
        for (uint32_t worker = 2; worker < 6; ++worker) {
            unsigned count = 0;
            for (uint32_t i = prepared.layout.indexes[worker]; i < prepared.layout.indexes[worker + 1]; ++i) {
                if (percounter_order_task_id(prepared.layout.rows[i].entry) != 2) continue;
                EXPECT_EQ(prepared.row(i).flags & CALENDAR_EXEC_SYNC_START, 0U);
                ++count;
            }
            lanes += count != 0;
        }
        EXPECT_EQ(prepared.layout.rows.size(), static_cast<size_t>(blocks + 3));
        if (blocks == 3) EXPECT_EQ(lanes, 3U);
    }
}

TEST(CalendarPhases, UnmeasuredSiblingVectorsShareAFullWaveBeforeTheirNarrowTails) {
    // t1 competes with the two ready V2 -> V1 branches for four Vectors.
    const auto phase = wave_phase(
        {cube_wave(2), vector_wave(4, {0}), vector_wave(2, {0}), vector_wave(2, {0}), vector_wave(1, {2}),
         vector_wave(1, {3})},
        false
    );
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, &plan));
    for (unsigned worker = 2; worker < 6; ++worker) {
        ASSERT_LT(plan.indices[worker], plan.indices[worker + 1]);
        const auto first = percounter_order_task_id(plan.rows[plan.indices[worker]].entry);
        EXPECT_TRUE(first == 2 || first == 3);
    }
}

TEST(CalendarPhases, PackNarrowInputsWithTheSecondVectorWaveOnlyWhenTheyFit) {
    // V6 and two V2 siblings overflow eight Vectors. Both siblings
    // feed later joins with V6. A second V3 leaves room for both.
    auto phase = wave_phase(
        {vector_wave(8), vector_wave(2, {0}), vector_wave(2, {0}), vector_wave(6, {0}), vector_wave(3, {3}),
         vector_wave(1, {1, 3}), vector_wave(1, {2, 3})},
        false
    );
    for (int width : {3, 5}) {
        phase.tasks[4].block_num = width;
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(phase.tasks, 4, {}, &plan));
        unsigned direct = 0;
        for (uint32_t w = 4; w < 12; ++w) {
            const auto pos = plan.indices[w] + 1;
            if (pos < plan.indices[w + 1] && percounter_order_task_id(plan.rows[pos].entry) == 3) ++direct;
        }
        EXPECT_EQ(direct, width == 3 ? 6U : 4U);
    }
}

void expect_first_task(const CalendarPhase &phase, uint32_t clusters, uint32_t worker, uint32_t expected) {
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, &plan));
    ASSERT_LT(plan.indices[worker], plan.indices[worker + 1]);
    EXPECT_EQ(percounter_order_task_id(plan.rows[plan.indices[worker]].entry), expected);
}

TEST(CalendarPhases, PreferTheSharedInputToSeveralFullMixWaves) {
    auto phase = wave_phase({mix_wave(2), vector_wave(1), mix_wave(2, {1}), mix_wave(2, {1})});
    expect_first_task(phase, 2, 2, 1);
    phase.tasks[1].phase_anchor = true;
    expect_first_task(phase, 2, 2, 0);
}

TEST(CalendarPhases, NarrowVectorCanYieldToAnotherConsumerOfItsInput) {
    // Vector t1 and Cube t2 both read t0 and feed the same Vector join.
    // Only the cold placement can reserve the first Vector wave for t3.
    auto phase = wave_phase(
        {cube_wave(1), vector_wave(1, {0}), cube_wave(2, {0}), vector_wave(4, {0}), vector_wave(2, {1, 2})}, false
    );
    expect_first_task(phase, 2, 2, 3);
    phase.tasks[1].phase_anchor = true;
    expect_first_task(phase, 2, 2, 1);
}

TEST(CalendarPhases, PrepareTheLaterCubeInputBesideAnEarlierFullCube) {
    // t0 -> t1 -> t2 (C3) -> t3 and independent t4 -> t5 (C3) -> t6 -> t7.
    // Without the tie, t4 can take all six Vector lanes before t1.
    auto phase = wave_phase(
        {cube_wave(1), vector_wave(3, {0}), cube_wave(3, {1}), vector_wave(1, {2}), vector_wave(6), cube_wave(3, {4}),
         vector_wave(1, {5}), vector_wave(1, {6})}
    );
    for (bool anchored : {false, true}) {
        SCOPED_TRACE(anchored);
        phase.tasks[4].phase_anchor = anchored;
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(phase.tasks, 3, {}, &plan));
        for (unsigned lane = 0; lane < 3; ++lane) {
            unsigned row = plan.indices[lane] + (lane == 0 ? 1 : 0);
            ASSERT_LT(row, plan.indices[lane + 1]);
            EXPECT_EQ(percounter_order_task_id(plan.rows[row].entry), anchored ? 5U : 2U);
        }
        EXPECT_EQ(phase.tasks[4].fanin_count, 0);
    }
    // t3 uses one Vector. Both consecutive readers must fit beside it.
    phase.tasks[4].phase_anchor = false;
    for (int width : {5, 6}) {
        phase.tasks[7].block_num = width;
        std::vector<std::vector<uint32_t>> users{{1}, {2}, {3}, {}, {5}, {6}, {7}, {}};
        std::vector<uint32_t> required{0, 1, 1, 1, 0, 1, 1, 1};
        std::vector<uint64_t> priority(phase.tasks.size());
        calendar_detail::pipeline_cube_waves(phase.tasks, 3, users, required, priority);
        EXPECT_EQ(priority[6], width == 5 ? 1U : 0U);
        EXPECT_EQ(priority[7], priority[6]);
    }
}

TEST(CalendarPhases, UnmeasuredVectorTiePrefersTheWaveThatUnlocksCubeWork) {
    for (bool needs_both : {false, true}) {
        std::vector<int32_t> inputs{1};
        if (needs_both) inputs.push_back(0);
        const auto phase = wave_phase({vector_wave(4), vector_wave(4), cube_wave(1, inputs)});
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, &plan));
        for (unsigned w = 2; w < 6; ++w) {
            ASSERT_EQ(plan.indices[w + 1] - plan.indices[w], 2U);
            EXPECT_EQ(percounter_order_task_id(plan.rows[plan.indices[w]].entry), needs_both ? 0U : 1U);
        }
    }
}

TEST(CalendarPhases, PreferPartialMixFeedingAFullMixOnlyWhenFreeToMove) {
    auto phase = wave_phase({mix_wave(3), mix_wave(2), mix_wave(3, {1})});
    expect_first_task(phase, 3, 0, 1);
    phase.tasks[1].sync_start = true;
    expect_first_task(phase, 3, 0, 0);
}

TEST(CalendarPhases, UnmeasuredWideCubeCanUnlockANarrowerJoin) {
    for (int blocks : {1, 2, 3}) {
        const auto phase = wave_phase({cube_wave(4), cube_wave(3), vector_wave(1), vector_wave(blocks, {1, 2})}, false);
        expect_first_task(phase, 4, 0, blocks < 3 ? 1U : 0U);
    }
}

TEST(CalendarPhases, UnmeasuredCubeSiblingsGiveTheSerialTailFirstChoice) {
    // Both C2 branches fit at once. The second feeds one Vector and
    // keeps its first choice only if the other branch also fits.
    const auto phase = wave_phase(
        {vector_wave(1), cube_wave(2, {0}), cube_wave(2, {0}), vector_wave(2, {1}), vector_wave(1, {2})}, false
    );
    expect_first_task(phase, 4, 0, 2);
    expect_first_task(phase, 3, 0, 1);
}

TEST(CalendarPhases, TiedVectorsAfterMixPreferTheShorterClusterHistory) {
    // V2 occupies both Vectors of cluster 0. After MIX2, all four
    // Vectors are equally available but cluster 1 has shorter lanes.
    const auto phase = wave_phase({vector_wave(2), mix_wave(2, {0}), vector_wave(2, {1})}, false);
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, &plan));
    for (auto worker : {4U, 5U}) {
        ASSERT_EQ(plan.indices[worker + 1] - plan.indices[worker], 2U);
        EXPECT_EQ(percounter_order_task_id(plan.rows[plan.indices[worker] + 1].entry), 2);
    }
}

TEST(CalendarPhases, SchedulesIndependentCubeWorkBeforeASideBranchWithSlack) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {}, {0, 2}};
    auto tasks = cube_tasks(fanins);
    tasks[2].active_mask = 2;
    tasks[2].core_type_index = 1;
    const std::vector<CalendarRowCost> costs{{20, 0}, {15, 0}, {80, 0}, {10, 0}};

    CalendarPlan baseline, delayed;
    ASSERT_TRUE(build_static_calendar(tasks, 1, costs, &baseline));
    ASSERT_TRUE(build_static_calendar(tasks, 1, costs, &delayed, {.side_branch_window = 16}));
    ASSERT_GE(baseline.indices[1], 2U);
    ASSERT_GE(delayed.indices[1], 2U);
    EXPECT_EQ(percounter_order_task_id(baseline.rows[0].entry), 0);
    EXPECT_EQ(percounter_order_task_id(delayed.rows[0].entry), 1);
    EXPECT_EQ(percounter_order_task_id(delayed.rows[1].entry), 0);
    const auto replay = evaluate_static_calendar(tasks, 1, delayed, costs);
    ASSERT_TRUE(replay);
    EXPECT_EQ(replay->zero_cycles, 90U);
}

TEST(CalendarEvents, ScoresTheWaitProtocolOfEachPlacement) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}};
    auto tasks = cube_tasks(fanins);
    tasks[2].block_num = 2;
    const std::vector<CalendarRowCost> costs{{8, 0}, {8, 0}, {8, 0}, {1, 0}};
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(tasks, 2, costs, &shape));
    const auto pack = [&](uint32_t second_consumer_cluster, CalendarPlan *plan) {
        calendar_detail::PlacementState state;
        state.workers.resize(6);
        state.free_at.resize(6);
        const auto append = [&](uint32_t task, uint32_t block, uint32_t cluster) {
            calendar_detail::append_block(
                &state, 2, tasks[task], shape.tasks[task], task, block, {cluster, 1, 0}, 0, costs
            );
        };
        append(0, 0, 0);
        append(1, 0, 1);
        append(2, 0, 0);
        append(2, 1, second_consumer_cluster);
        return calendar_detail::pack(state, tasks, shape.row_count, plan);
    };

    CalendarPlan summarized;
    CalendarPlan direct;
    ASSERT_TRUE(pack(1, &summarized));
    ASSERT_TRUE(pack(0, &direct));
    ASSERT_TRUE(summarized.waits.summarized_fanins[2]);
    ASSERT_FALSE(direct.waits.summarized_fanins[2]);
    const auto summarized_replay = evaluate_static_calendar(tasks, 2, summarized, costs);
    const auto direct_replay = evaluate_static_calendar(tasks, 2, direct, costs);
    ASSERT_TRUE(summarized_replay);
    ASSERT_TRUE(direct_replay);
    EXPECT_EQ(summarized_replay->zero_cycles, 16U);
    EXPECT_EQ(direct_replay->zero_cycles, 17U);

    uint64_t summarized_cycles = 0;
    uint64_t direct_cycles = 0;
    CalendarEventCosts timing;
    timing.direct_observe_cycles = 1;
    timing.fanin_credit_cycles = 4;
    timing.fanin_observe_cycles = 2;
    ASSERT_TRUE(evaluate_calendar_events(tasks, 2, summarized, costs, timing, &summarized_cycles));
    ASSERT_TRUE(evaluate_calendar_events(tasks, 2, direct, costs, timing, &direct_cycles));
    EXPECT_EQ(summarized_cycles, 22U);
    EXPECT_EQ(direct_cycles, 19U);  // The second direct consumer reuses its lane observation.
}

TEST(CalendarEvents, ScoresEmittedExitBarrierInsteadOfItsReplacedDoneWait) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].block_num = clusters;
    tasks[0].sync_start = true;
    tasks[0].barrier_resources_available = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    const auto &phase = phases.front();
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, &plan));
    const std::vector<CalendarRowCost> work{{10, 0}, {4, 0}, {2, 0}};
    CalendarEventCosts timing;
    timing.direct_observe_cycles = 8;
    timing.barrier_exit_cycles = 3;
    uint64_t software = 0;
    uint64_t emitted = 0;
    ASSERT_TRUE(evaluate_calendar_events(phase.tasks, clusters, plan, work, timing, &software));
    ASSERT_TRUE(evaluate_calendar_protocol(phase, clusters, plan, work, timing, &emitted, true));
    EXPECT_EQ(software, 20U);
    EXPECT_EQ(emitted, 15U);
}

TEST(CalendarPhases, ChargesStableMixBlocksToTheirActualClusters) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[1].is_mix = true;
    tasks[1].block_num = clusters;
    tasks[1].subtask_count = 3;
    tasks[1].active_mask = 7;
    tasks[1].sync_start = true;
    const std::vector<CalendarRowCost> costs{{20}, {40}, {1}, {1}, {5}, {1}, {1}, {2}};

    CalendarPlan ordinary, stable;
    ASSERT_TRUE(build_static_calendar(tasks, clusters, costs, &ordinary));
    ASSERT_TRUE(build_static_calendar(tasks, clusters, costs, &stable, {.stable_mix_blocks = true}));
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(tasks, clusters, costs, &shape));
    ASSERT_TRUE(calendar_detail::validate_calendar_layout(tasks, clusters, shape, stable));
    for (uint32_t worker = 0; worker < clusters * calendar_detail::lane_count; ++worker) {
        for (uint32_t row = stable.indices[worker]; row < stable.indices[worker + 1]; ++row) {
            const auto entry = stable.rows[row].entry;
            if (percounter_order_task_id(entry) == 1)
                EXPECT_EQ(percounter_order_block_idx(entry), calendar_detail::worker_cluster(clusters, worker));
        }
    }
    // The ordinary cohort puts logical block zero on the first free cluster.
    // Using cluster order leaves cluster one available for the next Cube.
    ASSERT_GT(ordinary.indices[1], 0U);
    ASSERT_GT(stable.indices[2], stable.indices[1]);
    EXPECT_EQ(percounter_order_task_id(ordinary.rows[ordinary.indices[1] - 1].entry), 2);
    EXPECT_EQ(percounter_order_task_id(stable.rows[stable.indices[2] - 1].entry), 2);
}

TEST(CalendarEvents, ADelayedOwnerDoesNotHoldTheFollowerAfterItsDoneProbe) {
    calendar_detail::CalendarEventGraph graph(1);
    const auto start = graph.add_event();
    const auto arrival = graph.add_event();
    const auto owner = graph.add_event();
    const auto done = graph.add_event();
    const auto ready = graph.add_event();
    const auto exit = graph.add_event();
    graph.link(start, owner, 200);
    graph.link(start, done, 66);
    graph.add_follower({arrival, owner, done, false}, ready);
    graph.link(ready, exit, 100);

    CalendarEventCosts costs;
    costs.direct_observe_cycles = 4;
    uint64_t cycles = 0;
    ASSERT_TRUE(graph.replay(costs, cycles));
    // DONE misses the first probe at cycle 64 and is observed at 64 + 4 + 64 + 4.
    EXPECT_EQ(cycles, 236U);
}

TEST(CalendarEvents, ChargesDirectProbesInWaitListOrder) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}};
    auto tasks = cube_tasks(fanins);
    const std::vector<CalendarRowCost> row_costs{{2, 0}, {10, 0}, {1, 0}};
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(tasks, 3, row_costs, &shape));
    calendar_detail::PlacementState state;
    state.workers.resize(9);
    state.free_at.resize(9);
    for (uint32_t task = 0; task < 3; ++task) {
        calendar_detail::append_block(&state, 3, tasks[task], shape.tasks[task], task, 0, {task, 1, 0}, 0, row_costs);
    }

    CalendarEventCosts costs;
    costs.direct_observe_cycles = 3;
    CalendarPlan plan;
    uint64_t cycles = 0;
    ASSERT_TRUE(calendar_detail::pack(state, tasks, shape.row_count, &plan));
    ASSERT_TRUE(evaluate_calendar_events(tasks, 3, plan, row_costs, costs, &cycles));
    EXPECT_EQ(cycles, 14U);
    const int32_t reversed[] = {1, 0};
    tasks[2].fanin_ids = reversed;
    ASSERT_TRUE(calendar_detail::pack(state, tasks, shape.row_count, &plan));
    ASSERT_TRUE(evaluate_calendar_events(tasks, 3, plan, row_costs, costs, &cycles));
    EXPECT_EQ(cycles, 17U);
}

TEST(CalendarEvents, AHelperServicesReleasedCreditsSerially) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {}, {}, {0, 1, 2, 3}};
    auto tasks = cube_tasks(fanins);
    for (size_t i = 0; i < 4; ++i) {
        tasks[i].active_mask = 2;
        tasks[i].core_type_index = 1;
    }
    tasks[4].block_num = 2;
    const std::vector<CalendarRowCost> row_costs{{10, 0}, {6, 0}, {9, 0}, {7, 0}, {1, 0}, {1, 0}};
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(tasks, 2, row_costs, &shape));
    calendar_detail::PlacementState state;
    state.workers.resize(6);
    state.free_at.resize(6);
    for (uint32_t task = 0; task < 4; ++task) {
        const calendar_detail::Placement placement{task / 2, (task % 2 == 0) ? 2U : 4U, 0};
        calendar_detail::append_block(&state, 2, tasks[task], shape.tasks[task], task, 0, placement, 0, row_costs);
    }
    for (uint32_t block = 0; block < 2; ++block) {
        calendar_detail::append_block(&state, 2, tasks[4], shape.tasks[4], 4, block, {block, 1, 0}, 0, row_costs);
    }
    CalendarPlan plan;
    ASSERT_TRUE(calendar_detail::pack(state, tasks, shape.row_count, &plan));
    ASSERT_TRUE(plan.waits.summarized_fanins[4]);

    CalendarEventCosts costs;
    costs.fanin_credit_cycles = 4;
    uint64_t cycles = 0;
    ASSERT_TRUE(evaluate_calendar_events(tasks, 2, plan, row_costs, costs, &cycles));
    EXPECT_EQ(cycles, 16U);
}

TEST(CalendarEvents, JoinsLocalMixRolesBeforeTheStartCohort) {
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {}};
    auto tasks = cube_tasks(fanins);
    tasks[1].active_mask = 2;
    tasks[1].core_type_index = 1;
    tasks[2].active_mask = 3;
    tasks[2].is_mix = true;
    tasks[2].sync_start = true;
    tasks[2].subtask_count = 2;
    tasks[2].block_num = 2;
    const std::vector<CalendarRowCost> row_costs{{5, 0}, {2, 0}, {1, 0}, {1, 0}, {1, 0}, {1, 0}};
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(tasks, 2, row_costs, &shape));
    calendar_detail::PlacementState state;
    state.workers.resize(6);
    state.free_at.resize(6);
    const auto append = [&](uint32_t task, uint32_t block, uint32_t cluster) {
        calendar_detail::append_block(
            &state, 2, tasks[task], shape.tasks[task], task, block, {cluster, tasks[task].active_mask, 0}, 0, row_costs
        );
    };
    append(0, 0, 0);
    append(1, 0, 1);
    append(2, 0, 0);
    append(2, 1, 1);
    CalendarPlan plan;
    ASSERT_TRUE(calendar_detail::pack(state, tasks, shape.row_count, &plan));

    CalendarEventCosts costs;
    costs.row_prepare_cycles = 1;
    costs.mix_arrival_cycles = 2;
    costs.mix_release_cycles = 4;
    costs.mix_follower_observe_cycles = 1;
    costs.entry_cycles = 5;
    uint64_t cycles = 0;
    ASSERT_TRUE(evaluate_calendar_events(tasks, 2, plan, row_costs, costs, &cycles));
    EXPECT_EQ(cycles, 25U);
}

TEST(CalendarEvents, RejectsALaneOrderThatInvertsAnExecutionDependency) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    const auto tasks = cube_tasks(fanins);
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, 1, {}, &plan));
    ASSERT_EQ(plan.rows.size(), 2U);
    std::swap(plan.rows[0], plan.rows[1]);
    std::swap(plan.logical_row_by_packed[0], plan.logical_row_by_packed[1]);
    plan.waits.row_waits = {true, false};

    uint64_t cycles = 123;
    EXPECT_FALSE(evaluate_calendar_events(tasks, 1, plan, {}, {}, &cycles));
    EXPECT_EQ(cycles, 123U);
}

TEST(CalendarPhases, KeepsGraphBodyShapesAndOwnsDependenciesAfterMove) {
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{7, true, false, 2, 6}, {0, false, false, 1, 0}, {2, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0, 1, 2};
    const int32_t indices[] = {0, 1};
    ASSERT_EQ(build_graph_template(shapes, 3, offsets, indices, 2, 6, &body).status, TemplateStatus::OK);

    std::vector<TaskInput> outer(1);
    outer[0].graph_invocation = 0;
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graph{&body, 1, &invocation, 1};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
    ASSERT_EQ(phases.size(), 1U);
    body = HostGraphTemplate{};
    // Force relocation of the phase records after the source template dies.
    phases.reserve(phases.capacity() + 1);

    const auto &phase = phases.front();
    EXPECT_EQ(phase.task_ids, (std::vector<uint32_t>{0, 1, 2}));
    ASSERT_EQ(phase.tasks.size(), 3U);
    EXPECT_TRUE(phase.tasks[0].is_mix);
    EXPECT_TRUE(phase.tasks[0].sync_start);
    EXPECT_EQ(phase.tasks[0].active_mask, 7U);
    EXPECT_EQ(phase.tasks[0].block_num, 2);
    EXPECT_EQ(phase.tasks[0].subtask_count, 3);
    EXPECT_EQ(phase.tasks[1].active_mask, 0U);
    EXPECT_EQ(phase.tasks[1].core_type_index, 1U);
    EXPECT_TRUE(phase.tasks[1].inline_completed);
    EXPECT_EQ(phase.tasks[2].active_mask, 2U);
    EXPECT_EQ(phase.tasks[1].fanin_count, 0);
    ASSERT_EQ(phase.tasks[2].fanin_count, 1);
    EXPECT_EQ(phase.tasks[2].fanin_ids[0], 0);
}

TEST(CalendarPhases, ReportsInvalidWorkerTopology) {
    HostGraphTemplate body;
    const BodyTaskShape shape{1, false, false, 1, 1};
    const int32_t offsets[] = {0, 0};
    const auto result = build_graph_template(&shape, 1, offsets, nullptr, 0, 2, &body);
    EXPECT_EQ(result.status, TemplateStatus::MALFORMED);
    EXPECT_STREQ(result.reason, "invalid worker topology");
}

TEST(CalendarPhases, CountsOnlyDeferredGraphRows) {
    BodyTaskShape shapes[] = {{7, true, false, 2, 6}, {2, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0, 0};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(shapes, 2, offsets, nullptr, 0, 6, &body).status, TemplateStatus::OK);
    EXPECT_EQ(body.defer_rows, 0U);

    shapes[0].may_defer = true;
    ASSERT_EQ(build_graph_template(shapes, 2, offsets, nullptr, 0, 6, &body).status, TemplateStatus::OK);
    EXPECT_EQ(body.defer_rows, 6U);
}

TEST(CalendarPhases, PredicatedGraphChildPreservesCooperativeShape) {
    HostGraphTemplate body;
    const int32_t offsets[] = {0, 0};
    const BodyTaskShape single{1, false, true, 1, 1};
    EXPECT_EQ(build_graph_template(&single, 1, offsets, nullptr, 0, 6, &body).status, TemplateStatus::OK);
    const BodyTaskShape cooperative[] = {{3, false, true, 1, 2}, {1, false, true, 2, 2}, {7, true, true, 32, 96}};
    for (const auto &shape : cooperative) {
        const auto result = build_graph_template(&shape, 1, offsets, nullptr, 0, 96, &body);
        ASSERT_EQ(result.status, TemplateStatus::OK);
        EXPECT_TRUE(body.tasks[0].has_predicate);
        EXPECT_EQ(body.tasks[0].subtask_total, shape.total_required_subtasks);
        EXPECT_EQ(body.tasks[0].block_num, shape.block_num);
    }
}

TEST(CalendarPhases, RejectsInconsistentGraphsAndPreservesThePreviousResult) {
    HostGraphTemplate body;
    const BodyTaskShape shapes[] = {{1, false, false, 1, 1}};
    const int32_t offsets[] = {0, 0};
    const int32_t empty_fanin[] = {0};
    ASSERT_EQ(build_graph_template(shapes, 1, offsets, empty_fanin, 0, 6, &body).status, TemplateStatus::OK);

    std::vector<CalendarPhase> phases;
    const std::vector<std::vector<int32_t>> no_fanins{{}, {}};
    auto outer = cube_tasks(no_fanins);
    outer[0].inline_completed = true;
    const GraphInvocationInput invocation{1, 0};
    const GraphPlanInput graph{&body, 1, &invocation, 1};
    outer[1].graph_invocation = 0;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));

    const int32_t forward_dependency = 1;
    outer[0].fanin_count = 1;
    outer[0].fanin_ids = &forward_dependency;
    EXPECT_FALSE(plan_calendar_phases(outer, graph, &phases));

    outer[0].fanin_count = 0;
    body.fanin_offsets = {0, -1};
    EXPECT_FALSE(plan_calendar_phases(outer, graph, &phases));

    ASSERT_EQ(phases.size(), 1U);
    EXPECT_EQ(phases[0].invocation, 0);
    EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{0}));
}

TEST(CalendarPhases, OrdinaryCalendarRejectsGraphProgressSlot) {
    PercounterControl control{};
    CalendarRangeHeader header{};
    header.worker_count = PLATFORM_CORES_PER_BLOCKDIM;
    header.lanes_offset = sizeof(header);
    header.source_bytes = header.lanes_offset + header.worker_count * sizeof(CalendarLane);
    header.execution_bytes = header.source_bytes;
    control.calendar_offset = sizeof(control);
    control.image_bytes = control.calendar_offset + header.execution_bytes;
    ASSERT_TRUE(validate_calendar_assembly(&control, header));

    header.progress_notify = 32;
    EXPECT_FALSE(validate_calendar_assembly(&control, header));
}

TEST(CalendarPhases, GraphPrefetchMatchesMaterializedArgumentAddresses) {
    const auto recorded_graph = make_test_graph_image(0x1234, 0x1000);
    const TestGraphImageObject object(recorded_graph);
    const auto view = object.view();
    GraphImageValue decoded{};
    ASSERT_TRUE(graph_image_decode_framed(view, object.image_offset(), &decoded));
    HostGraphTemplate graph;
    ASSERT_EQ(read_graph_template(view, decoded, 3, &graph).status, TemplateStatus::OK);

    OuterHeap heap(recorded_graph, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
    auto *execution = heap.initialize_execution(object, 0x2000, 17);
    ASSERT_NE(execution, nullptr);
    ASSERT_TRUE(graph_execution_materialize_body(*execution, heap.image()));
    graph_execution_publish_materialized(*execution);
    ASSERT_EQ(graph.tasks.size(), 2U);
    for (int32_t i = 0; i != 2; ++i) {
        const auto &prefetch = graph.tasks[i].prefetch;
        const auto args = reinterpret_cast<uintptr_t>(execution->kernel_arguments(i));
        const auto tensors = reinterpret_cast<uintptr_t>(execution->task_at(i).payload.tensor_data());
        EXPECT_EQ(args - prefetch.tensor_distance, tensors);
        EXPECT_EQ(prefetch.argument_bytes, 64U);
        EXPECT_EQ(prefetch.tensor_bytes, 128U);
    }
}

TEST(CalendarPhases, WholeGraphRejectsOverlappingArgumentSpans) {
    for (bool tensor : {true, false}) {
        auto recorded = make_test_graph_image(0x1234, 0x1000);
        const auto *graph = reinterpret_cast<const Graph *>(recorded.data());
        auto *tasks = reinterpret_cast<GraphSubTask *>(recorded.data() + graph->off_sub_tasks);
        if (tensor) tasks[1].tensor_offset = 0;
        else tasks[1].scalar_offset = 0;
        const TestGraphImageObject object(recorded);
        OuterHeap heap(recorded, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
        auto *execution = heap.initialize_execution(object, 0x2000, 17);
        ASSERT_NE(execution, nullptr);
        EXPECT_FALSE(graph_execution_materialize_body(*execution, heap.image()));
        EXPECT_EQ(graph_execution_phase(*execution), GraphExecutionPhase::SUBMITTED);
    }
}

TEST(CalendarPhases, KeepsHardwareCompletionWithinRepeatedGraphPhases) {
    constexpr uint32_t clusters = 2;
    const BodyTaskShape mix{7, true, false, clusters, clusters * 3};
    const BodyTaskShape body_tasks[]{mix, mix};
    const int32_t fanin_offsets[]{0, 0, 1};
    const int32_t fanin[]{0};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(body_tasks, 2, fanin_offsets, fanin, 1, 6, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}};
    const GraphPlanInput graphs{&body, 1, invocations, 2};
    const std::vector<std::vector<int32_t>> outer_fanins{{}, {0}};
    auto outer = cube_tasks(outer_fanins);
    outer[0].graph_invocation = 0;
    outer[1].graph_invocation = 1;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 2U);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true}));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(
        {{&phases[0], plan, false}, {&phases[1], plan, false}}, graphs, outer.size(), clusters, &image
    ));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.barrier_count, 2U);
    EXPECT_EQ(header.boundary_count, 1U);
    EXPECT_EQ(header.initial_graph_invocation, 1U);
    for (uint32_t i = 0; i < header.barrier_count; ++i)
        EXPECT_EQ(
            image.load<CalendarBarrierKind>(header.barrier_kinds_offset + i * sizeof(CalendarBarrierKind)),
            CalendarBarrierKind::Mix
        );

    const auto range = image.load<CalendarRange>(header.range_offset);
    ASSERT_EQ(range.row_count, 2U);
    const auto producer = image.load<CalendarExecutionRow>(range.rows_offset);
    const auto consumer = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
    EXPECT_NE(producer.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0);
    EXPECT_EQ(consumer.wait_count, 0U);
}

TEST(CalendarPhases, SameBoundariesOnActiveAndEmptyLanes) {
    const BodyTaskShape cube{1, false, false, 1, 1};
    BodyTaskShape deferred_cube = cube;
    deferred_cube.may_defer = true;
    HostGraphTemplate bodies[2];
    const int32_t short_offsets[]{0, 0};
    const int32_t long_offsets[]{0, 0, 1};
    const int32_t producer[]{0};
    const BodyTaskShape long_body[]{cube, deferred_cube};
    ASSERT_EQ(build_graph_template(&cube, 1, short_offsets, nullptr, 0, 3, &bodies[0]).status, TemplateStatus::OK);
    ASSERT_EQ(build_graph_template(long_body, 2, long_offsets, producer, 1, 3, &bodies[1]).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 1}, {2, 0}};
    const GraphPlanInput graphs{bodies, 2, invocations, 3};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    for (int i = 0; i < 3; ++i)
        outer[i].graph_invocation = i;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 3U);
    auto short_plan = std::make_shared<CalendarPlan>();
    auto long_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, short_plan.get()));
    ASSERT_TRUE(build_static_calendar(phases[1].tasks, 1, {}, long_plan.get()));

    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(
        {{&phases[0], short_plan, false}, {&phases[1], long_plan, false}, {&phases[2], short_plan, true}}, graphs,
        outer.size(), 1, &image
    ));
    const auto header = image.load<CalendarRangeHeader>(0);
    EXPECT_EQ(header.boundary_count, 2U);
    EXPECT_EQ(header.initial_graph_invocation, 1U);
    EXPECT_EQ(header.source_bytes, image.bytes.size());
    ASSERT_GT(header.execution_bytes, header.source_bytes);
    ASSERT_EQ(header.range_count, 3U);
    ASSERT_EQ(header.worker_count, 3U);
    const auto first = image.load<CalendarRange>(header.range_offset);
    const auto third = image.load<CalendarRange>(header.range_offset + 2 * sizeof(CalendarRange));
    EXPECT_EQ(first.rows_offset, third.rows_offset);
    EXPECT_NE(first.binding_offset, third.binding_offset);
    EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);

    // Host uploads only [0, source_bytes); AICPU assembles every lane into [source_bytes, execution_bytes).
    std::vector<uint8_t> allocation(header.execution_bytes + 127, 0);
    void *aligned = allocation.data();
    size_t capacity = allocation.size();
    ASSERT_NE(std::align(128, header.execution_bytes, aligned, capacity), nullptr);
    auto *base = static_cast<uint8_t *>(aligned);
    std::memcpy(base, image.bytes.data(), header.source_bytes);
    const auto &wire = *reinterpret_cast<const CalendarRangeHeader *>(base);
    auto *lanes = reinterpret_cast<CalendarLane *>(base + wire.lanes_offset);
    for (uint32_t worker = 0; worker < header.worker_count; ++worker) {
        SCOPED_TRACE(worker);
        ASSERT_TRUE(assemble_calendar_lane(base, wire, worker));
        const auto &lane = lanes[worker];
        EXPECT_GT(lane.dispatch_replica_stride, 0U);
        std::vector<uint32_t> expected_dispatches;
        const auto *indices = reinterpret_cast<const uint32_t *>(base + wire.worker_index_offset);
        const auto *sources = reinterpret_cast<const CalendarRange *>(base + wire.range_offset);
        for (uint32_t r = indices[worker]; r < indices[worker + 1]; ++r) {
            const auto &range = sources[r];
            EXPECT_EQ(range.dispatch_replica_stride, lane.dispatch_replica_stride);
            const auto *rows = reinterpret_cast<const CalendarExecutionRow *>(base + range.rows_offset);
            for (uint32_t j = 0; j < range.row_count; ++j)
                expected_dispatches.push_back(
                    range.binding_offset + calendar_dispatch_offset(rows[j].dispatch_and_barriers)
                );
        }
        std::vector<uint32_t> actual_dispatches;
        std::vector<uint32_t> ordinals;
        size_t defer_waits = 0;
        const auto *lane_rows = reinterpret_cast<const CalendarExecutionRow *>(base + lane.rows_offset);
        for (uint32_t i = 0; i < lane.row_count; ++i) {
            const auto &row = lane_rows[i];
            EXPECT_EQ(
                (row.flags & CALENDAR_EXEC_NEXT_SYNC_ALL) != 0,
                i + 1 < lane.row_count && calendar_row_is_sync_all(lane_rows[i + 1].flags)
            );
            if (!calendar_row_is_sync_all(row.flags)) {
                actual_dispatches.push_back(calendar_dispatch_offset(row.dispatch_and_barriers));
                continue;
            }
            ordinals.push_back(row.mix_delta);
            defer_waits += row.wait_count;
        }
        EXPECT_EQ(actual_dispatches, expected_dispatches);
        EXPECT_EQ(ordinals, (std::vector<uint32_t>{1, 2}));
        EXPECT_EQ(defer_waits, worker == 0 ? 1U : 0U);
        EXPECT_EQ(lane.row_count, worker == 0 ? 6U : 2U);
        if (worker != 0) EXPECT_EQ(lane.business_end, 0U);
    }
    --lanes[0].row_count;
    EXPECT_FALSE(assemble_calendar_lane(base, wire, 0));
}

inline void build_test_range_image(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graphs, uint32_t clusters, RangeCalendarImage *image,
    int diag_mod = 0
) {
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    std::vector<std::shared_ptr<CalendarPlan>> plans(phases.size());
    std::vector<RangeCalendarInput> inputs;
    for (size_t p = 0; p < phases.size(); ++p) {
        plans[p] = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[p].tasks, clusters, {}, plans[p].get()));
        const bool diag = diag_mod < 0 ? true : (diag_mod > 0 && (p % static_cast<size_t>(diag_mod)) == 0);
        inputs.push_back({&phases[p], plans[p], diag});
    }
    ASSERT_TRUE(build_range_calendar(inputs, graphs, static_cast<uint32_t>(outer.size()), clusters, image));
}

inline uint8_t *make_aligned_source_copy(const RangeCalendarImage &image, std::vector<uint8_t> &storage) {
    const auto header = image.load<CalendarRangeHeader>(0);
    storage.assign(header.execution_bytes + 127, 0xA5);
    void *aligned = storage.data();
    size_t capacity = storage.size();
    EXPECT_NE(std::align(128, header.execution_bytes, aligned, capacity), nullptr);
    auto *ptr = static_cast<uint8_t *>(aligned);
    std::memcpy(ptr, image.bytes.data(), header.source_bytes);
    return ptr;
}

TEST(CalendarPhases, SingleGraphPhaseOmitsBoundariesAndSettlesDeferAtLaneExit) {
    BodyTaskShape deferred_cube{1, false, false, 1, 1};
    deferred_cube.may_defer = true;
    HostGraphTemplate body;
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&deferred_cube, 1, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    auto outer = cube_tasks({{}});
    outer[0].graph_invocation = 0;

    RangeCalendarImage image;
    build_test_range_image(outer, graphs, 1, &image);
    const auto header = image.load<CalendarRangeHeader>(0);
    EXPECT_EQ(header.boundary_count, 0U);
    EXPECT_EQ(header.initial_graph_invocation, 1U);
    EXPECT_EQ(header.source_bytes, image.bytes.size());
    EXPECT_GT(header.execution_bytes, header.source_bytes);
    const auto lane0 = image.load<CalendarLane>(header.lanes_offset);
    EXPECT_EQ(lane0.row_count, 1U);
    EXPECT_EQ(lane0.business_end, 1U);
    EXPECT_EQ(lane0.exit_wait_count, 1U);

    struct HostTables {
        PercounterControl control{};
        std::array<PercounterCounter, 2> counters{};
        std::array<PercounterGraphInvocation, 1> graph_invocations{};
    } tables;
    PercounterLayout layout{};
    layout.task_count = tables.counters.size();
    layout.control_offset = offsetof(HostTables, control);
    layout.counters_offset = offsetof(HostTables, counters);
    layout.graph_invocation_count = 1;
    layout.graph_invocations_offset = offsetof(HostTables, graph_invocations);
    std::vector<uint64_t> notifications(header.notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = 0x1000 + i * 32;
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notifications));
    EXPECT_EQ(image.load<CalendarRangeHeader>(0).progress_notify, notifications.back());
    EXPECT_EQ(tables.graph_invocations[0].notify_reset_begin, tables.graph_invocations[0].notify_reset_end);
}

TEST(CalendarPhases, AssembledLaneHintsFollowBusinessRowsAcrossControls) {
    const BodyTaskShape first{1, false, false, 2, 2}, second{1, true, false, 2, 2};
    HostGraphTemplate bodies[2];
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&first, 1, offsets, nullptr, 0, 6, &bodies[0]).status, TemplateStatus::OK);
    ASSERT_EQ(build_graph_template(&second, 1, offsets, nullptr, 0, 6, &bodies[1]).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 1}};
    const GraphPlanInput graphs{bodies, 2, invocations, 2};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    outer[1].graph_invocation = 1;
    outer[2].block_num = 2;
    outer[2].sync_start = true;
    RangeCalendarImage image;
    build_test_range_image(outer, graphs, 2, &image);
    const auto header = image.load<CalendarRangeHeader>(0);
    EXPECT_EQ(header.boundary_count, 2U);
    EXPECT_EQ(header.initial_graph_invocation, 1U);
    EXPECT_EQ(header.source_bytes, image.bytes.size());
    std::vector<uint8_t> assembled;
    auto *base = make_aligned_source_copy(image, assembled);
    const auto &wire = *reinterpret_cast<const CalendarRangeHeader *>(base);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    for (uint32_t worker = 0; worker < 2; ++worker) {
        ASSERT_TRUE(assemble_calendar_lane(base, wire, worker));
        const auto &lane = lanes[worker];
        const auto *lane_rows = reinterpret_cast<const CalendarExecutionRow *>(base + lane.rows_offset);
        std::vector<CalendarExecutionRow> business, syncs;
        for (uint32_t i = 0; i < lane.row_count; ++i) {
            if (calendar_row_is_sync_all(lane_rows[i].flags)) syncs.push_back(lane_rows[i]);
            else business.push_back(lane_rows[i]);
        }
        ASSERT_EQ(syncs.size(), 2U);
        EXPECT_TRUE(calendar_row_is_graph_entry_sync(syncs[0].flags));
        EXPECT_FALSE(calendar_row_is_graph_entry_sync(syncs[1].flags));
        ASSERT_EQ(business.size(), 3U);
        EXPECT_NE(business[0].flags & CALENDAR_EXEC_NEXT_SYNC_ALL, 0U);
        EXPECT_EQ(business[0].flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
        EXPECT_NE(business[1].flags & CALENDAR_EXEC_SYNC_START, 0U);
        EXPECT_NE(business[1].flags & CALENDAR_EXEC_NEXT_SYNC_ALL, 0U);
        EXPECT_NE(business[1].flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
        EXPECT_NE(business[2].flags & CALENDAR_EXEC_SYNC_START, 0U);
        EXPECT_EQ(business[2].flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
        for (const auto &row : business)
            EXPECT_EQ((row.flags & CALENDAR_EXEC_ZERO_MIX_DELTA) != 0, row.mix_delta == 0);
    }
}

struct WireGraphRig {
    PercounterLayout layout{};
    uint64_t calendar_offset{0}, total_bytes{0};
    std::vector<uint8_t> storage;
    std::vector<uint32_t> notify_words;
    uint8_t *raw_control{nullptr};
    PercounterControl *control{nullptr};
    CalendarRangeHeader *wire{nullptr};
    PercounterGraphPrepare *progress{nullptr};
    PercounterGraphInvocation *inv_table{nullptr};
};

inline void init_wire_graph_rig(
    WireGraphRig &rig, const RangeCalendarImage &image, const std::vector<TaskInput> &outer,
    const std::vector<GraphInvocationInput> &inv_inputs, uint32_t clusters
) {
    const auto header = image.load<CalendarRangeHeader>(0);
    const uint32_t inv_count = static_cast<uint32_t>(inv_inputs.size());
    ASSERT_TRUE(plan_layout(
        static_cast<uint32_t>(outer.size()), 16, &rig.layout, clusters, 0,
        {inv_count, inv_count, sizeof(PercounterGraphTemplate)}, 0, 0, false, 0, header.boundary_count
    ));
    rig.calendar_offset = (rig.layout.total_size + 127ULL) & ~uint64_t{127};
    rig.total_bytes = rig.calendar_offset + header.execution_bytes;
    rig.storage.assign(rig.total_bytes + 127, 0);
    void *aligned = rig.storage.data();
    size_t cap = rig.storage.size();
    ASSERT_NE(std::align(128, rig.total_bytes, aligned, cap), nullptr);
    rig.raw_control = static_cast<uint8_t *>(aligned);
    rig.control = reinterpret_cast<PercounterControl *>(rig.raw_control + rig.layout.control_offset);
    rig.control->task_count = outer.size() + inv_count;
    rig.control->table_task_count = outer.size();
    rig.control->graph_invocation_count = inv_count;
    rig.control->graph_invocations_offset = rig.layout.graph_invocations_offset;
    rig.control->graph_prepare_offset = rig.layout.graph_prepare_offset;
    rig.control->calendar_offset = rig.calendar_offset;
    rig.control->image_bytes = rig.total_bytes;
    alignas(ChipTaskStorage) static uint64_t dummy_storage = 0;
    static uint64_t dummy_callable = 0x1000;
    rig.control->graph_storage_address = reinterpret_cast<uint64_t>(&dummy_storage);
    rig.control->graph_storage_count = outer.size() + 8;
    rig.control->callable_addresses_address = reinterpret_cast<uint64_t>(&dummy_callable);
    rig.control->callable_addresses_count = 1;
    rig.inv_table =
        reinterpret_cast<PercounterGraphInvocation *>(rig.raw_control + rig.layout.graph_invocations_offset);
    for (uint32_t g = 0; g < inv_count; ++g)
        rig.inv_table[g] = {rig.layout.graph_templates_offset,
                            static_cast<uint64_t>(inv_inputs[g].shell_task_id),
                            outer.size() + g,
                            1,
                            0,
                            0};
    reinterpret_cast<PercounterGraphTemplate *>(rig.raw_control + rig.layout.graph_templates_offset)->task_count = 1;
    std::memcpy(rig.raw_control + rig.calendar_offset, image.bytes.data(), header.source_bytes);
    rig.wire = reinterpret_cast<CalendarRangeHeader *>(rig.raw_control + rig.calendar_offset);
    rig.notify_words.assign(rig.wire->notify_slots_count, 77U);
    auto *slots = reinterpret_cast<uint64_t *>(rig.raw_control + rig.calendar_offset + rig.wire->notify_slots_offset);
    for (uint32_t i = 0; i < rig.wire->notify_slots_count; ++i)
        slots[i] = reinterpret_cast<uint64_t>(&rig.notify_words[i]);
    if (rig.wire->notify_slots_count != 0) rig.wire->progress_notify = slots[rig.wire->notify_slots_count - 1];
    rig.progress = reinterpret_cast<PercounterGraphPrepare *>(rig.raw_control + rig.layout.graph_prepare_offset);
}

TEST(CalendarPhases, InvocationOrderRejectsDuplicatesAndResetsEveryReusedRecord) {
    constexpr uint32_t count = 4097;
    struct Image {
        PercounterControl control{};
        PercounterGraphTemplate body{1};
        PercounterGraphInvocation invocations[count]{};
        CalendarRangeHeader header{};
        uint32_t order[count]{};
    };
    auto image = std::make_unique<Image>();
    auto &control = image->control;
    control.graph_invocations_offset = offsetof(Image, invocations);
    control.calendar_offset = offsetof(Image, header);
    image->header.graph_order_offset = offsetof(Image, order) - control.calendar_offset;
    image->header.notify_slots_count = 1;
    image->header.notify_reset_flags = CALENDAR_NOTIFY_PHASE_PARTITION;
    PercounterGraphPrepare prepare{};
    for (uint32_t total : {3U, count}) {
        control.graph_storage_count = control.graph_invocation_count = control.table_task_count = total;
        control.task_count = 2 * total;
        for (uint32_t i = 0; i < total; ++i) {
            image->invocations[i] = {offsetof(Image, body), i, total + i, 1, PERCOUNTER_GRAPH_PREP_MATERIALIZED, 0};
            image->order[i] = total - 1 - i;
        }
        image->order[total - 1] = image->order[0];
        EXPECT_FALSE(validate_calendar_invocations_and_order(&control, image->header, &prepare));
        image->order[total - 1] = 0;
        ASSERT_TRUE(validate_calendar_invocations_and_order(&control, image->header, &prepare));
        for (uint32_t i = 0; i < total; ++i)
            ASSERT_EQ(image->invocations[i].prep_state, PERCOUNTER_GRAPH_PREP_PENDING);
    }
}

TEST(CalendarPhases, SegmentedAndConcurrentLaneAssemblyMatchesFullAssembly) {
    constexpr uint32_t clusters = 32;
    const BodyTaskShape cube{1, true, false, 8, 8};
    BodyTaskShape vec{2, true, false, 16, 16};
    vec.may_defer = true;
    HostGraphTemplate bodies[2];
    const int32_t single_offsets[]{0, 0}, pair_offsets[]{0, 0, 1}, producer[]{0};
    const BodyTaskShape pair_body[]{cube, vec};
    ASSERT_EQ(
        build_graph_template(&cube, 1, single_offsets, nullptr, 0, clusters * 3, &bodies[0]).status, TemplateStatus::OK
    );
    ASSERT_EQ(
        build_graph_template(pair_body, 2, pair_offsets, producer, 1, clusters * 3, &bodies[1]).status,
        TemplateStatus::OK
    );
    const GraphInvocationInput invocations[]{{0, 0}, {2, 1}, {4, 0}, {5, 1}, {7, 0}, {9, 1}};
    const GraphPlanInput graphs{bodies, 2, invocations, 6};
    std::vector<std::vector<int32_t>> fanins(11);
    for (int i = 1; i < 11; ++i)
        fanins[i] = {i - 1};
    auto outer = cube_tasks(fanins);
    for (size_t g = 0; g < 6; ++g)
        outer[invocations[g].shell_task_id].graph_invocation = static_cast<int32_t>(g);
    for (auto &t : outer)
        if (t.graph_invocation < 0) {
            t.block_num = 8;
            t.sync_start = true;
        }

    RangeCalendarImage image;
    build_test_range_image(outer, graphs, clusters, &image, /*diag_mod=*/2);
    std::vector<uint8_t> full_s, graph_s, fine_s, mt_s;
    auto *full_base = make_aligned_source_copy(image, full_s);
    auto *graph_base = make_aligned_source_copy(image, graph_s);
    auto *fine_base = make_aligned_source_copy(image, fine_s);
    auto *mt_base = make_aligned_source_copy(image, mt_s);

    const auto &wire = *reinterpret_cast<const CalendarRangeHeader *>(full_base);
    ASSERT_EQ(wire.worker_count, 96U);
    ASSERT_EQ(wire.initial_graph_invocation, 1U);
    const auto *indices = reinterpret_cast<const uint32_t *>(full_base + wire.worker_index_offset);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(full_base + wire.lanes_offset);
    const auto *boundary_graphs = reinterpret_cast<const uint32_t *>(full_base + wire.boundary_graphs_offset);
    std::vector<uint32_t> graph_cuts;
    for (uint32_t b = 0; b < wire.boundary_count; ++b)
        if (boundary_graphs[b] != 0) graph_cuts.push_back(b + 1);
    ASSERT_EQ(graph_cuts.size(), 5U);

    auto expect_lane_equal = [&](uint32_t worker, const uint8_t *other) {
        const auto &lane = lanes[worker];
        const size_t row_bytes = size_t{lane.row_count} * sizeof(CalendarExecutionRow);
        EXPECT_EQ(std::memcmp(full_base + lane.rows_offset, other + lane.rows_offset, row_bytes), 0);
        if (lane.diagnostics_offset != 0) {
            const size_t diag_bytes = size_t{lane.row_count} * sizeof(CalendarRowDiagnostics);
            EXPECT_EQ(std::memcmp(full_base + lane.diagnostics_offset, other + lane.diagnostics_offset, diag_bytes), 0);
        }
    };

    for (uint32_t w = 0; w < wire.worker_count; ++w) {
        ASSERT_TRUE(assemble_calendar_lane(full_base, wire, w));
        PercounterLaneAssemblyCursor gc{indices[w], 0, 0, 0, 0}, fc{indices[w], 0, 0, 0, 0};
        for (uint32_t cut : graph_cuts)
            ASSERT_TRUE(assemble_calendar_lane_segment(graph_base, wire, w, cut, false, gc));
        ASSERT_TRUE(assemble_calendar_lane_segment(graph_base, wire, w, wire.boundary_count, true, gc));
        for (uint32_t b = 1; b <= wire.boundary_count; ++b)
            ASSERT_TRUE(assemble_calendar_lane_segment(fine_base, wire, w, b, b == wire.boundary_count, fc));
        expect_lane_equal(w, graph_base);
        expect_lane_equal(w, fine_base);
    }

    const auto &mt_wire = *reinterpret_cast<const CalendarRangeHeader *>(mt_base);
    PercounterGraphPrepare progress{};
    for (uint32_t w = 0; w < mt_wire.worker_count; ++w)
        progress.lane_cursors[w] = {indices[w], 0, 0, 0, 0};
    std::vector<uint32_t> cuts;
    for (uint32_t b = 1; b <= mt_wire.boundary_count; ++b)
        cuts.push_back(b << 1U);
    cuts.push_back(calendar_full_lane_cut(mt_wire));

    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    for (int t = 0; t < 5; ++t) {
        workers.emplace_back([&, t] {
            while (!start.load(std::memory_order_acquire))
                SPIN_WAIT_HINT();
            const uint32_t batch = (t % 2 == 0) ? 3U : 7U;
            for (size_t c = static_cast<size_t>(t) % 3; c < cuts.size(); ++c) {
                while (!calendar_prepare_failed(progress) &&
                       __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE) < cuts[c])
                    (void)assemble_calendar_lane_cut_step(nullptr, mt_wire, progress, cuts[c], nullptr, batch);
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto &th : workers)
        th.join();
    ASSERT_FALSE(calendar_prepare_failed(progress))
        << "error=" << progress.error << " inv=" << progress.error_invocation;
    ASSERT_EQ(progress.assembled_lane_cut, calendar_full_lane_cut(mt_wire));
    for (uint32_t w = 0; w < mt_wire.worker_count; ++w)
        expect_lane_equal(w, mt_base);
}

void init_two_graph_bootstrap_rig(WireGraphRig &rig, RangeCalendarImage &image, uint32_t clusters) {
    const BodyTaskShape cube{1, true, false, 2, 2};
    HostGraphTemplate body;
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&cube, 1, offsets, nullptr, 0, clusters * 3, &body).status, TemplateStatus::OK);
    const std::vector<GraphInvocationInput> invocations{{0, 0}, {4, 0}};
    const GraphPlanInput graphs{&body, 1, invocations.data(), invocations.size()};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {2}, {3}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    for (int i = 1; i < 4; ++i) {
        outer[i].block_num = 2;
        outer[i].sync_start = true;
    }
    outer[4].graph_invocation = 1;

    ASSERT_NO_FATAL_FAILURE(build_test_range_image(outer, graphs, clusters, &image));
    init_wire_graph_rig(rig, image, outer, invocations, clusters);
}

TEST(CalendarPhases, BootstrapCutGateDefersPrologueAssemblyPastInitialRelease) {
    constexpr uint32_t clusters = 2;
    RangeCalendarImage image;
    WireGraphRig rig;
    ASSERT_NO_FATAL_FAILURE(init_two_graph_bootstrap_rig(rig, image, clusters));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.boundary_count, 2U);
    ASSERT_EQ(header.initial_graph_invocation, 1U);

    auto *control = rig.control;
    auto &wire = *rig.wire;
    auto &progress = *rig.progress;
    auto *inv_table = rig.inv_table;
    ASSERT_TRUE(validate_calendar_assembly(control, wire));

    const auto *order =
        reinterpret_cast<const uint32_t *>(rig.raw_control + rig.calendar_offset + wire.graph_order_offset);
    EXPECT_EQ(wire.bootstrap_lane_cut, uint32_t{2} << 1U);
    EXPECT_EQ(progress.assembled_lane_cut, uint32_t{2} << 1U);
    EXPECT_EQ(progress.lazy_cursor_base_cut, uint32_t{2} << 1U);
    EXPECT_EQ(calendar_initial_lane_cut(control, wire, progress), uint32_t{2} << 1U);

    const auto *lanes =
        reinterpret_cast<const CalendarLane *>(rig.raw_control + rig.calendar_offset + wire.lanes_offset);
    const auto *boot_lanes = calendar_bootstrap_lanes(wire);
    ASSERT_NE(boot_lanes, nullptr);
    ASSERT_GT(boot_lanes[0].row_count, 2U);
    const auto *lane0_rows =
        reinterpret_cast<const CalendarExecutionRow *>(rig.raw_control + rig.calendar_offset + lanes[0].rows_offset);
    EXPECT_FALSE(calendar_row_is_graph_entry_sync(lane0_rows[1].flags));
    EXPECT_NE(lane0_rows[0].flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
    EXPECT_TRUE(calendar_row_is_graph_entry_sync(lane0_rows[boot_lanes[0].row_count - 1].flags));

    const uint32_t full_cut = calendar_full_lane_cut(wire);
    for (const bool embedded_prefix : {true, false}) {
        if (!embedded_prefix) {
            std::memset(
                rig.raw_control + rig.calendar_offset + header.source_bytes, 0,
                header.execution_bytes - header.source_bytes
            );
            std::memcpy(rig.raw_control + rig.calendar_offset, image.bytes.data(), header.source_bytes);
            wire.progress_notify = reinterpret_cast<uint64_t>(&rig.notify_words.back());
            wire.bootstrap_lane_cut = 0;
            inv_table[0].prep_state = inv_table[1].prep_state = 0;
            ASSERT_TRUE(validate_calendar_assembly(control, wire));
            EXPECT_EQ(progress.assembled_lane_cut, 0U);
            const uint32_t init_cut = calendar_initial_lane_cut(control, wire, progress);
            EXPECT_EQ(init_cut, uint32_t{2} << 1U);
            while (progress.assembled_lane_cut < init_cut)
                (void)assemble_calendar_lane_cut_step(control, wire, progress, init_cut, nullptr, 2);
            EXPECT_FALSE(calendar_row_is_graph_entry_sync(lane0_rows[1].flags));
            EXPECT_NE(lane0_rows[0].flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR, 0U);
        }
        inv_table[0].prep_state = PERCOUNTER_GRAPH_PREP_MATERIALIZED;
        advance_published_calendar_graphs(control, progress, inv_table, order, 2);
        EXPECT_EQ(progress.published_step, 1U);
        EXPECT_EQ(progress.cluster_ready[0].state, uint64_t{1} << PERCOUNTER_GRAPH_READY_STEP_SHIFT);
        EXPECT_TRUE(calendar_start_ready(control, wire, progress));

        while (progress.assembled_lane_cut < full_cut)
            (void)assemble_calendar_lane_cut_step(control, wire, progress, full_cut, nullptr, 2);
        EXPECT_EQ(progress.lazy_cursor_base_cut, 0U);
        EXPECT_EQ(progress.lane_cursors[0].row_cursor, lanes[0].row_count);
        inv_table[1].prep_state = PERCOUNTER_GRAPH_PREP_MATERIALIZED;
        advance_published_calendar_graphs(control, progress, inv_table, order, 2);
        EXPECT_EQ(progress.published_step, 2U);
        EXPECT_EQ(progress.cluster_ready[0].state, uint64_t{2} << PERCOUNTER_GRAPH_READY_STEP_SHIFT);
    }
}

TEST(CalendarPhases, LastLaneWorkerPublishesAlreadyMaterializedGraph) {
    constexpr uint32_t clusters = 2;
    for (const bool embedded_prefix : {true, false}) {
        SCOPED_TRACE(embedded_prefix);
        RangeCalendarImage image;
        WireGraphRig rig;
        ASSERT_NO_FATAL_FAILURE(init_two_graph_bootstrap_rig(rig, image, clusters));
        auto &wire = *rig.wire;
        auto &progress = *rig.progress;
        ASSERT_NE(wire.bootstrap_lane_cut, 0U);
        if (!embedded_prefix) wire.bootstrap_lane_cut = 0;
        ASSERT_TRUE(validate_calendar_assembly(rig.control, wire));
        ASSERT_EQ(progress.scheduled_graph_steps, 2U);
        const auto *order =
            reinterpret_cast<const uint32_t *>(rig.raw_control + rig.calendar_offset + wire.graph_order_offset);
        const uint32_t initial_cut = calendar_initial_lane_cut(rig.control, wire, progress);
        const uint32_t full_cut = calendar_full_lane_cut(wire);
        ASSERT_LT(initial_cut, full_cut);
        if (!embedded_prefix) {
            ASSERT_TRUE(
                assemble_calendar_lane_cut_step(rig.control, wire, progress, initial_cut, nullptr, wire.worker_count)
            );
        }
        ASSERT_EQ(progress.assembled_lane_cut, initial_cut);

        const auto expect_ready = [&](uint64_t step) {
            EXPECT_EQ(progress.published_step, step);
            for (uint32_t c = 0; c < clusters; ++c)
                EXPECT_EQ(progress.cluster_ready[c].state, step << PERCOUNTER_GRAPH_READY_STEP_SHIFT);
        };
        for (uint32_t step = 0; step < 2; ++step) {
            SCOPED_TRACE(step);
            rig.inv_table[order[step]].prep_state = PERCOUNTER_GRAPH_PREP_MATERIALIZED;
            advance_published_calendar_graphs(rig.control, progress, rig.inv_table, order, 2);
            expect_ready(1);
        }

        ASSERT_GT(wire.worker_count, 1U);
        ASSERT_TRUE(
            assemble_calendar_lane_cut_step(rig.control, wire, progress, full_cut, nullptr, wire.worker_count - 1)
        );
        EXPECT_EQ(progress.assembled_lane_cut, initial_cut);
        expect_ready(1);
        ASSERT_TRUE(assemble_calendar_lane_cut_step(rig.control, wire, progress, full_cut, nullptr, 1));
        EXPECT_EQ(progress.assembled_lane_cut, full_cut);
        expect_ready(2);
    }
}

TEST(CalendarPhases, SampledLaneRefinementMovesIndependentBlocksBeforeConsumer) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> edges{{}, {}, {0}, {1, 2}};
    auto tasks = cube_tasks(edges);
    tasks[0].block_num = clusters;
    tasks[1].active_mask = 2;
    tasks[1].core_type_index = 1;
    tasks[1].block_num = 2 * clusters;
    tasks[1].barrier_resources_available = true;
    tasks[2].active_mask = 2;
    tasks[2].core_type_index = 1;
    tasks[2].block_num = clusters;
    tasks[3].active_mask = 7;
    tasks[3].is_mix = true;
    tasks[3].subtask_count = 3;
    tasks[3].block_num = clusters;
    tasks[3].sync_start = true;
    tasks[3].barrier_resources_available = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    ASSERT_EQ(phases.size(), 1U);
    const auto &phase = phases.front();
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(phase.tasks, clusters, {}, &shape));
    std::vector<CalendarRowCost> costs(shape.row_count, {1000, 0});
    calendar_detail::PlacementState placement{
        std::vector<std::vector<calendar_detail::PackedRow>>(3 * clusters), std::vector<uint64_t>(3 * clusters), {}
    };
    for (uint32_t block = 0; block < clusters; ++block)
        calendar_detail::append_block(
            &placement, clusters, phase.tasks[0], shape.tasks[0], 0, block, {block, 1}, 0, costs
        );
    for (uint32_t block = 0; block < 2 * clusters; ++block)
        calendar_detail::append_block(
            &placement, clusters, phase.tasks[1], shape.tasks[1], 1, block, {block / 2, 1U << (1 + block % 2)}, 0, costs
        );
    for (uint32_t block = 0; block < clusters; ++block)
        calendar_detail::append_block(
            &placement, clusters, phase.tasks[2], shape.tasks[2], 2, block, {block, 2}, 0, costs
        );
    for (uint32_t block = 0; block < clusters; ++block)
        calendar_detail::append_block(
            &placement, clusters, phase.tasks[3], shape.tasks[3], 3, block, {block, 7}, 0, costs
        );
    CalendarPlan plan;
    ASSERT_TRUE(calendar_detail::pack(placement, phase.tasks, shape.row_count, &plan));
    std::vector<CalendarTiming> measured(plan.rows.size());
    for (uint32_t worker = 0; worker < 3 * clusters; ++worker) {
        for (uint32_t row = plan.indices[worker]; row < plan.indices[worker + 1]; ++row) {
            const uint32_t task = percounter_order_task_id(plan.rows[row].entry);
            uint64_t start = 100, end = 1100;
            if (task == 1) end = calendar_detail::worker_lane(clusters, worker) == 1 ? 5100 : 600;
            if (task == 2) {
                start = 5100;
                end = 6100;
            }
            if (task == 3) {
                start = 6100;
                end = 7100;
            }
            measured[row].start = start;
            measured[row].end = end;
            costs[plan.logical_row_by_packed[row]].occupancy_cycles = end - start;
        }
    }
    SampledLaneRefinement refined;
    ASSERT_TRUE(
        refine_sampled_vector_lanes(phase, clusters, plan, costs, plan, measured, calendar_event_costs, refined)
    );
    EXPECT_EQ(refined.moved, clusters);
    EXPECT_LT(refined.selected_cycles, refined.baseline_cycles);
    ASSERT_TRUE(calendar_detail::validate_calendar_layout(phase.tasks, clusters, shape, refined.plan));
    for (uint32_t worker = clusters; worker < 3 * clusters; ++worker) {
        for (uint32_t row = refined.plan.indices[worker]; row < refined.plan.indices[worker + 1]; ++row) {
            if (percounter_order_task_id(refined.plan.rows[row].entry) == 2)
                EXPECT_EQ(calendar_detail::worker_lane(clusters, worker), 2U);
        }
    }
    // Both choices meet the producer's release time. An earlier vector
    // prefix cannot improve the effective input-ready time.
    for (uint32_t row = 0; row < measured.size(); ++row) {
        const uint32_t task = percounter_order_task_id(plan.rows[row].entry);
        if (task == 0) measured[row].end = 10100;
        if (task == 2) {
            measured[row].start = 10100;
            measured[row].end = 11100;
        }
        if (task == 3) {
            measured[row].start = 11100;
            measured[row].end = 12100;
        }
        costs[plan.logical_row_by_packed[row]].occupancy_cycles = measured[row].end - measured[row].start;
    }
    SampledLaneRefinement slack;
    EXPECT_FALSE(
        refine_sampled_vector_lanes(phase, clusters, plan, costs, plan, measured, calendar_event_costs, slack)
    );

    for (uint32_t row = 0; row < measured.size(); ++row) {
        if (percounter_order_task_id(plan.rows[row].entry) == 1) {
            measured[row].end = 5100;
            costs[plan.logical_row_by_packed[row]].occupancy_cycles = 5000;
        }
    }
    SampledLaneRefinement equal;
    EXPECT_FALSE(
        refine_sampled_vector_lanes(phase, clusters, plan, costs, plan, measured, calendar_event_costs, equal)
    );
}

TEST(CalendarPhases, OptimizeSampledPhaseRejectsOffsetOnlyVectorRefinementAndRanksProposals) {
    constexpr uint32_t clusters = 2;

    // 1. Real training entry (optimize_sampled_phase) on a non-sync-MIX phase with a full-wave
    //    Vector successor: sampled lane-root start offset improves the offset-adjusted score in
    //    refine_sampled_vector_lanes, while the unified protocol score on original costs ties.
    {
        const auto phase = wave_phase({vector_wave(4), vector_wave(2), vector_wave(4, {0, 1})});
        ASSERT_FALSE(calendar_has_start_cohorts(phase.tasks));
        auto baseline = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, baseline.get(), {.stable_mix_blocks = true}));
        const std::vector<CalendarRowCost> costs(baseline->rows.size(), {1000, 0});
        std::vector<CalendarTiming> measured(baseline->rows.size());
        for (uint32_t worker = clusters; worker < 3 * clusters; ++worker) {
            const bool delayed_lane = worker < clusters + 2U;
            uint64_t cursor = delayed_lane ? 5100 : 100;
            for (uint32_t row = baseline->indices[worker]; row < baseline->indices[worker + 1]; ++row) {
                const uint32_t task = percounter_order_task_id(baseline->rows[row].entry);
                if (task == 2U) cursor = std::max<uint64_t>(cursor, 7100);
                measured[row].start = cursor;
                measured[row].end = cursor + 1000;
                cursor = measured[row].end;
            }
        }
        SampledLaneRefinement direct;
        ASSERT_TRUE(refine_sampled_vector_lanes(
            phase, clusters, *baseline, costs, *baseline, measured, calendar_event_costs, direct
        ));
        EXPECT_EQ(direct.moved, clusters);
        EXPECT_LT(direct.selected_cycles, direct.baseline_cycles);

        PhaseOptimizationResult opt;
        ASSERT_TRUE(optimize_sampled_phase(
            phase, clusters, baseline, costs, &measured, false, 0x5301ULL, std::chrono::steady_clock::now(), &opt
        ));
        EXPECT_EQ(opt.selected, baseline);
        EXPECT_STREQ(opt.selected_variant, "cold");
        EXPECT_EQ(opt.changed, 0U);
    }

    // 2. Multi-proposal gain ranking and trial_limit (128) cap:
    //    Build 129 sequential Vector stages (1,161 rows <= 4,096). Stages 0..127 have estimated
    //    gain 1,900 but cannot reduce makespan because V2 dominates at 5,000. Stage 128 (last
    //    in map order) actually reduces makespan when moved off V0.
    //    - With last_cost=600 (gain=500 < 1,900), the 128-proposal cap drops stage 128.
    //    - With last_cost=5,100 (gain=5,000 > 1,900), gain ranking retains and picks stage 128.
    constexpr uint32_t stage_count = 129;
    std::vector<Wave> waves;
    waves.reserve(stage_count * 3U);
    for (uint32_t s = 0; s < stage_count; ++s) {
        const std::vector<int32_t> prev =
            s == 0 ? std::vector<int32_t>{} : std::vector<int32_t>{static_cast<int32_t>(s * 3U - 1U)};
        const int32_t p_id = static_cast<int32_t>(s * 3U);
        const int32_t m_id = static_cast<int32_t>(s * 3U + 1U);
        waves.push_back(vector_wave(4, prev));
        waves.push_back(vector_wave(1, prev));
        waves.push_back(vector_wave(4, {p_id, m_id}));
    }
    auto multi_phase = wave_phase(std::move(waves), true);
    for (uint32_t s = 0; s < stage_count; ++s) {
        multi_phase.tasks[s * 3U].barrier_resources_available = false;
        multi_phase.tasks[s * 3U + 1U].barrier_resources_available = false;
    }
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(multi_phase.tasks, clusters, {}, &shape));
    ASSERT_LE(shape.row_count, 4096U);

    calendar_detail::PlacementState state{
        std::vector<std::vector<calendar_detail::PackedRow>>(3 * clusters), std::vector<uint64_t>(3 * clusters), {}
    };
    const std::vector<CalendarRowCost> unit_costs(shape.row_count, {100, 0});
    for (uint32_t s = 0; s < stage_count; ++s) {
        const uint32_t p_id = s * 3U;
        const uint32_t m_id = s * 3U + 1U;
        const uint32_t c_id = s * 3U + 2U;
        for (uint32_t block = 0; block < 4U; ++block) {
            calendar_detail::append_block(
                &state, clusters, multi_phase.tasks[p_id], shape.tasks[p_id], p_id, block,
                {block / 2U, 1U << (1U + block % 2U)}, 0, unit_costs
            );
        }
        calendar_detail::append_block(
            &state, clusters, multi_phase.tasks[m_id], shape.tasks[m_id], m_id, 0, {0, 2U}, 0, unit_costs
        );
        for (uint32_t block = 0; block < 4U; ++block) {
            calendar_detail::append_block(
                &state, clusters, multi_phase.tasks[c_id], shape.tasks[c_id], c_id, block,
                {block / 2U, 1U << (1U + block % 2U)}, 0, unit_costs
            );
        }
    }
    CalendarPlan base_plan;
    ASSERT_TRUE(calendar_detail::pack(state, multi_phase.tasks, shape.row_count, &base_plan));

    const auto worker_of_task = [&](const CalendarPlan &plan, uint32_t target_task) -> uint32_t {
        for (uint32_t worker = clusters; worker < 3 * clusters; ++worker) {
            for (uint32_t row = plan.indices[worker]; row < plan.indices[worker + 1]; ++row) {
                if (percounter_order_task_id(plan.rows[row].entry) == target_task) return worker;
            }
        }
        return UINT32_MAX;
    };

    const uint32_t first_movable = 1U;
    const uint32_t last_movable = (stage_count - 1U) * 3U + 1U;
    for (const bool high_gain_last : {false, true}) {
        SCOPED_TRACE(high_gain_last ? "high_gain_last_beats_earlier_proposals" : "low_gain_last_dropped_by_cap");
        const uint64_t last_cost = high_gain_last ? 5100U : 600U;
        std::vector<CalendarRowCost> costs(shape.row_count, {100, 0});
        std::vector<CalendarTiming> measured(base_plan.rows.size());
        std::array<uint64_t, 4> lane_clock{100, 100, 100, 100};
        for (uint32_t s = 0; s < stage_count; ++s) {
            const bool is_last = s + 1U == stage_count;
            const std::array<uint64_t, 4> p_dur = is_last ? std::array<uint64_t, 4>{last_cost, 100, 100, 100} :
                                                            std::array<uint64_t, 4>{2000, 100, 5000, 100};
            const uint64_t m_dur = is_last ? last_cost : 1000U;
            const uint64_t stage_start = *std::max_element(lane_clock.begin(), lane_clock.end());
            const uint32_t p_id = s * 3U;
            const uint32_t m_id = s * 3U + 1U;
            const uint32_t c_id = s * 3U + 2U;
            for (uint32_t v = 0; v < 4U; ++v) {
                const uint32_t worker = clusters + v;
                const uint32_t base_row = base_plan.indices[worker] + s * (v == 0 ? 3U : 2U);
                const uint32_t p_row = base_row;
                ASSERT_EQ(percounter_order_task_id(base_plan.rows[p_row].entry), p_id);
                measured[p_row].start = stage_start;
                measured[p_row].end = stage_start + p_dur[v];
                costs[base_plan.logical_row_by_packed[p_row]].occupancy_cycles = p_dur[v];
                lane_clock[v] = measured[p_row].end;
                if (v == 0) {
                    const uint32_t m_row = base_row + 1U;
                    ASSERT_EQ(percounter_order_task_id(base_plan.rows[m_row].entry), m_id);
                    measured[m_row].start = lane_clock[0];
                    measured[m_row].end = lane_clock[0] + m_dur;
                    costs[base_plan.logical_row_by_packed[m_row]].occupancy_cycles = m_dur;
                    lane_clock[0] = measured[m_row].end;
                }
            }
            const uint64_t c_start = *std::max_element(lane_clock.begin(), lane_clock.end());
            for (uint32_t v = 0; v < 4U; ++v) {
                const uint32_t worker = clusters + v;
                const uint32_t c_row = base_plan.indices[worker] + s * (v == 0 ? 3U : 2U) + (v == 0 ? 2U : 1U);
                ASSERT_EQ(percounter_order_task_id(base_plan.rows[c_row].entry), c_id);
                measured[c_row].start = c_start;
                measured[c_row].end = c_start + 100U;
                costs[base_plan.logical_row_by_packed[c_row]].occupancy_cycles = 100U;
                lane_clock[v] = measured[c_row].end;
            }
        }
        SampledLaneRefinement refined;
        ASSERT_TRUE(refine_sampled_vector_lanes(
            multi_phase, clusters, base_plan, costs, base_plan, measured, calendar_event_costs, refined
        ));
        if (high_gain_last) {
            EXPECT_LT(refined.selected_cycles, refined.baseline_cycles);
            EXPECT_NE(worker_of_task(refined.plan, last_movable), clusters);
            EXPECT_EQ(worker_of_task(refined.plan, first_movable), clusters);
        } else {
            EXPECT_EQ(refined.selected_cycles, refined.baseline_cycles);
            EXPECT_EQ(worker_of_task(refined.plan, last_movable), clusters);
            EXPECT_NE(worker_of_task(refined.plan, first_movable), clusters);
        }
    }
}

TEST(CalendarPhases, PrepareFailPublishesFirstAttributionBeforeFailedState) {
    PercounterGraphPrepare progress{};
    reset_calendar_graph_prepare_counters(progress, 0);
    EXPECT_FALSE(calendar_prepare_failed(progress));

    calendar_prepare_fail(nullptr, progress, 3, SchedulerGraphResult::INVALID_CALLABLE);
    EXPECT_TRUE(calendar_prepare_failed(progress));
    EXPECT_EQ(progress.error_invocation, 3U);
    EXPECT_EQ(progress.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));

    // Later concurrent failures cannot overwrite the first claimed attribution or error code.
    calendar_prepare_fail(nullptr, progress, 7, SchedulerGraphResult::INVALID_ARGUMENTS);
    EXPECT_EQ(progress.error_invocation, 3U);
    EXPECT_EQ(progress.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));

    clear_calendar_graph_prepare_error(progress);
    EXPECT_FALSE(calendar_prepare_failed(progress));
    EXPECT_EQ(progress.error, 0U);
    EXPECT_EQ(progress.error_claim, 0U);
    EXPECT_EQ(progress.error_invocation, 0U);

    PercounterControl control{};
    control.graph_invocation_count = 1;
    control.calendar_offset = sizeof(PercounterControl) + sizeof(PercounterGraphPrepare);
    control.image_bytes = control.calendar_offset;
    control.graph_prepare_offset = 0;
    EXPECT_FALSE(valid_calendar_graph_prepare_region(&control));
    control.graph_prepare_offset = sizeof(PercounterControl);
    EXPECT_TRUE(valid_calendar_graph_prepare_region(&control));
}

TEST(CalendarPhases, ThreeThreadHostBootstrappedPhaseZeroPublishSurvivesDelayedFirstPartition) {
    constexpr uint32_t clusters = 20;
    RangeCalendarImage image;
    WireGraphRig rig;
    ASSERT_NO_FATAL_FAILURE(init_two_graph_bootstrap_rig(rig, image, clusters));
    ASSERT_NE(rig.wire->bootstrap_lane_cut, 0U);
    ASSERT_EQ(rig.wire->initial_graph_invocation, 1U);

    for (uint32_t c = 0; c < SCHEDULER_CLUSTER_CAPACITY; ++c)
        rig.progress->cluster_ready[c].state = 0xdeadULL;
    reset_calendar_graph_prepare_counters(*rig.progress, rig.wire->bootstrap_lane_cut);

    bool orders_ready_1 = false, orders_ready_0 = false;
    ASSERT_TRUE(prepare_calendar_graph_bootstrap_partition(rig.control, /*tidx=*/1, /*nthreads=*/2, &orders_ready_1));
    EXPECT_TRUE(orders_ready_1);
    for (uint32_t c = 0; c < SCHEDULER_CLUSTER_CAPACITY; ++c)
        EXPECT_EQ(rig.progress->cluster_ready[c].state, 0U);

    const auto *order =
        reinterpret_cast<const uint32_t *>(rig.raw_control + rig.calendar_offset + rig.wire->graph_order_offset);
    rig.inv_table[order[0]].prep_state = PERCOUNTER_GRAPH_PREP_MATERIALIZED;
    advance_published_calendar_graphs(rig.control, *rig.progress, rig.inv_table, order, 2);
    ASSERT_EQ(rig.progress->published_step, 1U);

    ASSERT_TRUE(prepare_calendar_graph_bootstrap_partition(rig.control, /*tidx=*/0, /*nthreads=*/2, &orders_ready_0));
    EXPECT_FALSE(orders_ready_0);
    const uint64_t expected_ready = uint64_t{1} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
    for (uint32_t c = 0; c < SCHEDULER_CLUSTER_CAPACITY; ++c)
        EXPECT_EQ(rig.progress->cluster_ready[c].state, c < clusters ? expected_ready : 0U);
}

TEST(CalendarPhases, BootstrapPrefixAndSegmentBytesWrittenMatchActualAcrossPrefixModes) {
    enum class PrefixMode { Full, Partial, None };
    constexpr uint32_t clusters = 20;
    const BodyTaskShape cube{1, true, false, 2, 2};
    HostGraphTemplate body;
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&cube, 1, offsets, nullptr, 0, clusters * 3, &body).status, TemplateStatus::OK);

    for (const PrefixMode mode : {PrefixMode::Full, PrefixMode::Partial, PrefixMode::None}) {
        for (const bool with_diagnostics : {false, true}) {
            std::vector<std::vector<int32_t>> fanins;
            std::vector<TaskInput> outer;
            std::vector<GraphInvocationInput> inv_inputs;
            if (mode == PrefixMode::Full) {
                fanins = {{}, {0}, {1}};
                outer = cube_tasks(fanins);
                outer[0].graph_invocation = 0;
                outer[1].block_num = outer[2].block_num = 2;
                outer[1].sync_start = true;
                inv_inputs = {{0, 0}};
            } else if (mode == PrefixMode::Partial) {
                fanins = {{}, {0}, {1}};
                outer = cube_tasks(fanins);
                outer[0].block_num = 2;
                outer[1].graph_invocation = 0;
                outer[2].graph_invocation = 1;
                inv_inputs = {{1, 0}, {2, 0}};
            } else {
                constexpr int kChain = 220;
                fanins.resize(kChain + 1);
                for (int i = 1; i <= kChain; ++i)
                    fanins[i] = {i - 1};
                outer = cube_tasks(fanins);
                for (int i = 0; i < kChain; ++i)
                    outer[i].block_num = clusters;
                outer[kChain].graph_invocation = 0;
                inv_inputs = {{kChain, 0}};
            }

            const GraphPlanInput graphs{&body, 1, inv_inputs.data(), inv_inputs.size()};
            RangeCalendarImage image;
            build_test_range_image(outer, graphs, clusters, &image, with_diagnostics ? -1 : 0);
            const auto header = image.load<CalendarRangeHeader>(0);
            const uint32_t full_cut = calendar_full_lane_cut(header);
            EXPECT_EQ(mode == PrefixMode::Full, header.bootstrap_lane_cut == full_cut);
            EXPECT_EQ(mode == PrefixMode::None, header.bootstrap_lane_cut == 0U);

            const auto *src_lanes = reinterpret_cast<const CalendarLane *>(image.bytes.data() + header.lanes_offset);
            uint64_t expected_bytes = 0;
            for (uint32_t w = 0; w < header.worker_count; ++w)
                expected_bytes += uint64_t{src_lanes[w].row_count} *
                                  (sizeof(CalendarExecutionRow) +
                                   (src_lanes[w].diagnostics_offset != 0 ? sizeof(CalendarRowDiagnostics) : 0));

            for (const bool partitioned : {true, false}) {
                WireGraphRig rig;
                init_wire_graph_rig(rig, image, outer, inv_inputs, clusters);
                uint64_t total_written = 0;
                if (partitioned) {
                    reset_calendar_graph_prepare_counters(*rig.progress, rig.wire->bootstrap_lane_cut);
                    uint64_t part_bytes[3]{};
                    for (int32_t early_idx = 0; early_idx < 3; ++early_idx) {
                        bool orders_ready = false;
                        ASSERT_TRUE(prepare_calendar_graph_bootstrap_partition(
                            rig.control, early_idx, 3, &orders_ready, &part_bytes[early_idx]
                        ));
                        total_written += part_bytes[early_idx];
                    }
                    EXPECT_EQ(mode == PrefixMode::None, part_bytes[0] + part_bytes[1] == 0U);
                    EXPECT_EQ(part_bytes[2], 0U);
                } else {
                    ASSERT_TRUE(validate_calendar_assembly(rig.control, *rig.wire, &total_written));
                }
                while (rig.progress->assembled_lane_cut < full_cut)
                    ASSERT_TRUE(
                        assemble_calendar_lane_cut_step(rig.control, *rig.wire, *rig.progress, full_cut, &total_written)
                    );
                EXPECT_EQ(total_written, expected_bytes);
            }
        }
    }
}

TEST(CalendarPhases, SharedControlBarrierSkipsFoldingWhileValidatingEdgesAndChainedControlsFold) {
    // Shared phase-fence barrier with 2 consumers cannot fold; tasks stay unchanged.
    {
        std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {1}};
        auto tasks = cube_tasks(fanins);
        tasks[1].core_type_index = 1;
        tasks[1].active_mask = 0;
        std::vector<std::vector<int32_t>> folded_rows;
        std::vector<int64_t> folded;
        ASSERT_TRUE(percounter_fold_dependency_tasks(tasks, folded_rows, folded));
        EXPECT_TRUE(folded.empty());
        EXPECT_TRUE(folded_rows.empty());
        EXPECT_FALSE(tasks[1].inline_completed);
    }
    // Invalid edge is still rejected even when every control task has >= 2 consumers.
    {
        std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {1, 3}};
        auto tasks = cube_tasks(fanins);
        tasks[1].core_type_index = 1;
        tasks[1].active_mask = 0;
        std::vector<std::vector<int32_t>> folded_rows;
        std::vector<int64_t> folded;
        EXPECT_FALSE(percounter_fold_dependency_tasks(tasks, folded_rows, folded));
    }
    // Chained control tasks fold cleanly into the single downstream compute consumer.
    {
        std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {2}};
        auto tasks = cube_tasks(fanins);
        tasks[1].core_type_index = 1;
        tasks[1].active_mask = 0;
        tasks[2].core_type_index = 1;
        tasks[2].active_mask = 0;
        std::vector<std::vector<int32_t>> folded_rows;
        std::vector<int64_t> folded;
        ASSERT_TRUE(percounter_fold_dependency_tasks(tasks, folded_rows, folded));
        EXPECT_EQ(folded.size(), 2U);
        EXPECT_TRUE(tasks[1].inline_completed);
        EXPECT_TRUE(tasks[2].inline_completed);
        ASSERT_EQ(tasks[3].fanin_count, 1);
        EXPECT_EQ(tasks[3].fanin_ids[0], 0);
    }
}

TEST(CalendarPhases, ZeroGraphPhasePlanningRemapsInlineCompletedAndLargeFanins) {
    // All-active 0-Graph fast path (active_count == outer.size()).
    {
        std::vector<std::vector<int32_t>> fanins{{}, {0}, {0, 1}, {1, 2}};
        auto tasks = cube_tasks(fanins);
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        ASSERT_EQ(phases.size(), 1U);
        EXPECT_FALSE(phases[0].phase_exit_sync);
        EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{0, 1, 2, 3}));
        ASSERT_EQ(phases[0].tasks.size(), 4U);
        ASSERT_EQ(phases[0].fanins.size(), 4U);
        for (size_t i = 0; i < 4U; ++i) {
            EXPECT_EQ(phases[0].fanins[i], fanins[i]);
            EXPECT_EQ(phases[0].tasks[i].fanin_count, static_cast<int32_t>(phases[0].fanins[i].size()));
            EXPECT_EQ(phases[0].tasks[i].fanin_ids, phases[0].fanins[i].empty() ? nullptr : phases[0].fanins[i].data());
        }
    }

    // Mix of inline_completed alloc tasks and ordinary tasks with fanin filtering.
    {
        std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1}, {0, 1, 2}};
        auto tasks = cube_tasks(fanins);
        tasks[0].inline_completed = true;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        ASSERT_EQ(phases.size(), 1U);
        EXPECT_FALSE(phases[0].phase_exit_sync);
        EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{1, 2, 3}));
        EXPECT_TRUE(phases[0].fanins[0].empty());
        EXPECT_EQ(phases[0].fanins[1], (std::vector<int32_t>{0}));
        EXPECT_EQ(phases[0].fanins[2], (std::vector<int32_t>{0, 1}));
        // All inline_completed produces zero phases.
        for (auto &t : tasks)
            t.inline_completed = true;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        EXPECT_TRUE(phases.empty());
    }

    // Boundary large-fanin 0-Graph cases: fanin_count == 128 (== kStackCap) and
    // fanin_count == 129 (> kStackCap, exercising filter_local_fanins heap fallback)
    // with a subset of producers marked inline_completed.
    {
        constexpr int32_t kNumProducers = 129;
        constexpr int32_t kTask128 = kNumProducers;
        constexpr int32_t kTask129 = kNumProducers + 1;
        std::vector<std::vector<int32_t>> fanins(static_cast<size_t>(kTask129 + 1));
        for (int32_t p = 0; p < 128; ++p)
            fanins[static_cast<size_t>(kTask128)].push_back(p);
        for (int32_t p = 0; p < 129; ++p)
            fanins[static_cast<size_t>(kTask129)].push_back(p);

        auto tasks = cube_tasks(fanins);
        std::vector<int32_t> expected_local(static_cast<size_t>(kNumProducers), -1);
        std::vector<uint32_t> expected_task_ids;
        int32_t next_local = 0;
        for (int32_t p = 0; p < kNumProducers; ++p) {
            if (p % 16 == 0 && p < 128) {
                tasks[static_cast<size_t>(p)].inline_completed = true;
            } else {
                expected_local[static_cast<size_t>(p)] = next_local++;
                expected_task_ids.push_back(static_cast<uint32_t>(p));
            }
        }
        const size_t idx_128 = expected_task_ids.size();
        expected_task_ids.push_back(static_cast<uint32_t>(kTask128));
        const size_t idx_129 = expected_task_ids.size();
        expected_task_ids.push_back(static_cast<uint32_t>(kTask129));

        std::vector<int32_t> expected_fanins_128;
        for (int32_t p = 0; p < 128; ++p)
            if (expected_local[static_cast<size_t>(p)] >= 0) expected_fanins_128.push_back(expected_local[p]);
        std::vector<int32_t> expected_fanins_129 = expected_fanins_128;
        expected_fanins_129.push_back(expected_local[128]);
        ASSERT_EQ(expected_fanins_128.size(), 120U);
        ASSERT_EQ(expected_fanins_129.size(), 121U);

        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        ASSERT_EQ(phases.size(), 1U);
        EXPECT_FALSE(phases[0].phase_exit_sync);
        EXPECT_EQ(phases[0].task_ids, expected_task_ids);
        ASSERT_EQ(phases[0].tasks.size(), expected_task_ids.size());
        ASSERT_EQ(phases[0].fanins.size(), expected_task_ids.size());

        EXPECT_EQ(phases[0].fanins[idx_128], expected_fanins_128);
        EXPECT_EQ(phases[0].tasks[idx_128].fanin_count, static_cast<int32_t>(expected_fanins_128.size()));
        EXPECT_EQ(phases[0].tasks[idx_128].fanin_ids, phases[0].fanins[idx_128].data());
        for (size_t j = 0; j < expected_fanins_128.size(); ++j)
            EXPECT_EQ(phases[0].tasks[idx_128].fanin_ids[j], expected_fanins_128[j]);

        EXPECT_EQ(phases[0].fanins[idx_129], expected_fanins_129);
        EXPECT_EQ(phases[0].tasks[idx_129].fanin_count, static_cast<int32_t>(expected_fanins_129.size()));
        EXPECT_EQ(phases[0].tasks[idx_129].fanin_ids, phases[0].fanins[idx_129].data());
        for (size_t j = 0; j < expected_fanins_129.size(); ++j)
            EXPECT_EQ(phases[0].tasks[idx_129].fanin_ids[j], expected_fanins_129[j]);
    }
}

TEST(CalendarPhases, ControlFoldingLinearConsumerTrackingMatchesAllEdgeCases) {
    // 1. Mixed shared-control P feeding N=8 single-consumer controls C_1..C_N -> compute K_1..K_N,
    //    plus an unrelated active task U whose fanin row must remain valid after folding.
    {
        // 0: compute root, 1: shared control P, 2..9: C_1..C_8, 10..17: K_1..K_8, 18: unrelated U -> {0}
        constexpr int kN = 8;
        std::vector<std::vector<int32_t>> fanins(19);
        fanins[1] = {0};
        for (int i = 0; i < kN; ++i) {
            fanins[2 + i] = {1};
            fanins[10 + i] = {2 + i};
        }
        fanins[18] = {0};
        auto tasks = cube_tasks(fanins);
        tasks[1].core_type_index = 1;
        tasks[1].active_mask = 0;
        for (int i = 0; i < kN; ++i) {
            tasks[2 + i].core_type_index = 1;
            tasks[2 + i].active_mask = 0;
        }
        std::vector<std::vector<int32_t>> folded_rows;
        std::vector<int64_t> folded;
        ASSERT_TRUE(percounter_fold_dependency_tasks(tasks, folded_rows, folded));
        EXPECT_EQ(folded, (std::vector<int64_t>{2, 3, 4, 5, 6, 7, 8, 9}));
        EXPECT_FALSE(tasks[1].inline_completed);
        for (int i = 0; i < kN; ++i) {
            EXPECT_TRUE(tasks[2 + i].inline_completed);
            ASSERT_EQ(tasks[10 + i].fanin_count, 1);
            EXPECT_EQ(tasks[10 + i].fanin_ids[0], 1);
            EXPECT_EQ(folded_rows[10 + i], (std::vector<int32_t>{1}));
        }
        // Unrelated active task U's row was materialized and stays intact.
        ASSERT_EQ(tasks[18].fanin_count, 1);
        EXPECT_EQ(tasks[18].fanin_ids[0], 0);
        EXPECT_EQ(folded_rows[18], (std::vector<int32_t>{0}));
    }

    // 2. Shared control P becomes single-consumer after downstream C folds into K,
    //    so P is re-enqueued and folded in exact order {C, P}.
    {
        // 0: compute, 1: shared control P -> {0}, 2: control C -> {1}, 3: compute K -> {1, 2}
        std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {1, 2}};
        auto tasks = cube_tasks(fanins);
        tasks[1].core_type_index = 1;
        tasks[1].active_mask = 0;
        tasks[2].core_type_index = 1;
        tasks[2].active_mask = 0;
        std::vector<std::vector<int32_t>> folded_rows;
        std::vector<int64_t> folded;
        ASSERT_TRUE(percounter_fold_dependency_tasks(tasks, folded_rows, folded));
        EXPECT_EQ(folded, (std::vector<int64_t>{2, 1}));
        EXPECT_TRUE(tasks[1].inline_completed);
        EXPECT_TRUE(tasks[2].inline_completed);
        ASSERT_EQ(tasks[3].fanin_count, 1);
        EXPECT_EQ(tasks[3].fanin_ids[0], 0);
        EXPECT_EQ(folded_rows[3], (std::vector<int32_t>{0}));
    }

    // 3. Duplicate edges in an input fanin row do not corrupt deduped consumer count/XOR.
    {
        std::vector<std::vector<int32_t>> fanins{{}, {0, 0}, {1, 1}};
        std::vector<bool> active{true, true, true};
        std::vector<bool> controls{false, true, false};
        const auto folded = scheduler_fold_control_fanin(fanins, active, controls, CHIP_MAX_FANIN);
        EXPECT_EQ(folded, (std::vector<int64_t>{1}));
        EXPECT_EQ(fanins[2], (std::vector<int32_t>{0}));
    }

    // 4. Merge cap boundary: merged fanin == 128 folds; merged fanin == 129 stays unfolded.
    for (int extra : {0, 1}) {
        // 0..(127 + extra): compute producers (128 + extra producers)
        // ctrl: depends on 0..63 (64 producers)
        // sink: depends on ctrl + 64..(127 + extra) -> merged size = 64 + (64 + extra) = 128 + extra
        const int num_prods = 128 + extra;
        const int ctrl = num_prods;
        const int sink = num_prods + 1;
        std::vector<std::vector<int32_t>> fanins(static_cast<size_t>(sink + 1));
        for (int p = 0; p < 64; ++p)
            fanins[static_cast<size_t>(ctrl)].push_back(p);
        fanins[static_cast<size_t>(sink)].push_back(ctrl);
        for (int p = 64; p < num_prods; ++p)
            fanins[static_cast<size_t>(sink)].push_back(p);
        auto tasks = cube_tasks(fanins);
        tasks[static_cast<size_t>(ctrl)].core_type_index = 1;
        tasks[static_cast<size_t>(ctrl)].active_mask = 0;
        std::vector<std::vector<int32_t>> folded_rows;
        std::vector<int64_t> folded;
        ASSERT_TRUE(percounter_fold_dependency_tasks(tasks, folded_rows, folded));
        if (extra == 0) {
            EXPECT_EQ(folded, (std::vector<int64_t>{ctrl}));
            EXPECT_TRUE(tasks[static_cast<size_t>(ctrl)].inline_completed);
            EXPECT_EQ(tasks[static_cast<size_t>(sink)].fanin_count, 128);
            EXPECT_EQ(folded_rows[static_cast<size_t>(sink)].size(), 128U);
        } else {
            EXPECT_TRUE(folded.empty());
            EXPECT_FALSE(tasks[static_cast<size_t>(ctrl)].inline_completed);
            EXPECT_EQ(tasks[static_cast<size_t>(sink)].fanin_count, 66);
        }
    }
}

TEST(CalendarPhases, BoundedScratchPoolReusesSlotsAndDropsOverflowWithoutThrowing) {
    struct DummyScratch {
        int tag{0};
    };
    BoundedScratchPool<DummyScratch, 4> pool;
    const DummyScratch *first_ptr = nullptr;
    {
        BoundedScratchLease<DummyScratch, 4> lease(pool);
        ASSERT_NE(lease.item, nullptr);
        lease.item->tag = 42;
        first_ptr = lease.item.get();
    }
    {
        BoundedScratchLease<DummyScratch, 4> reused(pool);
        EXPECT_EQ(reused.item.get(), first_ptr);
        EXPECT_EQ(reused.item->tag, 42);
    }
    // Acquire 6 concurrent leases (> 4 slots) and release all; pool stays bounded at 4.
    std::vector<std::unique_ptr<BoundedScratchLease<DummyScratch, 4>>> leases;
    for (int i = 0; i < 6; ++i)
        leases.push_back(std::make_unique<BoundedScratchLease<DummyScratch, 4>>(pool));
    leases.clear();
    size_t occupied = 0;
    for (const auto &slot : pool.slots)
        if (slot) ++occupied;
    EXPECT_EQ(occupied, 4U);

    // Multi-threaded acquire/release stress: 16 threads x 100 iterations on a 4-slot pool.
    {
        constexpr int kThreads = 16;
        constexpr int kIters = 100;
        std::atomic<int> completed{0};
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t]() {
                for (int iter = 0; iter < kIters; ++iter) {
                    BoundedScratchLease<DummyScratch, 4> lease(pool);
                    ASSERT_NE(lease.item, nullptr);
                    lease.item->tag = t * kIters + iter;
                    EXPECT_EQ(lease.item->tag, t * kIters + iter);
                }
                completed.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto &w : workers)
            w.join();
        EXPECT_EQ(completed.load(std::memory_order_relaxed), kThreads);
        size_t post_occupied = 0;
        for (const auto &slot : pool.slots)
            if (slot) ++post_occupied;
        EXPECT_LE(post_occupied, 4U);
        EXPECT_GT(post_occupied, 0U);
    }
}

TEST(CalendarPhases, AdvanceSeenEpochBaseHandlesMonotonicityResizeAndWraparound) {
    std::vector<uint32_t> seen;
    uint32_t seen_base = 0;

    const uint32_t base0 = advance_seen_epoch_base(seen, seen_base, 4);
    EXPECT_EQ(base0, 0U);
    EXPECT_EQ(seen_base, 4U);
    EXPECT_EQ(seen, (std::vector<uint32_t>{0, 0, 0, 0}));
    seen[0] = base0 + 1U;
    seen[2] = base0 + 4U;

    // Cross-bind monotonicity: same-or-smaller count advances base without clearing `seen`.
    const uint32_t base1 = advance_seen_epoch_base(seen, seen_base, 3);
    EXPECT_EQ(base1, 4U);
    EXPECT_EQ(seen_base, 7U);
    EXPECT_EQ(seen[0], 1U);
    EXPECT_EQ(seen[2], 4U);
    EXPECT_GT(base1 + 1U, seen[2]);

    // Growing count resizes and zeroes `seen` and resets `seen_base`.
    const uint32_t base2 = advance_seen_epoch_base(seen, seen_base, 6);
    EXPECT_EQ(base2, 0U);
    EXPECT_EQ(seen_base, 6U);
    EXPECT_EQ(seen, (std::vector<uint32_t>{0, 0, 0, 0, 0, 0}));

    // Just below UINT32_MAX wraparound: advances monotonically without overflowing.
    seen[1] = 42U;
    seen_base = UINT32_MAX - 6U;
    const uint32_t base3 = advance_seen_epoch_base(seen, seen_base, 5);
    EXPECT_EQ(base3, UINT32_MAX - 6U);
    EXPECT_EQ(seen_base, UINT32_MAX - 1U);
    EXPECT_EQ(seen[1], 42U);

    // Wraparound: clears `seen` and resets `seen_base` to 0.
    seen[0] = UINT32_MAX - 1U;
    const uint32_t base4 = advance_seen_epoch_base(seen, seen_base, 5);
    EXPECT_EQ(base4, 0U);
    EXPECT_EQ(seen_base, 5U);
    EXPECT_EQ(seen, (std::vector<uint32_t>{0, 0, 0, 0, 0, 0}));

    // Zero count is a no-op.
    const uint32_t base5 = advance_seen_epoch_base(seen, seen_base, 0);
    EXPECT_EQ(base5, 5U);
    EXPECT_EQ(seen_base, 5U);
}

TEST(CalendarPhases, WireLazyNotifyLayoutContracts) {
    static_assert(sizeof(CalendarRangeHeader) == 96);
    static_assert(sizeof(PercounterGraphInvocation) == 64);
    CalendarRangeHeader header{};
    EXPECT_EQ(header.head_notify_slots_count, 0U);
    EXPECT_EQ(header.notify_reset_flags, 0U);
    PercounterGraphInvocation inv{};
    EXPECT_EQ(inv.notify_reset_begin, 0U);
    EXPECT_EQ(inv.notify_reset_end, 0U);
    // The six fields used by the invocation planner leave the reset interval empty.
    PercounterGraphInvocation pending{16, 1, 2, 3, PERCOUNTER_GRAPH_PREP_PENDING, 0};
    EXPECT_EQ(pending.notify_reset_begin, 0U);
    EXPECT_EQ(pending.notify_reset_end, 0U);
}

TEST(CalendarPhases, AssembleGroupsNotifySlotsBetweenHeadAndDeferredPhases) {
    constexpr uint32_t clusters = 2;

    // 0-Graph keeps head_notify_slots_count == 0 and empty remap metadata.
    {
        const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0, 1}};
        auto outer = cube_tasks(fanins);
        RangeCalendarImage image;
        build_test_range_image(outer, {}, clusters, &image);
        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.head_notify_slots_count, 0U);
        EXPECT_EQ(header.notify_reset_flags, 0U);
        EXPECT_TRUE(image.completion_slot_remap.empty());
        EXPECT_TRUE(image.fanin_slot_remap.empty());
        EXPECT_TRUE(image.invocation_notify_resets.empty());
    }

    const auto slot_index_for = [](const std::vector<uint64_t> &notifications, uint64_t address) -> uint32_t {
        for (size_t i = 0; i < notifications.size(); ++i) {
            if (notifications[i] == address) return static_cast<uint32_t>(i);
        }
        return UINT32_MAX;
    };

    // Ord0 + Graph0 + Graph1 + trailing ordinary tail introducing new completion + fanin slots.
    {
        constexpr uint32_t kClusters = 4;
        const BodyTaskShape single_cube{1, false, false, 1, 1};
        const BodyTaskShape pair_cube{1, false, false, 2, 2};
        // Two 1-block producers -> 2-block consumer on 4 clusters avoids full-wave barrier folding and yields a
        // per-invocation fused_fanin slot.
        const BodyTaskShape body_shapes[]{single_cube, single_cube, pair_cube, single_cube};
        const int32_t offsets[]{0, 0, 0, 2, 3};
        const int32_t fanins[]{0, 1, 2};
        HostGraphTemplate body;
        ASSERT_EQ(
            build_graph_template(body_shapes, 4, offsets, fanins, 3, kClusters * 3, &body).status, TemplateStatus::OK
        );

        // The five producers after Graph 1 exceed the fused fan-in limit.
        const std::vector<std::vector<int32_t>> outer_fanins{{},  {},  {0, 1}, {2}, {3},
                                                             {3}, {3}, {3},    {3}, {4, 5, 6, 7, 8}};
        auto outer = cube_tasks(outer_fanins);
        outer[0].may_defer = true;
        outer[1].may_defer = true;
        outer[2].graph_invocation = 0;
        outer[3].graph_invocation = 1;
        for (size_t i = 4; i <= 8; ++i)
            outer[i].may_defer = true;
        outer[9].block_num = 2;
        const std::vector<GraphInvocationInput> inv_inputs{{2, 0}, {3, 0}};
        const GraphPlanInput graphs{&body, 1, inv_inputs.data(), inv_inputs.size()};

        RangeCalendarImage image;
        build_test_range_image(outer, graphs, kClusters, &image);
        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.initial_graph_invocation, 0U);
        EXPECT_EQ(header.notify_reset_flags, CALENDAR_NOTIFY_PHASE_PARTITION);
        EXPECT_GT(header.head_notify_slots_count, 0U);
        EXPECT_LT(header.head_notify_slots_count, header.notify_slots_count - 1U);
        ASSERT_EQ(image.invocation_notify_resets.size(), 2U);

        struct HostTables {
            PercounterControl control{};
            std::array<PercounterCounter, 24> counters{};
            std::array<PercounterGraphInvocation, 4> graph_invocations{};
        } tables;
        PercounterLayout layout{};
        layout.task_count = image.completion.tasks.size();
        layout.control_offset = offsetof(HostTables, control);
        layout.counters_offset = offsetof(HostTables, counters);
        layout.graph_invocation_count = 2;
        layout.graph_invocations_offset = offsetof(HostTables, graph_invocations);
        for (size_t id = 0; id < layout.task_count; ++id) {
            tables.counters[id].arguments_address = 0x4000 + id * 8;
            tables.counters[id].function_addresses[0] = 0x5000 + id * 4;
        }
        std::vector<uint64_t> notifications(header.notify_slots_count);
        for (size_t i = 0; i < notifications.size(); ++i)
            notifications[i] = 0x10000 + i * 32;
        ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notifications));
        EXPECT_EQ(image.load<CalendarRangeHeader>(0).progress_notify, notifications.back());

        // Completion slots first allocated by ordinary tasks belong to HEAD.
        for (const uint32_t ord_task : {uint32_t{0}, uint32_t{1}, uint32_t{4}, uint32_t{5}, uint32_t{6}}) {
            const uint64_t addr = tables.counters[ord_task].completion_notify_address;
            if (addr == 0) continue;
            const uint32_t idx = slot_index_for(notifications, addr);
            EXPECT_LT(idx, header.head_notify_slots_count) << "ord_task=" << ord_task;
        }
        ASSERT_EQ(image.fanin_slot_remap.size(), image.fanin_slot_count);
        bool saw_fanin = false;
        bool saw_fused_fanin = false;
        bool saw_completion = false;
        bool saw_fused_producer = false;
        for (const auto &wait : image.waits) {
            const auto decoded = image.load<CalendarWait>(wait.offset);
            const uint64_t addr = decoded.read_cmd & ~CALENDAR_WAIT_TAG_MASK;
            const uint32_t idx = slot_index_for(notifications, addr);
            if (wait.kind == RangeCalendarImage::WaitKind::FANIN) {
                // Tail 5-producer FANIN belongs to an ordinary phase: exact remap and HEAD membership.
                ASSERT_LT(wait.index, image.fanin_slot_remap.size());
                EXPECT_EQ(addr, notifications[image.fanin_slot_remap[wait.index]]);
                EXPECT_LT(idx, header.head_notify_slots_count);
                for (uint32_t p = 1; p <= wait.target; ++p) {
                    const uint32_t prod_off = wait.offset + static_cast<uint32_t>(p * sizeof(CalendarWait));
                    const auto it = std::find_if(image.waits.begin(), image.waits.end(), [&](const auto &w) {
                        return w.offset == prod_off && w.kind == RangeCalendarImage::WaitKind::COMPLETION;
                    });
                    ASSERT_NE(it, image.waits.end());
                    const uint64_t prod_addr = image.load<CalendarWait>(it->offset).read_cmd & ~CALENDAR_WAIT_TAG_MASK;
                    ASSERT_LT(it->index, image.completion.tasks.size());
                    const uint32_t raw_slot = image.completion.tasks[it->index].slot;
                    ASSERT_LT(raw_slot, image.completion_slot_remap.size());
                    EXPECT_EQ(slot_index_for(notifications, prod_addr), image.completion_slot_remap[raw_slot]);
                    EXPECT_EQ(prod_addr, tables.counters[it->index].completion_notify_address);
                    EXPECT_NE(prod_addr, addr);
                    EXPECT_LT(slot_index_for(notifications, prod_addr), header.head_notify_slots_count);
                }
                saw_fanin = true;
            } else if (wait.kind == RangeCalendarImage::WaitKind::FUSED_FANIN) {
                ASSERT_LT(wait.index, image.fused_fanins.size());
                const auto &group = image.fused_fanins[wait.index];
                ASSERT_LT(group.slot, image.fanin_slot_remap.size());
                EXPECT_EQ(addr, notifications[image.fanin_slot_remap[group.slot]]);
                ASSERT_GT(group.producer_count, 0U);
                for (uint32_t p = 0; p < group.producer_count; ++p)
                    EXPECT_EQ(addr, tables.counters[group.producers[p]].completion_notify_address);
                if (group.producers[0] < outer.size()) {
                    EXPECT_LT(idx, header.head_notify_slots_count);
                } else if (group.producers[0] < outer.size() + 4U) {
                    EXPECT_GE(idx, tables.graph_invocations[0].notify_reset_begin);
                    EXPECT_LT(idx, tables.graph_invocations[0].notify_reset_end);
                } else {
                    EXPECT_GE(idx, tables.graph_invocations[1].notify_reset_begin);
                    EXPECT_LT(idx, tables.graph_invocations[1].notify_reset_end);
                }
                saw_fused_fanin = true;
            } else if (wait.kind == RangeCalendarImage::WaitKind::COMPLETION) {
                EXPECT_EQ(addr, tables.counters[wait.index].completion_notify_address);
                EXPECT_LT(idx, header.notify_slots_count - 1U);
                saw_completion = true;
            } else if (wait.kind == RangeCalendarImage::WaitKind::FUSED_PRODUCER) {
                EXPECT_EQ(addr, tables.counters[wait.index].completion_notify_address);
                EXPECT_LT(idx, header.notify_slots_count - 1U);
                saw_fused_producer = true;
            }
        }
        EXPECT_TRUE(saw_fanin);
        EXPECT_TRUE(saw_fused_fanin);
        EXPECT_TRUE(saw_completion);
        EXPECT_TRUE(saw_fused_producer);

        // Deferred Graph 0 and Graph 1 hold contiguous, disjoint, monotonic ranges in [head, total - 1).
        const auto &inv0 = tables.graph_invocations[0];
        const auto &inv1 = tables.graph_invocations[1];
        EXPECT_GE(inv0.notify_reset_begin, header.head_notify_slots_count);
        EXPECT_LT(inv0.notify_reset_begin, inv0.notify_reset_end);
        EXPECT_LE(inv0.notify_reset_end, inv1.notify_reset_begin);
        EXPECT_LT(inv1.notify_reset_begin, inv1.notify_reset_end);
        EXPECT_LE(inv1.notify_reset_end, header.notify_slots_count - 1U);

        // Fused fanin slots in Graph 0 and Graph 1 land in their own invocation's deferred reset window.
        bool saw_g0 = false, saw_g1 = false;
        for (const auto &group : image.fused_fanins) {
            const uint64_t addr = tables.counters[group.producers[0]].completion_notify_address;
            const uint32_t idx = slot_index_for(notifications, addr);
            if (group.producers[0] < outer.size()) {
                EXPECT_LT(idx, header.head_notify_slots_count);
            } else if (group.producers[0] < outer.size() + 4U) {
                EXPECT_GE(idx, inv0.notify_reset_begin);
                EXPECT_LT(idx, inv0.notify_reset_end);
                saw_g0 = true;
            } else {
                EXPECT_GE(idx, inv1.notify_reset_begin);
                EXPECT_LT(idx, inv1.notify_reset_end);
                saw_g1 = true;
            }
        }
        EXPECT_TRUE(saw_g0);
        EXPECT_TRUE(saw_g1);
    }

    // init_g=1: Phase 0 Graph places its slots in HEAD with an empty reset range; Graph 1 stays deferred.
    {
        constexpr uint32_t kClusters = 4;
        const BodyTaskShape single_cube{1, false, false, 1, 1};
        const BodyTaskShape pair_cube{1, false, false, 2, 2};
        const BodyTaskShape body_shapes[]{single_cube, single_cube, pair_cube, single_cube};
        const int32_t offsets[]{0, 0, 0, 2, 3};
        const int32_t fanins[]{0, 1, 2};
        HostGraphTemplate body;
        ASSERT_EQ(
            build_graph_template(body_shapes, 4, offsets, fanins, 3, kClusters * 3, &body).status, TemplateStatus::OK
        );

        const std::vector<std::vector<int32_t>> outer_fanins{{}, {0}};
        auto outer = cube_tasks(outer_fanins);
        outer[0].graph_invocation = 0;
        outer[1].graph_invocation = 1;
        const std::vector<GraphInvocationInput> inv_inputs{{0, 0}, {1, 0}};
        const GraphPlanInput graphs{&body, 1, inv_inputs.data(), inv_inputs.size()};

        RangeCalendarImage image;
        build_test_range_image(outer, graphs, kClusters, &image);
        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.initial_graph_invocation, 1U);
        EXPECT_EQ(header.notify_reset_flags, CALENDAR_NOTIFY_PHASE_PARTITION);
        EXPECT_GT(header.head_notify_slots_count, 0U);
        EXPECT_LT(header.head_notify_slots_count, header.notify_slots_count - 1U);
        ASSERT_EQ(image.invocation_notify_resets.size(), 2U);
        EXPECT_EQ(image.invocation_notify_resets[0].begin, image.invocation_notify_resets[0].end);
        EXPECT_GE(image.invocation_notify_resets[1].begin, header.head_notify_slots_count);
        EXPECT_LT(image.invocation_notify_resets[1].begin, image.invocation_notify_resets[1].end);
        EXPECT_EQ(image.invocation_notify_resets[1].end, header.notify_slots_count - 1U);

        struct HostTables {
            PercounterControl control{};
            std::array<PercounterCounter, 12> counters{};
            std::array<PercounterGraphInvocation, 2> graph_invocations{};
        } tables;
        PercounterLayout layout{};
        layout.task_count = image.completion.tasks.size();
        layout.control_offset = offsetof(HostTables, control);
        layout.counters_offset = offsetof(HostTables, counters);
        layout.graph_invocation_count = 2;
        layout.graph_invocations_offset = offsetof(HostTables, graph_invocations);
        for (size_t id = 0; id < layout.task_count; ++id) {
            tables.counters[id].arguments_address = 0x4000 + id * 8;
            tables.counters[id].function_addresses[0] = 0x5000 + id * 4;
        }
        std::vector<uint64_t> notifications(header.notify_slots_count);
        for (size_t i = 0; i < notifications.size(); ++i)
            notifications[i] = 0x20000 + i * 32;
        ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notifications));
        EXPECT_EQ(tables.graph_invocations[0].notify_reset_begin, tables.graph_invocations[0].notify_reset_end);
        EXPECT_LT(
            slot_index_for(notifications, tables.counters[2].completion_notify_address), header.head_notify_slots_count
        );
        const uint32_t g1_slot = slot_index_for(notifications, tables.counters[6].completion_notify_address);
        EXPECT_GE(g1_slot, tables.graph_invocations[1].notify_reset_begin);
        EXPECT_LT(g1_slot, tables.graph_invocations[1].notify_reset_end);
    }

    // ord0 (BarrierOnly, 0 HEAD slots) -> Graph0 -> Graph1: head_notify_slots_count == 0 with phased flag.
    {
        constexpr uint32_t kClusters = 4;
        const BodyTaskShape single_cube{1, false, false, 1, 1};
        const BodyTaskShape pair_cube{1, false, false, 2, 2};
        const BodyTaskShape body_shapes[]{single_cube, single_cube, pair_cube, single_cube};
        const int32_t offsets[]{0, 0, 0, 2, 3};
        const int32_t fanins[]{0, 1, 2};
        HostGraphTemplate body;
        ASSERT_EQ(
            build_graph_template(body_shapes, 4, offsets, fanins, 3, kClusters * 3, &body).status, TemplateStatus::OK
        );

        const std::vector<std::vector<int32_t>> outer_fanins{{}, {0}, {1}};
        auto outer = cube_tasks(outer_fanins);
        outer[0].block_num = kClusters * 2;  // Full-wave ordinary op folds to BarrierOnly (0 slots).
        outer[1].graph_invocation = 0;
        outer[2].graph_invocation = 1;
        const std::vector<GraphInvocationInput> inv_inputs{{1, 0}, {2, 0}};
        const GraphPlanInput graphs{&body, 1, inv_inputs.data(), inv_inputs.size()};

        RangeCalendarImage image;
        build_test_range_image(outer, graphs, kClusters, &image);
        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.initial_graph_invocation, 0U);
        EXPECT_EQ(header.head_notify_slots_count, 0U);
        EXPECT_EQ(header.notify_reset_flags, CALENDAR_NOTIFY_PHASE_PARTITION);
        EXPECT_GE(header.notify_slots_count, 3U);
        ASSERT_EQ(image.invocation_notify_resets.size(), 2U);
        EXPECT_EQ(image.invocation_notify_resets[0].begin, 0U);
        EXPECT_LT(image.invocation_notify_resets[0].begin, image.invocation_notify_resets[0].end);
        EXPECT_LE(image.invocation_notify_resets[0].end, image.invocation_notify_resets[1].begin);
        EXPECT_LT(image.invocation_notify_resets[1].begin, image.invocation_notify_resets[1].end);
        EXPECT_EQ(image.invocation_notify_resets[1].end, header.notify_slots_count - 1U);
    }
}

TEST(CalendarPhases, HeadNotifyResetPreservesDeferredSlotsAndRejectsNullAddresses) {
    struct ResetImage {
        CalendarRangeHeader header{};
        std::array<uint64_t, 16> slots{};
    } image{};
    image.header.notify_slots_offset = offsetof(ResetImage, slots);
    image.header.notify_slots_count = static_cast<uint32_t>(image.slots.size());

    constexpr uint32_t kSentinel = 0xdeadbeefU;
    std::array<uint32_t, 16> words{};

    // 0-Graph unpartitioned header (flags == 0, head == 0) zeroes every slot.
    words.fill(kSentinel);
    for (size_t i = 0; i < words.size(); ++i)
        image.slots[i] = reinterpret_cast<uint64_t>(&words[i]);
    image.header.notify_reset_flags = 0;
    image.header.head_notify_slots_count = 0;
    for (int32_t t = 0; t < 4; ++t)
        ASSERT_TRUE(percounter_reset_calendar_notifications_partition(image.header, t, 4));
    for (uint32_t w : words)
        EXPECT_EQ(w, 0U);

    // Non-zero head_notify_slots_count without CALENDAR_NOTIFY_PHASE_PARTITION is rejected.
    image.header.notify_reset_flags = 0;
    image.header.head_notify_slots_count = 3;
    EXPECT_FALSE(percounter_reset_calendar_notifications_partition(image.header, 0, 1));

    // Selective HEAD clear: only [0 .. head_notify_slots_count - 1] and notify_slots_count - 1 are zeroed,
    // and wrote_any is false for deferred-only slices.
    image.header.notify_reset_flags = CALENDAR_NOTIFY_PHASE_PARTITION;
    for (int32_t threads = 1; threads <= 5; ++threads) {
        words.fill(kSentinel);
        for (size_t i = 0; i < words.size(); ++i)
            image.slots[i] = reinterpret_cast<uint64_t>(&words[i]);
        image.header.head_notify_slots_count = 3;
        for (int32_t t = 0; t < threads; ++t) {
            bool wrote_any = false;
            ASSERT_TRUE(percounter_reset_calendar_notifications_partition(image.header, t, threads, &wrote_any));
            const uint32_t lo = static_cast<uint32_t>((uint64_t{16} * t) / threads);
            const uint32_t hi = static_cast<uint32_t>((uint64_t{16} * (t + 1)) / threads);
            const bool touches_head_or_tail = lo < 3U || hi == 16U;
            EXPECT_EQ(wrote_any, touches_head_or_tail) << "threads=" << threads << " t=" << t;
        }
        for (size_t i = 0; i < 3; ++i)
            EXPECT_EQ(words[i], 0U);
        for (size_t i = 3; i + 1 < words.size(); ++i)
            EXPECT_EQ(words[i], kSentinel) << "threads=" << threads << " slot=" << i;
        EXPECT_EQ(words.back(), 0U);
    }

    // Phased Multi-Graph with 0 HEAD completion/fanin slots: clear ONLY progress_notify at tail.
    for (int32_t threads = 1; threads <= 5; ++threads) {
        words.fill(kSentinel);
        for (size_t i = 0; i < words.size(); ++i)
            image.slots[i] = reinterpret_cast<uint64_t>(&words[i]);
        image.header.head_notify_slots_count = 0;
        image.header.notify_reset_flags = CALENDAR_NOTIFY_PHASE_PARTITION;
        for (int32_t t = 0; t < threads; ++t) {
            bool wrote_any = false;
            ASSERT_TRUE(percounter_reset_calendar_notifications_partition(image.header, t, threads, &wrote_any));
            EXPECT_EQ(wrote_any, t + 1 == threads) << "threads=" << threads << " t=" << t;
        }
        for (size_t i = 0; i + 1 < words.size(); ++i)
            EXPECT_EQ(words[i], kSentinel) << "threads=" << threads << " slot=" << i;
        EXPECT_EQ(words.back(), 0U);
    }

    // Unknown notify_reset_flags bit must be rejected.
    image.header.notify_reset_flags = CALENDAR_NOTIFY_PHASE_PARTITION << 1U;
    EXPECT_FALSE(percounter_reset_calendar_notifications_partition(image.header, 0, 1));
    image.header.notify_reset_flags = CALENDAR_NOTIFY_PHASE_PARTITION;

    // Null address anywhere in deferred slots is still rejected during HEAD validation.
    image.header.head_notify_slots_count = 3;
    image.slots[8] = 0;
    bool all_ok = true;
    for (int32_t t = 0; t < 4; ++t)
        all_ok &= percounter_reset_calendar_notifications_partition(image.header, t, 4);
    EXPECT_FALSE(all_ok);

    // Out-of-bounds head_notify_slots_count > notify_slots_count is rejected.
    image.slots[8] = reinterpret_cast<uint64_t>(&words[8]);
    image.header.head_notify_slots_count = static_cast<uint32_t>(image.slots.size() + 1);
    EXPECT_FALSE(percounter_reset_calendar_notifications_partition(image.header, 0, 1));
}

TEST(CalendarPhases, ValidationRejectsMalformedHeadAndResetIntervals) {
    // 0-Graph assembly rejects head_notify_slots_count != 0.
    {
        PercounterControl control{};
        CalendarRangeHeader header{};
        header.worker_count = PLATFORM_CORES_PER_BLOCKDIM;
        header.lanes_offset = sizeof(header);
        header.source_bytes = header.lanes_offset + header.worker_count * sizeof(CalendarLane);
        header.execution_bytes = header.source_bytes;
        control.calendar_offset = sizeof(control);
        control.image_bytes = control.calendar_offset + header.execution_bytes;
        header.head_notify_slots_count = 1;
        EXPECT_FALSE(validate_calendar_assembly(&control, header));
        header.head_notify_slots_count = 0;
        header.notify_reset_flags = CALENDAR_NOTIFY_PHASE_PARTITION;
        EXPECT_FALSE(validate_calendar_assembly(&control, header));
    }

    constexpr uint32_t clusters = 4;
    const BodyTaskShape single_cube{1, false, false, 1, 1};
    const BodyTaskShape pair_cube{1, false, false, 2, 2};
    const BodyTaskShape body_shapes[]{single_cube, single_cube, pair_cube, single_cube, single_cube, pair_cube};
    const int32_t offsets[]{0, 0, 0, 2, 2, 2, 4};
    const int32_t fanins[]{0, 1, 3, 4};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(body_shapes, 6, offsets, fanins, 4, clusters * 3, &body).status, TemplateStatus::OK);
    const std::vector<GraphInvocationInput> invocations{{1, 0}, {2, 0}};
    const GraphPlanInput graphs{&body, 1, invocations.data(), invocations.size()};
    const std::vector<std::vector<int32_t>> fanins_outer{{}, {0}, {1}};
    auto outer = cube_tasks(fanins_outer);
    outer[0].may_defer = true;
    outer[1].graph_invocation = 0;
    outer[2].graph_invocation = 1;

    RangeCalendarImage image;
    build_test_range_image(outer, graphs, clusters, &image);
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_GE(header.notify_slots_count, 5U);
    ASSERT_GE(image.invocation_notify_resets.size(), 2U);

    const auto check_invalid_with = [&](auto mutate) {
        WireGraphRig rig;
        init_wire_graph_rig(rig, image, outer, invocations, clusters);
        for (size_t g = 0; g < 2; ++g) {
            rig.inv_table[g].notify_reset_begin = image.invocation_notify_resets[g].begin;
            rig.inv_table[g].notify_reset_end = image.invocation_notify_resets[g].end;
        }
        mutate(rig);
        EXPECT_FALSE(validate_calendar_assembly(rig.control, *rig.wire));

        WireGraphRig early_rig;
        init_wire_graph_rig(early_rig, image, outer, invocations, clusters);
        for (size_t g = 0; g < 2; ++g) {
            early_rig.inv_table[g].notify_reset_begin = image.invocation_notify_resets[g].begin;
            early_rig.inv_table[g].notify_reset_end = image.invocation_notify_resets[g].end;
        }
        mutate(early_rig);
        Runtime runtime;
        runtime.set_worker_count(static_cast<int32_t>(early_rig.wire->worker_count));
        EXPECT_FALSE(
            validate_calendar_graph_header(&runtime, early_rig.control) &&
            validate_calendar_invocations_and_order(early_rig.control, *early_rig.wire, early_rig.progress)
        );
    };

    // Baseline is valid across both validate_calendar_assembly and validate_calendar_graph_header/invocations.
    {
        WireGraphRig rig;
        init_wire_graph_rig(rig, image, outer, invocations, clusters);
        for (size_t g = 0; g < 2; ++g) {
            rig.inv_table[g].notify_reset_begin = image.invocation_notify_resets[g].begin;
            rig.inv_table[g].notify_reset_end = image.invocation_notify_resets[g].end;
        }
        ASSERT_TRUE(validate_calendar_assembly(rig.control, *rig.wire));
        Runtime runtime;
        runtime.set_worker_count(static_cast<int32_t>(rig.wire->worker_count));
        EXPECT_TRUE(validate_calendar_graph_header(&runtime, rig.control));
        EXPECT_TRUE(validate_calendar_invocations_and_order(rig.control, *rig.wire, rig.progress));
    }

    check_invalid_with([](WireGraphRig &rig) {
        rig.wire->notify_reset_flags = CALENDAR_NOTIFY_PHASE_PARTITION << 1U;
    });
    check_invalid_with([](WireGraphRig &rig) {
        rig.wire->head_notify_slots_count = rig.wire->notify_slots_count + 1;
    });
    check_invalid_with([](WireGraphRig &rig) {
        rig.inv_table[0].notify_reset_begin = rig.inv_table[0].notify_reset_end + 1;
    });
    check_invalid_with([](WireGraphRig &rig) {
        rig.inv_table[0].notify_reset_begin = 0;
        rig.inv_table[0].notify_reset_end = rig.wire->head_notify_slots_count + 1;
    });
    check_invalid_with([](WireGraphRig &rig) {
        rig.wire->head_notify_slots_count = 2;
        rig.inv_table[0].notify_reset_begin = 1;
        rig.inv_table[0].notify_reset_end = 1;
    });
    check_invalid_with([](WireGraphRig &rig) {
        // The half-open reset range must exclude the final progress slot.
        rig.inv_table[1].notify_reset_end = rig.wire->notify_slots_count;
    });
    check_invalid_with([](WireGraphRig &rig) {
        rig.inv_table[0].notify_reset_end = rig.inv_table[1].notify_reset_begin + 1;
    });
    check_invalid_with([](WireGraphRig &rig) {
        std::swap(rig.inv_table[0].notify_reset_begin, rig.inv_table[1].notify_reset_begin);
        std::swap(rig.inv_table[0].notify_reset_end, rig.inv_table[1].notify_reset_end);
    });
    check_invalid_with([](WireGraphRig &rig) {
        // Phased header cannot include progress_notify (notify_slots_count - 1) inside HEAD.
        rig.wire->head_notify_slots_count = rig.wire->notify_slots_count;
    });
    check_invalid_with([](WireGraphRig &rig) {
        // Interior gap between Graph 0 and Graph 1 leaves a deferred slot un-cleared across runs.
        ASSERT_GE(rig.inv_table[0].notify_reset_end - rig.inv_table[0].notify_reset_begin, 2U);
        rig.inv_table[0].notify_reset_end -= 1U;
    });
    check_invalid_with([](WireGraphRig &rig) {
        // Uncovered trailing deferred slots [reset_cursor, notify_slots_count - 1) must be rejected.
        rig.inv_table[1].notify_reset_begin = 0;
        rig.inv_table[1].notify_reset_end = 0;
    });
    check_invalid_with([](WireGraphRig &rig) {
        // Graph calendars must set CALENDAR_NOTIFY_PHASE_PARTITION (reject flags == 0 with non-empty ranges).
        rig.wire->notify_reset_flags = 0;
        rig.wire->head_notify_slots_count = 0;
    });
    check_invalid_with([](WireGraphRig &rig) {
        // Graph calendars must set CALENDAR_NOTIFY_PHASE_PARTITION even with empty ranges.
        rig.wire->notify_reset_flags = 0;
        rig.wire->head_notify_slots_count = 0;
        for (size_t g = 0; g < 2; ++g) {
            rig.inv_table[g].notify_reset_begin = 0;
            rig.inv_table[g].notify_reset_end = 0;
        }
    });
    check_invalid_with([](WireGraphRig &rig) {
        // Non-zero head_notify_slots_count without CALENDAR_NOTIFY_PHASE_PARTITION is rejected.
        rig.wire->notify_reset_flags = 0;
        rig.wire->head_notify_slots_count = 1;
    });

    // Positive edge: BarrierOnly empty range at reset_cursor passes under CALENDAR_NOTIFY_PHASE_PARTITION.
    {
        WireGraphRig rig;
        init_wire_graph_rig(rig, image, outer, invocations, clusters);
        rig.inv_table[0].notify_reset_begin = image.invocation_notify_resets[0].begin;
        rig.inv_table[0].notify_reset_end = rig.wire->notify_slots_count - 1U;
        rig.inv_table[1].notify_reset_begin = rig.wire->notify_slots_count - 1U;
        rig.inv_table[1].notify_reset_end = rig.wire->notify_slots_count - 1U;
        Runtime runtime;
        runtime.set_worker_count(static_cast<int32_t>(rig.wire->worker_count));
        EXPECT_TRUE(validate_calendar_assembly(rig.control, *rig.wire));
        EXPECT_TRUE(validate_calendar_graph_header(&runtime, rig.control));
        EXPECT_TRUE(validate_calendar_invocations_and_order(rig.control, *rig.wire, rig.progress));
    }

    // Isolated missing-flag test: a 1-slot (progress_notify-only) Graph calendar passes with
    // CALENDAR_NOTIFY_PHASE_PARTITION and fails solely when that flag is cleared to 0.
    {
        const std::vector<GraphInvocationInput> min_invs{{0, 0}};
        const GraphPlanInput min_graphs{&body, 1, min_invs.data(), min_invs.size()};
        const std::vector<std::vector<int32_t>> min_fanins{{}};
        auto min_outer = cube_tasks(min_fanins);
        min_outer[0].graph_invocation = 0;
        RangeCalendarImage min_image;
        build_test_range_image(min_outer, min_graphs, clusters, &min_image);

        WireGraphRig flag_rig;
        init_wire_graph_rig(flag_rig, min_image, min_outer, min_invs, clusters);
        auto *slots = reinterpret_cast<uint64_t *>(
            flag_rig.raw_control + flag_rig.calendar_offset + flag_rig.wire->notify_slots_offset
        );
        flag_rig.wire->notify_slots_count = 1U;
        flag_rig.wire->head_notify_slots_count = 0U;
        flag_rig.wire->progress_notify = slots[0];
        flag_rig.inv_table[0].notify_reset_begin = 0U;
        flag_rig.inv_table[0].notify_reset_end = 0U;

        Runtime runtime;
        runtime.set_worker_count(static_cast<int32_t>(flag_rig.wire->worker_count));
        ASSERT_TRUE(validate_calendar_assembly(flag_rig.control, *flag_rig.wire));
        ASSERT_TRUE(validate_calendar_graph_header(&runtime, flag_rig.control));
        ASSERT_TRUE(validate_calendar_invocations_and_order(flag_rig.control, *flag_rig.wire, flag_rig.progress));

        flag_rig.wire->notify_reset_flags = 0U;
        EXPECT_FALSE(validate_calendar_assembly(flag_rig.control, *flag_rig.wire));
        EXPECT_FALSE(validate_calendar_graph_header(&runtime, flag_rig.control));
        EXPECT_FALSE(validate_calendar_invocations_and_order(flag_rig.control, *flag_rig.wire, flag_rig.progress));
    }

    // Initial Graph invocation (step == 0 when initial_graph_invocation != 0) must stay empty
    // even when total deferred coverage reaches notify_slots_count - 1.
    const std::vector<GraphInvocationInput> init_invocations{{0, 0}, {1, 0}};
    const GraphPlanInput init_graphs{&body, 1, init_invocations.data(), init_invocations.size()};
    const std::vector<std::vector<int32_t>> init_fanins{{}, {0}};
    auto init_outer = cube_tasks(init_fanins);
    init_outer[0].graph_invocation = 0;
    init_outer[1].graph_invocation = 1;
    RangeCalendarImage init_image;
    build_test_range_image(init_outer, init_graphs, clusters, &init_image);
    ASSERT_EQ(init_image.invocation_notify_resets.size(), 2U);

    {
        WireGraphRig rig;
        init_wire_graph_rig(rig, init_image, init_outer, init_invocations, clusters);
        for (size_t g = 0; g < 2; ++g) {
            rig.inv_table[g].notify_reset_begin = init_image.invocation_notify_resets[g].begin;
            rig.inv_table[g].notify_reset_end = init_image.invocation_notify_resets[g].end;
        }
        ASSERT_GT(rig.wire->head_notify_slots_count, 0U);
        ASSERT_EQ(rig.inv_table[0].notify_reset_begin, rig.inv_table[0].notify_reset_end);
        ASSERT_LT(rig.inv_table[1].notify_reset_begin, rig.inv_table[1].notify_reset_end);
        ASSERT_TRUE(validate_calendar_assembly(rig.control, *rig.wire));
        Runtime runtime;
        runtime.set_worker_count(static_cast<int32_t>(rig.wire->worker_count));
        ASSERT_TRUE(validate_calendar_graph_header(&runtime, rig.control));
        ASSERT_TRUE(validate_calendar_invocations_and_order(rig.control, *rig.wire, rig.progress));
    }

    const uint32_t deferred_begin = init_image.invocation_notify_resets[1].begin;
    const uint32_t deferred_end = init_image.invocation_notify_resets[1].end;
    {
        WireGraphRig asm_rig;
        init_wire_graph_rig(asm_rig, init_image, init_outer, init_invocations, clusters);
        asm_rig.inv_table[0].notify_reset_begin = deferred_begin;
        asm_rig.inv_table[0].notify_reset_end = deferred_end;
        asm_rig.inv_table[1].notify_reset_begin = deferred_end;
        asm_rig.inv_table[1].notify_reset_end = deferred_end;
        EXPECT_FALSE(validate_calendar_assembly(asm_rig.control, *asm_rig.wire));
    }
    {
        WireGraphRig early;
        init_wire_graph_rig(early, init_image, init_outer, init_invocations, clusters);
        early.inv_table[0].notify_reset_begin = deferred_begin;
        early.inv_table[0].notify_reset_end = deferred_end;
        early.inv_table[1].notify_reset_begin = deferred_end;
        early.inv_table[1].notify_reset_end = deferred_end;
        Runtime runtime;
        runtime.set_worker_count(static_cast<int32_t>(early.wire->worker_count));
        EXPECT_TRUE(validate_calendar_graph_header(&runtime, early.control));
        EXPECT_FALSE(validate_calendar_invocations_and_order(early.control, *early.wire, early.progress));
    }
}

std::vector<std::byte> make_chain_graph_image_for_prepare(uint64_t graph_key, uint32_t task_count) {
    std::vector<std::byte> image(sizeof(Graph));
    std::vector<int32_t> fanin_offsets(task_count + 1, 0);
    std::vector<uint16_t> fanin_indices;
    std::vector<int32_t> fanout_offsets(task_count + 1, 0);
    std::vector<uint16_t> fanout_indices;
    for (uint32_t i = 0; i < task_count; ++i) {
        fanin_offsets[i] = static_cast<int32_t>(fanin_indices.size());
        if (i > 0) fanin_indices.push_back(static_cast<uint16_t>(i - 1));
        fanout_offsets[i] = static_cast<int32_t>(fanout_indices.size());
        if (i + 1 < task_count) fanout_indices.push_back(static_cast<uint16_t>(i + 1));
    }
    fanin_offsets[task_count] = static_cast<int32_t>(fanin_indices.size());
    fanout_offsets[task_count] = static_cast<int32_t>(fanout_indices.size());
    std::vector<uint16_t> roots{0};
    std::vector<uint64_t> sub_task_offsets(task_count, 0);
    std::vector<GraphSubTask> tasks(task_count);
    std::vector<simpler::hbg::TensorData> tensors;
    std::vector<uint64_t> scalars(task_count, 18);
    std::vector<GraphScalarInheritance> scalar_inheritance;
    for (uint32_t i = 0; i < task_count; ++i) {
        sub_task_offsets[i] = uint64_t{i} * 64;
        std::fill(std::begin(tasks[i].kernel_id), std::end(tasks[i].kernel_id), INVALID_KERNEL_ID);
        tasks[i].kernel_id[0] = 42;
        tasks[i].active_mask = LaneMask::aic();
        tasks[i].logical_block_num = 1;
        tasks[i].total_required_subtasks = 1;
        tasks[i].tensor_count = 1;
        tasks[i].tensor_offset = i;
        tasks[i].scalar_count = 1;
        tasks[i].scalar_offset = i;
        tasks[i].total_output_size = 64;
        tensors.push_back(make_test_tensor(0, TaskId::make_param(0)));
        scalar_inheritance.push_back(GraphScalarInheritance::self_value());
    }

    Graph recorded_graph{};
    recorded_graph.graph_key = graph_key;
    recorded_graph.required_heap = static_cast<int64_t>(task_count) * 64 + 128;
    recorded_graph.task_count = task_count;
    recorded_graph.edge_count = task_count > 0 ? task_count - 1 : 0;
    recorded_graph.root_count = 1;
    recorded_graph.boundary_tensor_count = 1;
    recorded_graph.boundary_scalar_count = 1;
    recorded_graph.tensor_arg_count = task_count;
    recorded_graph.scalar_arg_count = task_count;
    recorded_graph.off_fanin_offsets = append_section(image, fanin_offsets);
    recorded_graph.off_fanin_indices = append_section(image, fanin_indices);
    recorded_graph.off_fanout_offsets = append_section(image, fanout_offsets);
    recorded_graph.off_fanout_indices = append_section(image, fanout_indices);
    recorded_graph.off_root_indices = append_section(image, roots);
    recorded_graph.off_sub_task_offsets = append_section(image, sub_task_offsets);
    recorded_graph.off_sub_tasks = append_section(image, tasks);
    recorded_graph.off_tensors = append_section(image, tensors);
    recorded_graph.off_scalars = append_section(image, scalars);
    recorded_graph.off_scalar_inheritance = append_section(image, scalar_inheritance);
    size_t execution_storage_bytes = 0;
    graph_execution_storage_bytes(
        recorded_graph.task_count, recorded_graph.tensor_arg_count, recorded_graph.scalar_arg_count,
        recorded_graph.edge_count, &execution_storage_bytes
    );
    recorded_graph.execution_storage_bytes = static_cast<uint32_t>(execution_storage_bytes);
    recorded_graph.total_bytes = static_cast<uint32_t>(image.size());
    std::memcpy(image.data(), &recorded_graph, sizeof(recorded_graph));
    return image;
}

TEST(CalendarPhases, DeferredNotifyResetDrainsBeforeMaterializedPublication) {
    constexpr uint32_t clusters = 4;
    constexpr uint32_t kBodyTasks = 10;
    constexpr uint32_t kGraphs = 3;
    const std::vector<std::byte> recorded = make_chain_graph_image_for_prepare(0x9001, kBodyTasks);
    const TestGraphImageObject graph_object(recorded);
    const Graph *graph_hdr = graph_object.graph();
    ASSERT_NE(graph_hdr, nullptr);

    // Phase 0 = ordinary, Phase 1 = Graph 0, Phase 2 = Graph 1 (reuses Graph 0's deferred completion slot),
    // Phase 3 = Graph 2 (null-slot fault injection before publication).
    const std::vector<std::vector<int32_t>> outer_fanins{{}, {0}, {1}, {2}};
    auto outer = cube_tasks(outer_fanins);
    outer[0].may_defer = true;
    for (uint32_t g = 0; g < kGraphs; ++g)
        outer[g + 1].graph_invocation = static_cast<int32_t>(g);
    const std::vector<GraphInvocationInput> inv_inputs{{1, 0}, {2, 0}, {3, 0}};

    // Tasks 0,1 -> 2 (2-block consumer) create a per-Graph fused fanin slot.
    // Parallel deferred tasks 3,4 (consumed separately by 5,6) force Graph 0 to allocate a new deferred completion
    // slot that Graph 1 reuses with an accumulated target and distinct sticky defer bit.
    std::vector<BodyTaskShape> fused_shapes(kBodyTasks, BodyTaskShape{1, false, false, 1, 1});
    fused_shapes[2] = BodyTaskShape{1, false, false, 2, 2};
    fused_shapes[3].may_defer = true;
    fused_shapes[4].may_defer = true;
    const std::vector<int32_t> fused_offsets{0, 0, 0, 2, 3, 4, 5, 6, 8, 9, 10};
    const std::vector<int32_t> fused_fanins{0, 1, 2, 2, 3, 4, 5, 6, 7, 8};
    HostGraphTemplate fused_body;
    ASSERT_EQ(
        build_graph_template(
            fused_shapes.data(), kBodyTasks, fused_offsets.data(), fused_fanins.data(),
            static_cast<int32_t>(fused_fanins.size()), clusters * 3, &fused_body
        )
            .status,
        TemplateStatus::OK
    );
    const GraphPlanInput fused_graphs{&fused_body, 1, inv_inputs.data(), inv_inputs.size()};

    RangeCalendarImage image;
    build_test_range_image(outer, fused_graphs, clusters, &image);
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.notify_reset_flags, CALENDAR_NOTIFY_PHASE_PARTITION);
    ASSERT_GT(header.head_notify_slots_count, 0U);
    ASSERT_EQ(image.invocation_notify_resets.size(), kGraphs);
    const uint32_t g0_begin = image.invocation_notify_resets[0].begin;
    const uint32_t g0_end = image.invocation_notify_resets[0].end;
    const uint32_t g1_begin = image.invocation_notify_resets[1].begin;
    const uint32_t g1_end = image.invocation_notify_resets[1].end;
    const uint32_t g2_begin = image.invocation_notify_resets[2].begin;
    const uint32_t g2_end = image.invocation_notify_resets[2].end;
    ASSERT_LT(g0_begin, g0_end);
    ASSERT_LT(g1_begin, g1_end);
    ASSERT_LT(g2_begin, g2_end);
    ASSERT_EQ(g0_begin, header.head_notify_slots_count);
    ASSERT_EQ(g0_end, g1_begin);
    ASSERT_EQ(g1_end, g2_begin);
    ASSERT_EQ(g2_end, header.notify_slots_count - 1U);

    PercounterLayout layout{};
    ASSERT_TRUE(plan_layout(
        static_cast<uint32_t>(outer.size()), 16, &layout, clusters, 0,
        {kGraphs * kBodyTasks, kGraphs, sizeof(PercounterGraphTemplate)}, 0, 0, false, 0, header.boundary_count
    ));
    const uint64_t calendar_offset = (layout.total_size + 127ULL) & ~uint64_t{127};
    const uint64_t total_bytes = calendar_offset + header.execution_bytes;
    std::vector<uint8_t> raw_storage(total_bytes + 127, 0);
    void *aligned = raw_storage.data();
    size_t cap = raw_storage.size();
    ASSERT_NE(std::align(128, total_bytes, aligned, cap), nullptr);
    auto *raw_control = static_cast<uint8_t *>(aligned);

    struct alignas(32) AlignedNotifyWord {
        uint32_t value{0xdeadbeefU};
    };
    std::vector<AlignedNotifyWord> notify_words(header.notify_slots_count);
    std::vector<uint64_t> notifications(header.notify_slots_count);
    for (uint32_t i = 0; i < header.notify_slots_count; ++i)
        notifications[i] = reinterpret_cast<uint64_t>(&notify_words[i].value);

    std::array<uint64_t, 48> callables{};
    callables.fill(0x2000);
    struct TestGraphStorageBlock {
        std::array<ChipTaskStorage, kGraphs + 1> graph_storage{};
        std::array<simpler::hbg::Tensor, kGraphs> boundary_tensors{};
        std::array<uint64_t, kGraphs> boundary_scalars{};
    };
    auto storage_block = std::make_unique<TestGraphStorageBlock>();
    auto &graph_storage = storage_block->graph_storage;
    std::vector<std::unique_ptr<OuterHeap>> heaps;
    heaps.reserve(kGraphs);
    for (size_t g = 0; g < kGraphs; ++g) {
        heaps.push_back(std::make_unique<OuterHeap>(recorded, 0, GraphArgumentStorage::KERNEL_ARGUMENTS));
        storage_block->boundary_tensors[g] = make_test_boundary(0x1000);
        storage_block->boundary_scalars[g] = 17;
        auto &outer_entry = graph_storage[inv_inputs[g].shell_task_id];
        outer_entry.task.packed_buffer_base = heaps[g]->base();
        outer_entry.task.packed_buffer_end = heaps[g]->execution();
        outer_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(heaps[g]->execution());
        outer_entry.task.graph_execution_bytes =
            static_cast<uint64_t>(heaps[g]->end() - static_cast<uint8_t *>(heaps[g]->execution()));
        outer_entry.slot.task_kind = TaskKind::GRAPH;
        outer_entry.slot.to_descriptor().graph_image_offset = TestGraphImageObject::image_offset();
        outer_entry.payload.bind_regions(
            &storage_block->boundary_tensors[g], &storage_block->boundary_scalars[g], nullptr
        );
        outer_entry.payload.tensor_count = 1;
        outer_entry.payload.scalar_count = 1;
    }

    auto *control = reinterpret_cast<PercounterControl *>(raw_control + layout.control_offset);
    control->task_count = outer.size() + kGraphs * kBodyTasks;
    control->table_task_count = outer.size();
    control->graph_invocation_count = kGraphs;
    control->graph_invocations_offset = layout.graph_invocations_offset;
    control->graph_prepare_offset = layout.graph_prepare_offset;
    control->calendar_offset = calendar_offset;
    control->image_bytes = total_bytes;
    control->graph_storage_address = reinterpret_cast<uint64_t>(graph_storage.data());
    control->graph_storage_count = static_cast<uint32_t>(graph_storage.size());
    control->callable_addresses_address = reinterpret_cast<uint64_t>(callables.data());
    control->callable_addresses_count = static_cast<uint32_t>(callables.size());
    auto *tmpl = reinterpret_cast<PercounterGraphTemplate *>(raw_control + layout.graph_templates_offset);
    tmpl[0].task_count = kBodyTasks;
    auto *inv_table = reinterpret_cast<PercounterGraphInvocation *>(raw_control + layout.graph_invocations_offset);
    for (uint32_t g = 0; g < kGraphs; ++g) {
        inv_table[g].template_offset = layout.graph_templates_offset;
        inv_table[g].shell_task_id = inv_inputs[g].shell_task_id;
        inv_table[g].body_base = outer.size() + g * kBodyTasks;
        inv_table[g].task_count = kBodyTasks;
    }
    auto *counters = reinterpret_cast<PercounterCounter *>(raw_control + layout.counters_offset);
    for (size_t id = 0; id < outer.size(); ++id) {
        counters[id].arguments_address = 0x8000 + id * 8;
        counters[id].function_addresses[0] = 0x2000;
    }

    RangeCalendarImage bound_image = image;
    ASSERT_TRUE(bind_range_calendar(bound_image, layout, raw_control, notifications));
    std::memcpy(raw_control + calendar_offset, bound_image.bytes.data(), header.source_bytes);
    auto &wire = *reinterpret_cast<CalendarRangeHeader *>(raw_control + calendar_offset);
    auto &progress = *reinterpret_cast<PercounterGraphPrepare *>(raw_control + layout.graph_prepare_offset);

    // Locate the deferred completion slot first introduced by Graph 0 and reused by Graph 1.
    const uint32_t g0_base = static_cast<uint32_t>(outer.size());
    const uint32_t g1_base = g0_base + kBodyTasks;
    uint32_t g0_owner = UINT32_MAX;
    uint32_t reused_orig_slot = UINT32_MAX;
    uint32_t reused_remapped_slot = UINT32_MAX;
    for (uint32_t task = g0_base; task < g0_base + kBodyTasks; ++task) {
        const uint32_t orig_slot = image.completion.tasks[task].slot;
        if (orig_slot == UINT32_MAX || counters[task].calendar_defer_bit == 0) continue;
        const uint32_t mapped = image.completion_slot_remap[orig_slot];
        if (mapped >= g0_begin && mapped < g0_end) {
            g0_owner = task;
            reused_orig_slot = orig_slot;
            reused_remapped_slot = mapped;
            break;
        }
    }
    ASSERT_NE(g0_owner, UINT32_MAX);
    uint32_t g1_reuser = UINT32_MAX;
    for (uint32_t task = g1_base; task < g1_base + kBodyTasks; ++task) {
        if (image.completion.tasks[task].slot == reused_orig_slot && counters[task].calendar_defer_bit != 0) {
            g1_reuser = task;
            break;
        }
    }
    ASSERT_NE(g1_reuser, UINT32_MAX);
    EXPECT_EQ(counters[g1_reuser].completion_notify_address, counters[g0_owner].completion_notify_address);
    EXPECT_EQ(
        counters[g0_owner].completion_notify_address,
        reinterpret_cast<uint64_t>(&notify_words[reused_remapped_slot].value)
    );
    EXPECT_GT(counters[g1_reuser].completion_notify_target, counters[g0_owner].completion_notify_target);
    EXPECT_NE(counters[g1_reuser].calendar_defer_bit, counters[g0_owner].calendar_defer_bit);

    // Negative bind_range_calendar checks: Graph calendars reject missing remap tables or missing
    // graph invocation table layout before mutating any output buffer.
    {
        RangeCalendarImage broken = image;
        broken.completion_slot_remap.clear();
        broken.fanin_slot_remap.clear();
        std::vector<uint64_t> dummy_slots(header.notify_slots_count);
        for (uint32_t i = 0; i < header.notify_slots_count; ++i)
            dummy_slots[i] = 0x1000 + uint64_t{i} * 32;
        std::vector<uint8_t> dummy_host(layout.total_size, 0);
        const std::vector<std::byte> before_bytes = broken.bytes;
        EXPECT_FALSE(bind_range_calendar(broken, layout, dummy_host.data(), dummy_slots));
        EXPECT_EQ(broken.bytes, before_bytes);

        RangeCalendarImage missing_layout_img = image;
        PercounterLayout zero_graph_layout = layout;
        zero_graph_layout.graph_invocation_count = 0;
        std::vector<uint8_t> zero_host(layout.total_size, 0);
        EXPECT_FALSE(bind_range_calendar(missing_layout_img, zero_graph_layout, zero_host.data(), dummy_slots));
        EXPECT_EQ(missing_layout_img.bytes, before_bytes);
        EXPECT_EQ(zero_host, std::vector<uint8_t>(layout.total_size, 0));

        PercounterLayout zero_offset_layout = layout;
        zero_offset_layout.graph_invocations_offset = 0;
        EXPECT_FALSE(bind_range_calendar(missing_layout_img, zero_offset_layout, zero_host.data(), dummy_slots));
        EXPECT_EQ(missing_layout_img.bytes, before_bytes);
        EXPECT_EQ(zero_host, std::vector<uint8_t>(layout.total_size, 0));
    }

    Runtime runtime;
    runtime.dev.worker_count = static_cast<int32_t>(header.worker_count);
    runtime.publish_graph_section(
        GraphSectionSource::HostSnapshot, reinterpret_cast<uint64_t>(graph_object.view().section),
        graph_object.view().bytes
    );

    ASSERT_TRUE(validate_calendar_graph_header(&runtime, control));
    for (int32_t t = 0; t < 4; ++t)
        ASSERT_TRUE(prepare_calendar_graph_bootstrap_partition(control, t, 4));

    // After HEAD bootstrap, HEAD + progress_notify are 0, while Graph 0..2 slots stay 0xdeadbeef.
    for (uint32_t i = 0; i < header.head_notify_slots_count; ++i)
        EXPECT_EQ(notify_words[i].value, 0U);
    for (uint32_t i = g0_begin; i < g2_end; ++i)
        EXPECT_EQ(notify_words[i].value, 0xdeadbeefU);
    EXPECT_EQ(notify_words[header.notify_slots_count - 1U].value, 0U);

    // A call may only assemble lane rows. Stop when one owner completes its invocation or preparation fails.
    const auto prepare_one = [&](int32_t thread) {
        uint64_t tasks = 0;
        while (calendar_graph_prepare_step(&runtime, control, thread, &tasks) && tasks == 0) {}
        return tasks;
    };
    const auto execution = [&](uint32_t rank) {
        return graph_execution_from_outer_slot(graph_storage[inv_inputs[rank].shell_task_id].slot);
    };

    ASSERT_EQ(prepare_one(0), kBodyTasks);
    ASSERT_FALSE(calendar_prepare_failed(progress));
    ASSERT_NE(execution(0), nullptr);
    EXPECT_EQ(inv_table[0].prep_state, PERCOUNTER_GRAPH_PREP_MATERIALIZED);
    EXPECT_EQ(graph_execution_phase(*execution(0)), GraphExecutionPhase::MATERIALIZED);
    EXPECT_EQ(progress.published_step, 1U);
    for (uint32_t i = g0_begin; i < g0_end; ++i)
        EXPECT_EQ(notify_words[i].value, 0U);
    for (uint32_t i = g1_begin; i < g2_end; ++i)
        EXPECT_EQ(notify_words[i].value, 0xdeadbeefU);

    // Graph 1 inherits the accumulated count and sticky defer bit from Graph 0.
    const uint32_t g0_accumulated = counters[g0_owner].calendar_defer_bit | counters[g0_owner].completion_notify_target;
    ASSERT_NE(g0_accumulated, 0U);
    notify_words[reused_remapped_slot].value = g0_accumulated;
    ASSERT_EQ(prepare_one(1), kBodyTasks);
    ASSERT_FALSE(calendar_prepare_failed(progress));
    ASSERT_NE(execution(1), nullptr);
    EXPECT_EQ(inv_table[1].prep_state, PERCOUNTER_GRAPH_PREP_MATERIALIZED);
    EXPECT_EQ(graph_execution_phase(*execution(1)), GraphExecutionPhase::MATERIALIZED);
    EXPECT_EQ(progress.published_step, 2U);
    for (uint32_t i = g1_begin; i < g1_end; ++i)
        EXPECT_EQ(notify_words[i].value, 0U);
    EXPECT_EQ(notify_words[reused_remapped_slot].value, g0_accumulated);
    for (uint32_t i = g2_begin; i < g2_end; ++i)
        EXPECT_EQ(notify_words[i].value, 0xdeadbeefU);

    // An invalid reset address must not publish the failed instance or advance the ready prefix.
    auto *wire_slots = reinterpret_cast<uint64_t *>(raw_control + calendar_offset + wire.notify_slots_offset);
    wire_slots[g2_begin] = 0;
    EXPECT_EQ(prepare_one(0), 0U);
    ASSERT_NE(execution(2), nullptr);
    EXPECT_TRUE(calendar_prepare_failed(progress));
    EXPECT_EQ(progress.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(progress.error_invocation, 3U);
    EXPECT_EQ(graph_execution_phase(*execution(2)), GraphExecutionPhase::SUBMITTED);
    EXPECT_EQ(inv_table[2].prep_state, PERCOUNTER_GRAPH_PREP_PENDING);
    EXPECT_EQ(progress.published_step, 2U);
}

}  // namespace
}  // namespace simpler::percounter

int32_t platform_aicpu_affinity_thread_idx() { return -1; }
PlatformEntryArgs get_platform_entry_args(int32_t) { return {}; }
bool bind_calendar_args_dump_child(void *, uint64_t, const ChipTaskStorage &, const void *, uint64_t) { return false; }
