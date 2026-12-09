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
#include <cstdint>
#include <cstring>
#include <vector>

#include "../../../common/host_build_graph/hbg_graph_image_test_support.h"
#include "host/calendar_cache.h"
#include "host/calendar_event_score.h"
#include "host/calendar_image.h"
#include "host/calendar_protocol_score.h"
#include "host/graph_template.h"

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
        EXPECT_EQ(row.flags & CALENDAR_EXEC_PACED_WAIT, 0U);
        const auto dispatch =
            image.load<CalendarDispatch>(range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers));
        const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
        EXPECT_EQ(extra.timing_slot, tasks[extra.task_id].timing_slot);
    }
}

TEST(CalendarPhases, OnlyOrdinaryCallsUseThePlainRange) {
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
        EXPECT_EQ(header.range_offset % CALENDAR_PREFETCH_LINE_BYTES, 0U);
        const auto range = image.load<CalendarRange>(header.range_offset);
        const uint32_t expected_plain = kind == 0 ? CALENDAR_RANGE_PLAIN_CALLS : 0U;
        EXPECT_EQ(range.flags & CALENDAR_RANGE_PLAIN_CALLS, expected_plain);
    }
}

TEST(CalendarPhases, DsparkPlacementPreservesDependencies) {
    HostGraphTemplate body;
    const BodyTaskShape shape{1, false, false, 1, 1};
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
    std::vector<GraphInvocationInput> invocations{{100, 0}, {239, 0}};
    for (int64_t shell = 300; shell < 389; ++shell)
        invocations.push_back({shell, 0});
    const GraphPlanInput graphs{&body, 1, invocations.data(), invocations.size()};
    std::vector<std::vector<int32_t>> fanins(518);
    fanins[93] = {65};
    fanins[94] = {65, 92};
    fanins[95] = {93, 94};
    fanins[100] = {65};
    fanins[224] = {65, 223};
    fanins[228] = {227};
    fanins[229] = {227};
    fanins[230] = {228, 229};
    fanins[239] = {227};
    fanins[388] = {95, 224, 230};
    auto outer = cube_tasks(fanins);
    for (auto &task : outer)
        task.inline_completed = true;
    for (uint32_t id : {65U, 93U, 95U, 224U, 228U, 230U}) {
        outer[id].inline_completed = false;
        outer[id].active_mask = 2;
        outer[id].core_type_index = 1;
    }
    for (uint32_t id : {94U, 227U, 229U})
        outer[id].inline_completed = false;
    for (size_t i = 0; i < invocations.size(); ++i) {
        auto &shell = outer[invocations[i].shell_task_id];
        shell.inline_completed = false;
        shell.graph_invocation = static_cast<int32_t>(i);
    }

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_GE(phases.size(), 3U);
    EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{65, 93, 94, 95, 224}));
    ASSERT_EQ(phases[0].fanins.size(), 5U);
    EXPECT_EQ(phases[0].fanins[3], (std::vector<int32_t>{1, 2}));
    EXPECT_EQ(phases[0].fanins[4], (std::vector<int32_t>{0}));
    EXPECT_EQ(phases[2].task_ids, (std::vector<uint32_t>{227, 228, 229, 230}));
    ASSERT_EQ(phases[2].fanins.size(), 4U);
    EXPECT_EQ(phases[2].fanins[3], (std::vector<int32_t>{1, 2}));

    outer[92].inline_completed = false;
    outer[223].inline_completed = false;
    outer[228].may_defer = true;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    EXPECT_EQ(phases[0].task_ids, (std::vector<uint32_t>{65, 93}));
    EXPECT_EQ(phases[2].task_ids, (std::vector<uint32_t>{227, 229}));
    ASSERT_GE(phases.size(), 2U);
    EXPECT_EQ(phases[phases.size() - 2].task_ids, (std::vector<uint32_t>{92, 94, 95, 223, 224, 228, 230}));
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
            EXPECT_EQ(row.mix_delta, 0U) << extra.task_id;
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
        ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, slots));

        for (uint32_t worker = 0; worker < clusters; ++worker) {
            const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
            ASSERT_EQ(range.row_count, 2U);
            const auto producer = image.load<CalendarExecutionRow>(range.rows_offset);
            EXPECT_NE(producer.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
            const auto consumer = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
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

        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.barrier_count, 1U);
        EXPECT_TRUE(image.barrier_only_completion[0]);
        EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);
        for (uint32_t worker = 0; worker < clusters; ++worker) {
            const auto range = image.load<CalendarRange>(header.range_offset + worker * sizeof(CalendarRange));
            ASSERT_EQ(range.row_count, 3U);
            for (uint32_t row = 1; row < range.row_count; ++row) {
                const auto consumer =
                    image.load<CalendarExecutionRow>(range.rows_offset + row * sizeof(CalendarExecutionRow));
                EXPECT_EQ(consumer.wait_count, 0U);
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
            if (task == 1 || task == 3 || task == 4) EXPECT_EQ(row.mix_delta, 0U);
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
    const auto expect_rejected = [&](const char *name, auto member) {
        SCOPED_TRACE(name);
        auto malformed = std::make_shared<CalendarPlan>(*plan);
        (malformed->waits.*member).clear();
        RangeCalendarImage rejected;
        EXPECT_FALSE(build_range_calendar({{&phase, malformed, false}}, {}, tasks.size(), 1, &rejected));
        EXPECT_FALSE(evaluate_calendar_events(phase.tasks, 1, *malformed, {}, {}, &cycles));
    };
    expect_rejected("row_waits", &CalendarWaitPlan::row_waits);
    expect_rejected("row_assignments", &CalendarWaitPlan::row_assignments);
    expect_rejected("row_input_owners", &CalendarWaitPlan::row_input_owners);
    expect_rejected("task_fanins", &CalendarWaitPlan::task_fanins);
    expect_rejected("summarized_fanins", &CalendarWaitPlan::summarized_fanins);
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
    EXPECT_FALSE(range_calendar_detail::emit_template(image, phase, plan, nullptr, 1, false, result));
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
    ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, slots));

    const auto bound_waits = [](const RangeCalendarImage &bound, uint32_t task) {
        const auto header = bound.load<CalendarRangeHeader>(0);
        const auto range = bound.load<CalendarRange>(header.range_offset);
        const auto dispatch = bound.load<CalendarDispatch>(bound.dispatches[task].offset);
        return range.binding_offset + dispatch.waits_offset;
    };
    for (uint32_t id = 1; id <= 2; ++id) {
        const uint32_t offset = (id - 1) * sizeof(CalendarWait);
        const auto wait = image.load<CalendarWait>(bound_waits(image, 3) + offset);
        EXPECT_EQ(wait.read_cmd, tables.counters[id].completion_notify_address | CALENDAR_WAIT_NOTIFY);
        EXPECT_EQ(wait.target, tables.counters[id].completion_notify_target);
        EXPECT_EQ(wait.read_cmd & CALENDAR_WAIT_TAG_MASK, CALENDAR_WAIT_NOTIFY);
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
        ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, {0x1000, 0x1020}));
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
    tables.counters[2].prefetch = calendar_argument_prefetch(3, 6, 8192);
    ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, slots));
    const auto range = image.load<CalendarRange>(header.range_offset);
    for (const uint32_t consumer : {2U, 3U}) {
        ASSERT_EQ(image.dispatches[consumer].global_task, consumer);
        const auto dispatch_offset = image.dispatches[consumer].offset;
        EXPECT_EQ(dispatch_offset % CALENDAR_PREFETCH_LINE_BYTES, 0U);
        const auto dispatch = image.load<CalendarDispatch>(dispatch_offset);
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
    EXPECT_EQ(image.phase_ends[0].task, 3U);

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
    ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, notifications));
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

        for (const uint32_t helpers : {producers, 2U}) {
            SCOPED_TRACE(testing::Message() << "producers=" << producers << ", helpers=" << helpers);
            auto tasks = cube_tasks(fanins);
            tasks[1].may_defer = true;
            tasks[consumer].block_num = helpers;
            std::vector<CalendarPhase> phases;
            ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
            auto plan = std::make_shared<CalendarPlan>();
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
                EXPECT_TRUE(image.fused_fanins.empty());
                EXPECT_EQ(image.fanin_slot_count, 1U);
                continue;
            }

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
            ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, notifications));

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

    // Each lane's second block keeps the existing same-lane observation.
    // A second phase can reuse immutable rows, but never the first phase's token.
    CalendarPhase later;
    later.tasks = phases[0].tasks;
    later.fanins = phases[0].fanins;
    calendar_phase_detail::bind_fanins(later);
    later.task_ids = {2, 3};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}, {&later, plan, false}}, {}, 4, 1, &image));
    ASSERT_TRUE(image.uses_cluster_input_share);
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto aiv_range = [&](uint32_t worker, uint32_t phase) {
        const auto index = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        return image.load<CalendarRange>(header.range_offset + (index + phase) * sizeof(CalendarRange));
    };
    const auto aiv_row = [&](uint32_t worker, uint32_t row) {
        const auto range = aiv_range(worker, 0);
        EXPECT_EQ(range.row_count, 2U);
        return image.load<CalendarExecutionRow>(range.rows_offset + row * sizeof(CalendarExecutionRow));
    };
    const auto owner = aiv_row(1, 0);
    const auto follower = aiv_row(2, 0);
    EXPECT_NE(owner.flags & CALENDAR_EXEC_INPUT_OWNER, 0);
    EXPECT_NE(follower.flags & CALENDAR_EXEC_INPUT_FOLLOWER, 0);
    EXPECT_EQ(owner.wait_count, 1);
    EXPECT_EQ(follower.wait_count, 0);
    EXPECT_EQ(owner.mix_delta, 0U);
    EXPECT_EQ(follower.mix_delta, 1U);
    for (uint32_t worker : {1, 2}) {
        EXPECT_EQ(aiv_row(worker, 1).wait_count, 0);
        EXPECT_EQ(aiv_row(worker, 1).flags & (CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER), 0);
        EXPECT_EQ(aiv_range(worker, 1).rows_offset, aiv_range(worker, 0).rows_offset);
        EXPECT_EQ(aiv_range(worker, 1).entry_wait_count, 1U);
        EXPECT_GT(aiv_range(worker, 1).sequence_base, aiv_range(worker, 0).sequence_base + follower.mix_delta);
    }
    PercounterLayout layout;
    ASSERT_TRUE(plan_layout(4, 8, &layout, 1, 0, {}, 0, 0, image.uses_cluster_input_share));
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
    ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, notifications));

    const std::array producer_ids{phases[0].task_ids[0], later.task_ids[0]};
    for (uint32_t phase = 0; phase < producer_ids.size(); ++phase) {
        SCOPED_TRACE(phase);
        const uint32_t binding_offset = aiv_range(2, phase).binding_offset;
        const auto dispatch =
            image.load<CalendarDispatch>(binding_offset + calendar_dispatch_offset(follower.dispatch_and_barriers));
        ASSERT_NE(dispatch.waits_offset, 0U);
        const auto wait = image.load<CalendarWait>(binding_offset + dispatch.waits_offset);
        const uint32_t producer_id = producer_ids[phase];
        const auto &producer = tables.counters[producer_id];
        ASSERT_NE(producer.completion_notify_address, 0U);
        ASSERT_NE(producer.calendar_defer_bit, 0U);
        EXPECT_EQ(wait.read_cmd, producer.completion_notify_address | CALENDAR_WAIT_DEFER);
        EXPECT_EQ(wait.target & CALENDAR_COUNT_MASK, producer.completion_notify_target);
        EXPECT_EQ(static_cast<uint8_t>(wait.target >> 24), __builtin_ctz(producer.calendar_defer_bit));
        EXPECT_EQ(wait.target >> 32, producer_id);
    }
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

TEST(CalendarEvents, CanReplayAFullMixUsingMeasuredCohortTiming) {
    constexpr uint32_t clusters = 2;
    const std::vector<std::vector<int32_t>> fanins(3);
    auto tasks = cube_tasks(fanins);
    tasks[1].active_mask = 7;
    tasks[1].is_mix = true;
    tasks[1].sync_start = true;
    tasks[1].subtask_count = 3;
    tasks[1].block_num = clusters;
    const std::vector<CalendarRowCost> work{{20}, {1}, {1}, {1}, {1}, {1}, {1}, {5}};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    const auto &phase = phases.front();
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(phase.tasks, clusters, work, &shape));
    calendar_detail::PlacementState state;
    state.workers.resize(clusters * PLATFORM_CORES_PER_BLOCKDIM);
    state.free_at.resize(state.workers.size());
    const auto append = [&](uint32_t task, uint32_t block, uint32_t cluster) {
        calendar_detail::append_block(
            &state, clusters, phase.tasks[task], shape.tasks[task], task, block,
            {cluster, phase.tasks[task].active_mask, 0}, 0, work
        );
    };
    append(0, 0, 0);
    append(1, 0, 0);
    append(1, 1, 1);
    append(2, 0, 1);
    CalendarPlan plan;
    ASSERT_TRUE(calendar_detail::pack(state, phase.tasks, shape.row_count, &plan));
    const std::vector<bool> cohort{false, true, false};
    uint64_t local = 0, collective = 0;
    ASSERT_TRUE(evaluate_calendar_protocol(phase, clusters, plan, work, {}, &local, false, nullptr, true));
    ASSERT_TRUE(
        evaluate_calendar_protocol(phase, clusters, plan, work, {}, &collective, false, nullptr, true, &cohort)
    );
    EXPECT_EQ(local, 21U);
    EXPECT_EQ(collective, 26U);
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
    EXPECT_EQ(phase.tasks[2].active_mask, 2U);
    ASSERT_EQ(phase.tasks[1].fanin_count, 1);
    EXPECT_EQ(phase.tasks[1].fanin_ids[0], 0);
    ASSERT_EQ(phase.tasks[2].fanin_count, 1);
    EXPECT_EQ(phase.tasks[2].fanin_ids[0], 1);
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

TEST(CalendarPhases, PredicatedGraphChildRequiresOneBlockOnOneLane) {
    HostGraphTemplate body;
    const int32_t offsets[] = {0, 0};
    const BodyTaskShape single{1, false, true, 1, 1};
    EXPECT_EQ(build_graph_template(&single, 1, offsets, nullptr, 0, 6, &body).status, TemplateStatus::OK);
    const BodyTaskShape cooperative[] = {{3, false, true, 1, 2}, {1, false, true, 2, 2}};
    for (const auto &shape : cooperative) {
        const auto result = build_graph_template(&shape, 1, offsets, nullptr, 0, 6, &body);
        EXPECT_EQ(result.status, TemplateStatus::UNSUPPORTED);
        EXPECT_EQ(result.body_index, 0);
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
    ASSERT_EQ(
        graph_execution_materialize_slice(*execution->outer_slot, *execution, heap.image(), 2),
        GraphMaterializeResult::MATERIALIZED
    );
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

TEST(CalendarPhases, SharedDefinitionKeepsInvocationArgumentsAndStatePrivate) {
    const auto image = make_test_graph_image(0x1234, 0, 1, TestRoot::PREDICATED);
    const TestGraphImageObject object(image);
    const TestGraphImageObject peer_object(image);
    GraphImageValue decoded{};
    ASSERT_TRUE(graph_image_decode_framed(object.view(), object.image_offset(), &decoded));
    HostGraphTemplate body;
    ASSERT_EQ(read_graph_template(object.view(), decoded, 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}};
    const GraphPlanInput graph{&body, 1, invocations, 2};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].graph_invocation = 0;
    tasks[1].graph_invocation = 1;
    PercounterLayout layout{};
    ASSERT_TRUE(plan_layout(2, 2, &layout, 1, 0, {4, 2, sizeof(PercounterGraphTemplate), body.definition_bytes()}));
    struct alignas(128) TableLine {
        std::byte bytes[128];
    };
    std::vector<TableLine> tables((layout.upload_size + sizeof(TableLine) - 1) / sizeof(TableLine));
    ASSERT_TRUE(build_tables(tasks, layout, tables.data(), {}, graph));
    const auto *entries = region_at<PercounterGraphInvocation>(tables.data(), layout.graph_invocations_offset);
    EXPECT_EQ(entries[0].template_offset, entries[1].template_offset);
    EXPECT_NE(entries[0].body_base, entries[1].body_base);
    const auto *tmpl = region_at<PercounterGraphTemplate>(tables.data(), entries[0].template_offset);
    ASSERT_EQ(tmpl->definition_offset, layout.graph_definitions_offset);
    const auto *definition = region_at<GraphExecutionDefinition>(tables.data(), tmpl->definition_offset);
    const auto *rows = reinterpret_cast<const int32_t *>(definition + 1);
    const auto *indices = reinterpret_cast<const uint16_t *>(rows + 3);
    EXPECT_EQ(rows[2], 1);
    EXPECT_EQ(indices[0], 0);

    OuterHeap first(image, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
    OuterHeap second(image, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
    auto *a = first.prepare_shell(object, 0x2000, 17);
    auto *b = second.prepare_shell(peer_object, 0x3000, 93);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    // The image offset and workspace bounds still apply to each invocation.
    auto &desc = b->to_descriptor();
    ++desc.graph_image_offset;
    EXPECT_EQ(graph_execution_localize_definition(*b, *definition, rows, indices), nullptr);
    --desc.graph_image_offset;
    --desc.graph_execution_bytes;
    EXPECT_EQ(graph_execution_localize_definition(*b, *definition, rows, indices), nullptr);
    ++desc.graph_execution_bytes;
    auto *exec_a = graph_execution_localize_definition(*a, *definition, rows, indices);
    auto *exec_b = graph_execution_localize_definition(*b, *definition, rows, indices);
    ASSERT_NE(exec_a, nullptr);
    ASSERT_NE(exec_b, nullptr);
    EXPECT_EQ(exec_a->fanin_offsets, exec_b->fanin_offsets);
    EXPECT_EQ(exec_a->fanin_indices, exec_b->fanin_indices);
    EXPECT_NE(exec_a->task_states, exec_b->task_states);
    ASSERT_TRUE(graph_execution_materialize_range(*a, *exec_a, first.image(), 1, 1, &definition->image));
    ASSERT_TRUE(graph_execution_materialize_range(*b, *exec_b, second.image(), 0, 2, &definition->image));
    ASSERT_TRUE(graph_execution_materialize_range(*a, *exec_a, first.image(), 0, 1, &definition->image));
    EXPECT_EQ(graph_execution_phase(*exec_a), GraphExecutionPhase::MATERIALIZED);
    EXPECT_EQ(graph_execution_phase(*exec_b), GraphExecutionPhase::MATERIALIZED);
    EXPECT_NE(exec_a->kernel_arguments(0), exec_b->kernel_arguments(0));
    EXPECT_EQ(exec_a->kernel_arguments(0)[1], 17U);
    EXPECT_EQ(exec_b->kernel_arguments(0)[1], 93U);
    EXPECT_EQ(exec_a->task_at(0).payload.tensor_data()[0].buffer.addr, 0x2000U);
    EXPECT_EQ(exec_b->task_at(0).payload.tensor_data()[0].buffer.addr, 0x3000U);
    EXPECT_EQ(exec_a->task_at(0).payload.predicate.addr, 0x2000U);
    EXPECT_EQ(exec_b->task_at(0).payload.predicate.addr, 0x3000U);
    EXPECT_EQ(exec_a->task_at(1).payload.tensor_data()[0].buffer.addr, reinterpret_cast<uint64_t>(first.base() + 16));
    EXPECT_EQ(exec_b->task_at(1).payload.tensor_data()[0].buffer.addr, reinterpret_cast<uint64_t>(second.base() + 16));
}

void expect_bound_graph_sink_commands(
    RangeCalendarImage &image, int32_t shell, std::initializer_list<uint32_t> sinks, bool shares_counter
) {
    struct Tables {
        PercounterControl control{};
        std::array<PercounterCounter, 4> counters{};
        PercounterGraphInvocation invocation{};
    } tables;
    ASSERT_LE(image.completion.tasks.size(), tables.counters.size());
    tables.invocation.shell_task_id = shell;
    PercounterLayout layout{};
    layout.task_count = static_cast<uint32_t>(image.completion.tasks.size());
    layout.counters_offset = offsetof(Tables, counters);
    layout.graph_invocations_offset = offsetof(Tables, invocation);
    layout.graph_invocation_count = 1;
    std::vector<uint64_t> slots(image.load<CalendarRangeHeader>(0).notify_slots_count);
    for (size_t i = 0; i < slots.size(); ++i)
        slots[i] = 0x1000 + i * 32;
    ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, slots));
    const auto shell_command = a5_soc_sram_add_address(tables.counters[shell].completion_notify_address);
    ASSERT_NE(shell_command, 0U);
    for (uint32_t sink : sinks) {
        bool found = false;
        for (const auto &patch : image.extras) {
            if (patch.global_task != sink || patch.shell != shell) continue;
            found = true;
            EXPECT_EQ(
                image.load<CalendarExecutionExtra>(patch.offset).shell_add_cmd, shares_counter ? 0U : shell_command
            );
        }
        EXPECT_TRUE(found) << "Missing bound command for Graph sink " << sink;
    }
}

TEST(CalendarPhases, MixFollowersKeepTheirGraphWatermarkAndUseTheCubePhaseGate) {
    HostGraphTemplate body;
    BodyTaskShape shape{7, false, false, 1, 3};
    const int32_t offsets[]{0, 0};

    const GraphInvocationInput invocation{1, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    outer[1].graph_invocation = 0;
    outer[2].active_mask = 7;
    outer[2].is_mix = true;
    outer[2].subtask_count = 3;
    for (bool predicate : {false, true}) {
        shape.may_defer = predicate;
        ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
        outer[2].has_predicate = predicate;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
        ASSERT_EQ(phases.size(), 3U);
        std::vector<RangeCalendarInput> inputs;
        for (auto &phase : phases) {
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, plan.get()));
            inputs.push_back({&phase, std::move(plan), false});
        }
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar(inputs, graphs, outer.size(), 1, &image));
        using Kind = RangeCalendarImage::WaitKind;
        const auto header = image.load<CalendarRangeHeader>(0);
        const auto range = [&](uint32_t index) {
            return image.load<CalendarRange>(header.range_offset + index * sizeof(CalendarRange));
        };
        for (uint32_t worker = 0; worker < 3; ++worker) {
            SCOPED_TRACE(worker);
            const auto begin = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
            const auto end = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
            ASSERT_EQ(end - begin, worker == 0 ? 3U : 2U);
            const auto graph_range = range(begin + (worker == 0 ? 1 : 0));
            const auto exit_range = range(end - 1);
            EXPECT_EQ(graph_range.graph_shell_id, 1U);
            EXPECT_EQ(graph_range.entry_wait_count, worker == 0 ? 2U : 1U);
            EXPECT_EQ(exit_range.entry_wait_count, (worker == 0 || predicate) ? 1U : 0U);
            const auto has_wait = [&](uint32_t offset, Kind kind, uint32_t index, uint64_t target) {
                return std::any_of(image.waits.begin(), image.waits.end(), [&](const auto &wait) {
                    return wait.offset == offset && wait.kind == kind && wait.index == index && wait.target == target;
                });
            };
            if (worker == 0) EXPECT_TRUE(has_wait(graph_range.entry_wait_offset, Kind::PHASE_END, 0, 0));
            EXPECT_TRUE(has_wait(
                graph_range.entry_wait_offset + (worker == 0 ? sizeof(CalendarWait) : 0), Kind::MATERIALIZED, 1, 1
            ));
            if (exit_range.entry_wait_count != 0)
                EXPECT_TRUE(has_wait(exit_range.entry_wait_offset, Kind::PHASE_END, 1, 0));
        }
        const auto &shell = image.completion.tasks[1];
        const auto &sink = image.completion.tasks[outer.size()];
        EXPECT_EQ(shell.slot, sink.slot);
        EXPECT_EQ(shell.target, sink.target);
        EXPECT_EQ(shell.defer_bit, 0U);
        EXPECT_EQ(sink.defer_bit != 0, shape.may_defer);
        expect_bound_graph_sink_commands(image, 1, {static_cast<uint32_t>(outer.size())}, true);
    }
}

TEST(CalendarPhases, VectorKeepsItsGraphGateWhenCubeStartsWithAnotherTask) {
    HostGraphTemplate body;
    const BodyTaskShape shape{1, false, false, 1, 1};
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    outer.front().graph_invocation = 0;
    outer.back().active_mask = 7;
    outer.back().is_mix = true;
    outer.back().subtask_count = 3;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    std::vector<RangeCalendarInput> inputs;
    for (auto &phase : phases) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, plan.get()));
        inputs.push_back({&phase, std::move(plan), false});
    }
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, graphs, outer.size(), 1, &image));
    const auto direct = std::count_if(image.waits.begin(), image.waits.end(), [](const auto &wait) {
        return wait.kind == RangeCalendarImage::WaitKind::PHASE_END && wait.index == 0;
    });
    EXPECT_EQ(direct, 3);
}

TEST(CalendarPhases, MultiSinkGraphKeepsAnIndependentShellCounter) {
    HostGraphTemplate body;
    const BodyTaskShape shapes[]{{1, false, false, 1, 1}, {2, false, false, 1, 1}};
    const int32_t offsets[]{0, 0, 0};
    ASSERT_EQ(build_graph_template(shapes, 2, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    const std::vector<std::vector<int32_t>> fanins(1);
    auto outer = cube_tasks(fanins);
    outer.front().graph_invocation = 0;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 1U);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases.front().tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases.front(), plan, false}}, graphs, outer.size(), 1, &image));
    ASSERT_EQ(image.completion.tasks.size(), 3U);
    const auto &shell = image.completion.tasks[0];
    EXPECT_NE(shell.slot, image.completion.tasks[1].slot);
    EXPECT_NE(shell.slot, image.completion.tasks[2].slot);
    EXPECT_EQ(shell.target, 2U);
    expect_bound_graph_sink_commands(image, 0, {1, 2}, false);
}

TEST(CalendarPhases, ExpandedRepeatedGraphSharesRowsWithSeparateBindings) {
    constexpr uint32_t clusters = 2;
    constexpr uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    HostGraphTemplate body;
    const BodyTaskShape shape{1, false, false, 1, 1};
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, workers, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}};
    const GraphPlanInput graphs{&body, 1, invocations, 2};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    outer[1].graph_invocation = 1;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 2U);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    const std::vector<RangeCalendarInput> inputs{{&phases[0], plan, false}, {&phases[1], plan, false}};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(
        inputs, graphs, outer.size(), clusters, &image, nullptr, &outer, CalendarGraphMode::ExpandedMix
    ));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.expansion_count, 1U);
    const auto span = image.load<CalendarRowExpansion>(header.expansion_offset);
    EXPECT_EQ(span.destination % CALENDAR_PREFETCH_LINE_BYTES, 0U);
    EXPECT_EQ(image.load<CalendarExecutionRow>(span.source).block_count, 1U);
    EXPECT_EQ(image.load<CalendarExecutionRow>(span.destination).block_count, 0U);
    EXPECT_TRUE(std::none_of(image.waits.begin(), image.waits.end(), [](const auto &wait) {
        return wait.kind == RangeCalendarImage::WaitKind::MATERIALIZED;
    }));
    ASSERT_EQ(header.barrier_count, 1U);
    EXPECT_EQ(header.phase_barrier_count, 1U);
    EXPECT_EQ(image.load<CalendarBarrierKind>(header.barrier_kinds_offset), CalendarBarrierKind::Mix);
    EXPECT_LT(header.terminal_slot, header.notify_slots_count);
    EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_EQ(image.completion.tasks[1].slot, UINT32_MAX);
    EXPECT_EQ(image.completion.tasks[2].slot, UINT32_MAX);
    EXPECT_EQ(image.completion.tasks[3].slot, UINT32_MAX);
    EXPECT_EQ(image.tails.size(), workers + 1U);
    EXPECT_EQ(image.phase_ends.front().contributors, 1U);
    EXPECT_EQ(image.phase_ends.back().contributors, workers);
    EXPECT_NE(image.phase_ends.front().slot, image.phase_ends.back().slot);
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto first = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        const auto end = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
        ASSERT_EQ(end - first, 2U);
        const auto first_range = image.load<CalendarRange>(header.range_offset + first * sizeof(CalendarRange));
        const auto last_range = image.load<CalendarRange>(header.range_offset + (end - 1) * sizeof(CalendarRange));
        EXPECT_NE(first_range.flags & CALENDAR_RANGE_SIGNAL_PHASE_END, 0U);
        EXPECT_EQ(last_range.flags & CALENDAR_RANGE_SIGNAL_PHASE_END, 0U);
        EXPECT_EQ(first_range.graph_shell_id, UINT32_MAX);
        EXPECT_EQ(last_range.entry_wait_count, 0U);
        if (worker >= clusters) EXPECT_EQ(first_range.row_count + last_range.row_count, 0U);
        EXPECT_EQ(first_range.flags & CALENDAR_RANGE_PREFETCH_HEAD, 0U);
        if (last_range.row_count == 0) {
            EXPECT_EQ(last_range.flags & CALENDAR_RANGE_PREFETCH_HEAD, 0U);
            EXPECT_EQ(last_range.binding_hint, 0U);
        } else {
            EXPECT_NE(last_range.flags & CALENDAR_RANGE_PREFETCH_HEAD, 0U);
            EXPECT_EQ(first_range.rows_offset, span.destination);
            EXPECT_EQ(last_range.rows_offset, span.destination);
            EXPECT_NE(first_range.binding_offset, last_range.binding_offset);
            EXPECT_LT(first_range.sequence_base, last_range.sequence_base);
            const auto row = image.load<CalendarExecutionRow>(span.source);
            EXPECT_NE(last_range.flags & CALENDAR_RANGE_PACKED_HEAD, 0U);
            EXPECT_EQ(last_range.flags >> CALENDAR_RANGE_HEAD_FLAGS_SHIFT, row.flags);
            EXPECT_EQ(static_cast<uint16_t>(last_range.row_hint), row.block_index);
            EXPECT_EQ(last_range.row_hint >> 16, row.block_count);
            EXPECT_EQ(
                last_range.binding_hint, last_range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
            );
        }
    }

    RangeCalendarImage notify;
    ASSERT_TRUE(build_range_calendar(
        inputs, graphs, outer.size(), clusters, &notify, nullptr, &outer, CalendarGraphMode::ExpandedNotify
    ));
    const auto notify_header = notify.load<CalendarRangeHeader>(0);
    EXPECT_EQ(notify_header.expansion_count, header.expansion_count);
    EXPECT_EQ(notify_header.range_count, header.range_count);
    EXPECT_EQ(notify_header.barrier_count, 0U);
    EXPECT_EQ(notify.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_EQ(notify.completion.tasks[1].slot, UINT32_MAX);
    ASSERT_EQ(notify.phase_ends.size(), 2U);
    EXPECT_EQ(notify.phase_ends.front().contributors, workers);
    EXPECT_EQ(notify.phase_ends.back().contributors, workers);
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto mix_range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        const auto notify_range = notify.load<CalendarRange>(notify_header.range_offset + i * sizeof(CalendarRange));
        EXPECT_EQ(mix_range.row_count, notify_range.row_count);
        EXPECT_EQ(mix_range.sequence_base, notify_range.sequence_base);
        EXPECT_EQ(mix_range.exit_wait_count, notify_range.exit_wait_count);
        EXPECT_EQ(mix_range.graph_shell_id, notify_range.graph_shell_id);
        EXPECT_EQ(notify_range.entry_wait_count, i % 2);
    }
}

TEST(CalendarPhases, ExpandedMixKeepsPhaseArrivalCountSeparateFromTaskBarriers) {
    constexpr uint32_t clusters = 2;
    constexpr uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const BodyTaskShape shapes[]{{1, true, false, clusters, clusters}, {1, false, false, 1, 1}};
    const int32_t offsets[]{0, 0, 1};
    const int32_t predecessors[]{0};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(shapes, 2, offsets, predecessors, 1, workers, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}};
    const GraphPlanInput graphs{&body, 1, invocations, 2};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    outer[1].graph_invocation = 1;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 2U);
    for (auto &phase : phases)
        phase.tasks[0].barrier_resources_available = true;
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    const std::vector<RangeCalendarInput> inputs{{&phases[0], plan, false}, {&phases[1], plan, false}};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(
        inputs, graphs, outer.size(), clusters, &image, nullptr, &outer, CalendarGraphMode::ExpandedMix
    ));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.barrier_count, 3U);
    EXPECT_EQ(header.phase_barrier_count, 1U);
    EXPECT_NE(header.phase_barrier_offset, 0U);
    EXPECT_EQ(image.load<CalendarBarrierKind>(header.barrier_kinds_offset), CalendarBarrierKind::Cube);
    EXPECT_EQ(
        image.load<CalendarBarrierKind>(header.barrier_kinds_offset + sizeof(CalendarBarrierKind)),
        CalendarBarrierKind::Mix
    );
}

TEST(CalendarPhases, EncodesExpandedBoundariesAsOrdinaryMixRows) {
    constexpr uint32_t clusters = 2, workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const BodyTaskShape full{7, true, false, clusters, workers};
    const BodyTaskShape narrow{2, false, true, 1, 1};
    const int32_t offsets[]{0, 0};
    HostGraphTemplate bodies[2];
    ASSERT_EQ(build_graph_template(&full, 1, offsets, nullptr, 0, workers, &bodies[0]).status, TemplateStatus::OK);
    ASSERT_EQ(build_graph_template(&narrow, 1, offsets, nullptr, 0, workers, &bodies[1]).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 1}, {2, 0}};
    const GraphPlanInput graphs{bodies, 2, invocations, 3};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    for (size_t i = 0; i < outer.size(); ++i)
        outer[i].graph_invocation = static_cast<int32_t>(i);
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 3U);
    auto full_plan = std::make_shared<CalendarPlan>();
    auto narrow_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, full_plan.get()));
    ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, narrow_plan.get()));
    std::vector<RangeCalendarInput> inputs{
        {&phases[0], full_plan, true}, {&phases[1], narrow_plan, true}, {&phases[2], full_plan, false}
    };
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(
        inputs, graphs, outer.size(), clusters, &image, nullptr, &outer, CalendarGraphMode::ExpandedRows
    ));
    const auto header = image.load<CalendarRangeHeader>(0);
    EXPECT_EQ(header.phase_barrier_offset, 0U);
    EXPECT_EQ(header.phase_barrier_count, 2U);
    ASSERT_EQ(image.barrier_control_tasks, 1U);
    EXPECT_EQ(image.completion.tasks.size(), 7U);
    for (uint32_t i = 0; i < header.expansion_count; ++i) {
        const auto copy = image.load<CalendarRowExpansion>(header.expansion_offset + i * sizeof(CalendarRowExpansion));
        std::memcpy(image.bytes.data() + copy.destination, image.bytes.data() + copy.source, copy.bytes);
    }
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto begin = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        const auto end = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
        const auto count = end - begin;
        ASSERT_TRUE(count == 3 || count == 4);
        const auto range_at = [&](uint32_t index) {
            return image.load<CalendarRange>(header.range_offset + index * sizeof(CalendarRange));
        };
        const auto first = range_at(begin);
        const auto next = range_at(begin + 1);
        const auto marker = range_at(end - 2);
        const auto last = range_at(end - 1);
        const auto first_row = image.load<CalendarExecutionRow>(first.rows_offset);
        const auto next_row = image.load<CalendarExecutionRow>(next.rows_offset);
        const auto mark_row = image.load<CalendarExecutionRow>(marker.rows_offset);
        const auto last_row = image.load<CalendarExecutionRow>(last.rows_offset);
        EXPECT_NE(first_row.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0);
        EXPECT_EQ(last_row.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0);
        EXPECT_EQ(last_row.block_index, first_row.block_index);
        EXPECT_NE(mark_row.flags & CALENDAR_EXEC_CONTROL, 0);
        EXPECT_NE(mark_row.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0);
        EXPECT_EQ(mark_row.block_index, calendar_detail::worker_cluster(clusters, worker));
        EXPECT_EQ(mark_row.block_count, clusters);
        EXPECT_NE(first.flags & CALENDAR_RANGE_PREFETCH_NEXT, 0U);
        EXPECT_EQ(first.row_hint, next.rows_offset);
        EXPECT_EQ(first.binding_hint, next.binding_offset + calendar_dispatch_offset(next_row.dispatch_and_barriers));
        EXPECT_NE(marker.flags & CALENDAR_RANGE_PREFETCH_NEXT, 0U);
        EXPECT_EQ(marker.binding_hint, last.binding_offset + calendar_dispatch_offset(last_row.dispatch_and_barriers));
        EXPECT_EQ(marker.row_hint, last.rows_offset);
        EXPECT_EQ(last.flags & CALENDAR_RANGE_PREFETCH_NEXT, 0U);
        const auto dispatch = image.load<CalendarDispatch>(marker.binding_offset);
        const auto extra = image.load<CalendarExecutionExtra>(marker.binding_offset + dispatch.extra_offset);
        EXPECT_EQ(extra.task_id, 6U);
    }

    inputs[0].sample = false;
    inputs[1].sample = false;
    ASSERT_TRUE(build_range_calendar(
        inputs, graphs, outer.size(), clusters, &image, nullptr, &outer, CalendarGraphMode::ExpandedRows
    ));
    const auto compact = image.load<CalendarRangeHeader>(0);
    EXPECT_EQ(compact.phase_barrier_count, 2U);
    ASSERT_EQ(compact.range_count, workers);
    ASSERT_EQ(image.progress_dispatches.size(), 2U);
    for (uint32_t i = 0; i < compact.expansion_count; ++i) {
        const auto copy = image.load<CalendarRowExpansion>(compact.expansion_offset + i * sizeof(CalendarRowExpansion));
        std::memcpy(image.bytes.data() + copy.destination, image.bytes.data() + copy.source, copy.bytes);
    }
    uint32_t predicated_rows = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto range = image.load<CalendarRange>(compact.range_offset + worker * sizeof(CalendarRange));
        EXPECT_EQ(range.flags & CALENDAR_RANGE_PLAIN_CALLS, 0U);
        ASSERT_TRUE(range.row_count == 3 || range.row_count == 4);
        if (range.row_count == 4) {
            const auto middle = image.load<CalendarExecutionRow>(range.rows_offset + sizeof(CalendarExecutionRow));
            EXPECT_NE(middle.flags & CALENDAR_EXEC_PREDICATE, 0U);
            ++predicated_rows;
        }
        const auto marker =
            image.load<CalendarExecutionRow>(range.rows_offset + (range.row_count - 2) * sizeof(CalendarExecutionRow));
        EXPECT_NE(marker.flags & CALENDAR_EXEC_CONTROL, 0U);
        EXPECT_NE(marker.flags & CALENDAR_EXEC_COMPLETION_BARRIER, 0U);
        const uint32_t binding = range.binding_offset + calendar_dispatch_offset(marker.dispatch_and_barriers);
        EXPECT_EQ(binding == image.progress_dispatches[1].offset, worker == 0);
        const auto dispatch = image.load<CalendarDispatch>(binding);
        EXPECT_EQ(image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset).task_id, 6U);
    }
    EXPECT_EQ(predicated_rows, 1U);
}

TEST(CalendarPhases, StreamsDenseBoundariesThroughTheOrdinarySuccessorPath) {
    constexpr uint32_t clusters = 2, workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const BodyTaskShape shape{7, true, false, clusters, workers};
    const int32_t offsets[]{0, 0};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, workers, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}, {2, 0}};
    const GraphPlanInput graph{&body, 1, invocations, 3};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    for (size_t i = 0; i < outer.size(); ++i)
        outer[i].graph_invocation = static_cast<int32_t>(i);
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    std::vector<RangeCalendarInput> inputs;
    for (const auto &phase : phases)
        inputs.push_back({&phase, plan, false});
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(
        inputs, graph, outer.size(), clusters, &image, nullptr, &outer, CalendarGraphMode::ExpandedRows
    ));
    const auto header = image.load<CalendarRangeHeader>(0);
    EXPECT_EQ(header.phase_barrier_offset, 0U);
    EXPECT_EQ(header.phase_barrier_count, 2U);
    EXPECT_EQ(image.barrier_control_tasks, 0U);
    EXPECT_EQ(header.expansion_count, 1U);
    ASSERT_EQ(image.progress_dispatches.size(), 2U);
    for (uint32_t i = 0; i < header.expansion_count; ++i) {
        const auto copy = image.load<CalendarRowExpansion>(header.expansion_offset + i * sizeof(CalendarRowExpansion));
        std::memcpy(image.bytes.data() + copy.destination, image.bytes.data() + copy.source, copy.bytes);
    }
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto begin = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        const auto end = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
        ASSERT_EQ(end - begin, 1U);
        uint32_t task = 3;
        for (uint32_t index = begin; index < end; ++index) {
            const auto range = image.load<CalendarRange>(header.range_offset + index * sizeof(CalendarRange));
            for (uint32_t i = 0; i < range.row_count; ++i) {
                const auto row = image.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
                const auto dispatch = image.load<CalendarDispatch>(
                    range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
                );
                const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
                EXPECT_EQ(extra.task_id, task);
                if (worker < clusters && task < 5) {
                    const auto patch =
                        image.load<CalendarDispatchPatch>(header.patch_offset + task * sizeof(CalendarDispatchPatch));
                    EXPECT_NE(patch.progress_dispatch_offset, 0U);
                    const auto expected = worker == 0 ? patch.progress_dispatch_offset : patch.dispatch_offsets[0];
                    EXPECT_EQ(range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers), expected);
                }
                EXPECT_EQ((row.flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0, task < 5);
                if (worker < clusters && task < 5)
                    EXPECT_NE(row.dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE, 0U);
                ++task;
            }
        }
        EXPECT_EQ(task, 6U);
    }
}

TEST(CalendarPhases, StreamingPreservesEachPhaseLocalJoinToken) {
    constexpr uint32_t clusters = 2, workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const BodyTaskShape shapes[]{{7, false, false, clusters, workers}, {7, false, false, clusters, workers}};
    const int32_t offsets[]{0, 0, 1};
    const int32_t predecessors[]{0};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(shapes, 2, offsets, predecessors, 1, workers, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}};
    const GraphPlanInput graph{&body, 1, invocations, 2};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto outer = cube_tasks(fanins);
    for (uint32_t i = 0; i < outer.size(); ++i)
        outer[i].graph_invocation = i;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
    for (auto &phase : phases) {
        phase.allow_cross_group_handoffs = false;
        phase.tasks.back().timing_slot = NUM_TASK_TIMING_SLOTS - 1;
    }
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases.front().tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(
        {{&phases[0], plan, false}, {&phases[1], plan, false}}, graph, outer.size(), clusters, &image, nullptr, &outer,
        CalendarGraphMode::ExpandedRows
    ));
    const auto header = image.load<CalendarRangeHeader>(0);
    for (uint32_t i = 0; i < header.expansion_count; ++i) {
        const auto copy = image.load<CalendarRowExpansion>(header.expansion_offset + i * sizeof(CalendarRowExpansion));
        std::memcpy(image.bytes.data() + copy.destination, image.bytes.data() + copy.source, copy.bytes);
    }
    const auto begin = image.load<uint32_t>(header.worker_index_offset + sizeof(uint32_t));
    const auto end = image.load<uint32_t>(header.worker_index_offset + 2 * sizeof(uint32_t));
    ASSERT_EQ(end - begin, 1U);
    const auto range = image.load<CalendarRange>(header.range_offset + begin * sizeof(CalendarRange));
    ASSERT_EQ(range.row_count, 4U);
    for (uint32_t index : {1U, 3U}) {
        const uint32_t offset = range.rows_offset + index * sizeof(CalendarExecutionRow);
        const auto row = image.load<CalendarExecutionRow>(offset);
        ASSERT_NE(row.mix_delta, 0U);
        const auto join = image.load<CalendarLocalJoin>(offset + row.mix_delta);
        for (uint32_t token : join.arrive)
            EXPECT_EQ(range.sequence_base + token, index + 1);
    }
}

TEST(CalendarPhases, ExpandedMixFusedCreditsAreLocalToEachInvocation) {
    constexpr uint32_t clusters = 2;
    constexpr uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const BodyTaskShape shapes[]{
        {1, false, false, 1, 1}, {1, false, false, 1, 1}, {1, false, false, 2, 2}, {1, false, false, 1, 1}
    };
    const int32_t offsets[]{0, 0, 0, 2, 3};
    const int32_t predecessors[]{0, 1, 2};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(shapes, 4, offsets, predecessors, 3, workers, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}};
    const GraphPlanInput graphs{&body, 1, invocations, 2};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    outer[1].graph_invocation = 1;
    for (bool with_defer : {false, true}) {
        body.tasks[0].may_defer = with_defer;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
        ASSERT_EQ(phases.size(), 2U);
        for (auto &phase : phases)
            phase.tasks[0].barrier_resources_available = true;
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
        const std::vector<RangeCalendarInput> inputs{{&phases[0], plan, false}, {&phases[1], plan, false}};
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar(
            inputs, graphs, outer.size(), clusters, &image, nullptr, &outer, CalendarGraphMode::ExpandedMix
        ));
        EXPECT_EQ(image.load<CalendarRangeHeader>(0).phase_barrier_count, 1U);
        if (with_defer) {
            EXPECT_TRUE(image.fused_fanins.empty());
            EXPECT_NE(image.completion.tasks[2].slot, UINT32_MAX);
            EXPECT_NE(image.completion.tasks[6].slot, UINT32_MAX);
            continue;
        }
        ASSERT_EQ(image.fused_fanins.size(), 2U);
        EXPECT_EQ(image.fused_fanins[0].producers, (std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS>{2, 3}));
        EXPECT_EQ(image.fused_fanins[1].producers, (std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS>{6, 7}));
        EXPECT_NE(image.fused_fanins[0].slot, image.fused_fanins[1].slot);
    }
}

TEST(CalendarPhases, DsparkMoeBindsBeforeItsSharedPhaseAndWaitsOnItsSink) {
    constexpr uint32_t clusters = 2;
    constexpr uint32_t shell = 84;
    HostGraphTemplate body;
    const BodyTaskShape shapes[]{
        {1, false, false, 2, 2}, {2, false, false, 2, 2}, {2, false, false, 4, 4}, {7, true, false, 2, 6}
    };
    const int32_t offsets[]{0, 0, 0, 0, 3};
    const int32_t predecessors[]{0, 1, 2};
    ASSERT_EQ(
        build_graph_template(shapes, 4, offsets, predecessors, 3, clusters * PLATFORM_CORES_PER_BLOCKDIM, &body).status,
        TemplateStatus::OK
    );
    const GraphInvocationInput invocation{shell, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    std::vector<std::vector<int32_t>> fanins(shell + 2);
    fanins[shell] = {shell - 2, shell - 1};
    fanins.back() = {shell};
    auto outer = cube_tasks(fanins);
    for (uint32_t task = 0; task < shell - 2; ++task)
        outer[task].inline_completed = true;
    outer[shell].graph_invocation = 0;
    auto &consumer = outer.back();
    consumer.active_mask = 7;
    consumer.is_mix = true;
    consumer.subtask_count = 3;
    consumer.block_num = clusters;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 3U);
    std::vector<RangeCalendarInput> inputs;
    for (auto &phase : phases) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
        inputs.push_back({&phase, std::move(plan), false});
    }
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, graphs, outer.size(), clusters, &image, nullptr, &outer));
    EXPECT_NE(image.phase_ends[0].slot, UINT32_MAX);
    using Kind = RangeCalendarImage::WaitKind;
    const auto count = [&](Kind kind, uint32_t id) {
        return std::count_if(image.waits.begin(), image.waits.end(), [&](const auto &wait) {
            return wait.kind == kind && wait.index == id;
        });
    };
    EXPECT_EQ(count(Kind::PHASE_END, 0), clusters);
    EXPECT_EQ(count(Kind::PHASE_END, 1), 0);
    EXPECT_EQ(count(Kind::MATERIALIZED, shell), clusters * PLATFORM_CORES_PER_BLOCKDIM);
    const auto header = image.load<CalendarRangeHeader>(0);
    for (uint32_t worker = 0; worker < clusters * PLATFORM_CORES_PER_BLOCKDIM; ++worker) {
        const auto end = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
        const auto graph_range = image.load<CalendarRange>(header.range_offset + (end - 2) * sizeof(CalendarRange));
        EXPECT_EQ(graph_range.graph_shell_id, shell);
        EXPECT_EQ(graph_range.binding_hint, 2U | CALENDAR_PHASE_RELEASE_AFTER_BIND);
        const auto next_range = image.load<CalendarRange>(header.range_offset + (end - 1) * sizeof(CalendarRange));
        EXPECT_EQ(next_range.entry_wait_count, 0U);
        const auto first_row = image.load<CalendarExecutionRow>(next_range.rows_offset);
        EXPECT_EQ(first_row.wait_count, worker < clusters ? 1U : 0U);
        if (worker < clusters) {
            const auto dispatch = image.load<CalendarDispatch>(
                next_range.binding_offset + calendar_dispatch_offset(first_row.dispatch_and_barriers)
            );
            const uint32_t wait_offset = next_range.binding_offset + dispatch.waits_offset;
            const auto wait = std::find_if(image.waits.begin(), image.waits.end(), [&](const auto &patch) {
                return patch.offset == wait_offset;
            });
            ASSERT_NE(wait, image.waits.end());
            EXPECT_EQ(wait->kind, Kind::COMPLETION);
            EXPECT_EQ(wait->index, outer.size() + 3);
        }
    }

    consumer.fanin_count = 0;
    ASSERT_TRUE(build_range_calendar(inputs, graphs, outer.size(), clusters, &image, nullptr, &outer));
    EXPECT_EQ(count(Kind::PHASE_END, 1), clusters);
}

TEST(CalendarPhases, DsparkAttentionFirstMixWaitsOnTheOrdinaryProducer) {
    constexpr uint32_t shell = 100;
    HostGraphTemplate body;
    const BodyTaskShape shape{7, false, false, 1, 3};
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{shell, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    std::vector<std::vector<int32_t>> fanins(shell + 1);
    fanins[shell] = {shell - 1};
    auto outer = cube_tasks(fanins);
    for (uint32_t task = 0; task < shell - 1; ++task)
        outer[task].inline_completed = true;
    outer[shell].graph_invocation = 0;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 2U);
    std::vector<RangeCalendarInput> inputs;
    for (auto &phase : phases) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, plan.get()));
        inputs.push_back({&phase, std::move(plan), false});
    }
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, graphs, outer.size(), 1, &image, nullptr, &outer));
    const auto header = image.load<CalendarRangeHeader>(0);
    for (uint32_t worker = 0; worker < PLATFORM_CORES_PER_BLOCKDIM; ++worker) {
        const auto end = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
        const auto range = image.load<CalendarRange>(header.range_offset + (end - 1) * sizeof(CalendarRange));
        EXPECT_EQ(range.graph_shell_id, shell);
        EXPECT_EQ(range.entry_wait_count, 1U);
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset);
        EXPECT_EQ(row.wait_count, worker == 0 ? 1U : 0U);
        if (worker == 0) {
            const auto dispatch = image.load<CalendarDispatch>(
                range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
            );
            const auto wait = std::find_if(image.waits.begin(), image.waits.end(), [&](const auto &patch) {
                return patch.offset == range.binding_offset + dispatch.waits_offset;
            });
            ASSERT_NE(wait, image.waits.end());
            EXPECT_EQ(wait->kind, RangeCalendarImage::WaitKind::COMPLETION);
            EXPECT_EQ(wait->index, shell - 1);
        }
    }
}

TEST(CalendarPhases, SharesGraphRowsAndRelocatesBindingsPerInvocation) {
    constexpr uint32_t count = 17;
    HostGraphTemplate body;
    std::vector<BodyTaskShape> shapes(count, {1, false, false, 1, 1});
    shapes[0] = {3, false, false, 1, 2, {11, 12, UINT16_MAX}};
    shapes[0].prefetch = calendar_argument_prefetch(3, 6, 8192);
    shapes[1].prefetch = calendar_argument_prefetch(MAX_TENSOR_ARGS, MAX_SCALAR_ARGS, 65536);
    std::vector<int32_t> offsets(count + 1, 0);
    std::vector<int32_t> fanin;
    for (uint32_t task = 1; task < count; ++task) {
        fanin.push_back(task - 1);
        offsets[task + 1] = static_cast<int32_t>(fanin.size());
    }
    ASSERT_EQ(
        build_graph_template(shapes.data(), count, offsets.data(), fanin.data(), fanin.size(), 3, &body).status,
        TemplateStatus::OK
    );

    const std::vector<std::vector<int32_t>> outer_fanins{{}, {}, {0, 1}, {2}, {3}};
    auto outer = cube_tasks(outer_fanins);
    const GraphInvocationInput invocations[]{{2, 0}, {3, 0}};
    outer[2].graph_invocation = 0;
    outer[3].graph_invocation = 1;
    const GraphPlanInput graphs{&body, 1, invocations, 2};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    ASSERT_EQ(phases.size(), 4U);

    std::vector<RangeCalendarInput> inputs;
    for (size_t i = 0; i < phases.size(); ++i) {
        if (i == 2) {
            inputs.push_back({&phases[i], inputs[1].plan, true});
        } else {
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phases[i].tasks, 1, {}, plan.get()));
            inputs.push_back({&phases[i], std::move(plan), false});
        }
    }
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, graphs, outer.size(), 1, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.worker_count, 3U);
    EXPECT_EQ(image.phase_slot_count, 1U);
    EXPECT_GE(header.notify_slots_count, image.phase_slot_count);
    EXPECT_EQ(image.phase_ends[0].contributors, 1U);
    EXPECT_EQ(image.phase_ends[1].task, 2U);
    EXPECT_EQ(image.phase_ends[2].task, 3U);
    EXPECT_EQ(image.sample_offsets[1], 0U);
    EXPECT_NE(image.sample_offsets[2], 0U);

    const auto patch = [&](uint32_t task) {
        return image.load<CalendarDispatchPatch>(header.patch_offset + task * sizeof(CalendarDispatchPatch));
    };
    const uint32_t first_graph = static_cast<uint32_t>(outer.size());
    const uint32_t second_graph = first_graph + count;
    EXPECT_NE(patch(first_graph).dispatch_offsets[0], patch(second_graph).dispatch_offsets[0]);
    // Dispatches in distinct Graph materialization batches own distinct cache lines.
    constexpr uint32_t line = CALENDAR_PREFETCH_LINE_BYTES;
    EXPECT_NE(patch(first_graph + 15).dispatch_offsets[0] / line, patch(first_graph + 16).dispatch_offsets[0] / line);
    const uint32_t cube_ranges = image.load<uint32_t>(header.worker_index_offset + sizeof(uint32_t));
    ASSERT_EQ(cube_ranges, 6U);
    const auto range = [&](uint32_t i) {
        return image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
    };
    for (const uint32_t base : {first_graph, second_graph}) {
        const auto prefetch = [&](uint32_t task) {
            const auto dispatch = image.load<CalendarDispatch>(patch(task).dispatch_offsets[0]);
            return calendar_decode_argument_prefetch(dispatch.prefetch_word);
        };
        const auto first = prefetch(base);
        EXPECT_EQ(first.tensor_distance, 8192U);
        EXPECT_EQ(first.argument_bytes, 128U);
        EXPECT_EQ(first.tensor_bytes, 384U);
        const auto second = prefetch(base + 1);
        EXPECT_EQ(second.argument_bytes, 384U);
        EXPECT_EQ(second.tensor_bytes, 4096U);
        EXPECT_EQ(prefetch(base + 2).argument_bytes, 0U);
        EXPECT_EQ(prefetch(base + 2).tensor_bytes, 0U);
    }
    EXPECT_EQ(range(1).rows_offset, range(3).rows_offset);
    EXPECT_EQ(range(2).rows_offset, range(4).rows_offset);
    EXPECT_NE(range(1).binding_offset, range(3).binding_offset);
    EXPECT_LT(range(1).sequence_base, range(3).sequence_base);
    EXPECT_EQ(range(1).entry_wait_count, 2U);
    EXPECT_EQ(range(2).entry_wait_count, 1U);
    EXPECT_EQ(range(1).phase_row_offset, 0U);
    EXPECT_EQ(range(2).phase_row_offset, range(1).row_count);
    EXPECT_EQ(range(2).exit_wait_count, 1U);
    EXPECT_EQ(range(4).exit_wait_count, 1U);
    EXPECT_NE(range(2).exit_wait_offset, range(4).exit_wait_offset);

    for (uint32_t i = 0; i < header.range_count; ++i)
        EXPECT_EQ(range(i).pmu_offset, 0U);

    std::vector<SchedulerTaskMetadata> metadata(outer.size());
    metadata[0].kernel_ids[0] = 13;
    ASSERT_TRUE(build_range_calendar(inputs, graphs, outer.size(), 1, &image, metadata.data()));
    const auto pmu_header = image.load<CalendarRangeHeader>(0);
    const auto pmu_range = [&](uint32_t i) {
        return image.load<CalendarRange>(pmu_header.range_offset + i * sizeof(CalendarRange));
    };
    const auto first_pmu = pmu_range(1).pmu_offset;
    const auto second_pmu = pmu_range(3).pmu_offset;
    ASSERT_GT(first_pmu, 0U);
    ASSERT_GT(second_pmu, first_pmu);
    EXPECT_EQ(first_pmu % alignof(CalendarPmuCell), 0U);
    EXPECT_EQ(pmu_range(1).rows_offset, pmu_range(3).rows_offset);
    EXPECT_EQ(image.load<CalendarPmuCell>(first_pmu).kernel_id, 11);
    EXPECT_EQ(image.load<CalendarPmuCell>(second_pmu).kernel_id, 11);
    EXPECT_EQ(image.load<CalendarPmuCell>(second_pmu).publication, CalendarPmuPublication::Empty);
    EXPECT_EQ(image.load<CalendarPmuCell>(pmu_range(0).pmu_offset).kernel_id, 13);
    EXPECT_EQ(image.load<CalendarPmuCell>(pmu_range(cube_ranges).pmu_offset).kernel_id, 12);
}

}  // namespace
}  // namespace simpler::percounter
