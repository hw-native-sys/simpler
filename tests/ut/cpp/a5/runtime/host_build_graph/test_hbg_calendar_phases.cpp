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
#include <initializer_list>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../../../common/host_build_graph/hbg_graph_image_test_support.h"
#include "aicpu/peer_fanout.h"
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

TEST(CalendarPhases, TimingTagsDoNotSelectPeerWaits) {
    const std::vector<std::vector<int32_t>> fanins(4);
    auto tasks = cube_tasks(fanins);
    for (int i = 0; i < 4; ++i)
        tasks[i].timing_slot = (1 << i) - 1;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image, nullptr, false));
    ASSERT_TRUE(image.has_task_timing);
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto range = image.load<CalendarRange>(header.range_offset);
    ASSERT_EQ(range.row_count, tasks.size());
    constexpr uint16_t peer_flags =
        CALENDAR_EXEC_PEER | CALENDAR_EXEC_SPMD_WAIT | CALENDAR_EXEC_SPMD_SEND | CALENDAR_EXEC_PACED_WAIT;
    for (uint32_t i = 0; i < range.row_count; ++i) {
        const auto row = image.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
        EXPECT_EQ(row.flags & peer_flags, 0U);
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
        const auto range = image.load<CalendarRange>(header.range_offset);
        const uint32_t expected_plain = kind == 0 ? CALENDAR_RANGE_PLAIN_CALLS : 0U;
        EXPECT_EQ(range.flags & CALENDAR_RANGE_PLAIN_CALLS, expected_plain);
    }
}

TEST(CalendarPhases, OmitsBindingsForInputsAlreadyObservedOnTheLane) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {0}};
    const auto tasks = cube_tasks(fanins);
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image, nullptr, false));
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
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), 1, &image, nullptr, false));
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

TEST(CalendarPhases, PeerDiamondPreservesBothOriginalJoinWaits) {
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
    ASSERT_EQ(image.peer_single_waits, 0U);
    ASSERT_EQ(image.peer_double_waits, 1U);
    ASSERT_NE(image.peer_endpoints_offset, 0U);
    EXPECT_TRUE(image.fused_fanins.empty());

    using namespace range_calendar_detail;
    auto prepared_plan = std::make_shared<CalendarPlan>(*plan);
    auto prepared = std::make_shared<PreparedOrdinaryCalendar>();
    const auto &phase = phases[0];
    ASSERT_TRUE(prepare_ordinary_calendar(phase, *plan, clusters, *prepared));
    const auto &prepared_layout = prepared->layout;
    prepared->peers = plan_peer_notifications(phase, prepared_layout, prepared_layout.barrier_waits, true);
    prepared_plan->prepared = prepared;
    RangeCalendarImage reused;
    ASSERT_TRUE(build_range_calendar({{&phase, prepared_plan, false}}, {}, tasks.size(), clusters, &reused));
    ASSERT_EQ(reused.bytes.size(), image.bytes.size());
    EXPECT_TRUE(std::equal(reused.bytes.begin(), reused.bytes.begin() + prepared->prefix.size(), image.bytes.begin()));
    EXPECT_EQ(reused.peer_double_waits, image.peer_double_waits);
    image = std::move(reused);

    struct Tables {
        PercounterControl control{};
        std::array<PercounterCounter, 4> counters{};
    } tables, without_hints;
    PercounterLayout layout{};
    layout.counters_offset = offsetof(Tables, counters);
    layout.task_count = 4;
    std::vector<uint64_t> slots(image.load<CalendarRangeHeader>(0).notify_slots_count);
    for (size_t i = 0; i < slots.size(); ++i)
        slots[i] = 0x1000 + i * 32;
    ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, slots));

    RangeCalendarImage baseline;
    ASSERT_TRUE(build_range_calendar(inputs, {}, tasks.size(), clusters, &baseline, nullptr, false));
    EXPECT_EQ(baseline.peer_endpoints_offset, 0U);
    ASSERT_EQ(baseline.load<CalendarRangeHeader>(0).notify_slots_count, slots.size());
    ASSERT_TRUE(bind_range_calendar(baseline, 0, layout, &without_hints, slots));

    const auto join = image.load<CalendarPeerExtra>(image.extras[3].offset);
    ASSERT_EQ(join.input_count, 2U);
    EXPECT_EQ(join.execution.timing_slot, TASK_TIMING_SLOT_NONE);
    const auto bound_waits = [](const RangeCalendarImage &bound, uint32_t task) {
        const auto header = bound.load<CalendarRangeHeader>(0);
        const auto range = bound.load<CalendarRange>(header.range_offset);
        const auto dispatch = bound.load<CalendarDispatch>(bound.dispatches[task].offset);
        return range.binding_offset + dispatch.waits_offset;
    };
    for (uint32_t id = 1; id <= 2; ++id) {
        EXPECT_EQ(tables.counters[id].completion_notify_address, without_hints.counters[id].completion_notify_address);
        const auto producer = image.load<CalendarPeerExtra>(image.extras[id].offset);
        ASSERT_EQ(producer.send_count, 1U);
        EXPECT_EQ(image.load<CalendarPeerSend>(producer.sends_offset).ordinal, id - 1);
        const uint32_t offset = (id - 1) * sizeof(CalendarWait);
        const auto wait = image.load<CalendarWait>(bound_waits(image, 3) + offset);
        const auto original = baseline.load<CalendarWait>(bound_waits(baseline, 3) + offset);
        EXPECT_EQ(wait.read_cmd, original.read_cmd);
        EXPECT_EQ(wait.target, original.target);
        EXPECT_EQ(wait.read_cmd & CALENDAR_WAIT_TAG_MASK, CALENDAR_WAIT_NOTIFY);
    }
}

TEST(CalendarPhases, CubeFanoutKeepsPacedPollingWithoutDmbEndpoints) {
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
    for (const bool hints : {false, true}) {
        RangeCalendarImage image;
        ASSERT_TRUE(
            build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image, nullptr, hints)
        );
        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.peer_endpoints_offset, 0U);
        for (const uint32_t worker : {clusters, clusters + 2}) {
            const auto range_index = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
            const auto range = image.load<CalendarRange>(header.range_offset + range_index * sizeof(CalendarRange));
            ASSERT_EQ(range.row_count, 1U);
            const auto row = image.load<CalendarExecutionRow>(range.rows_offset);
            EXPECT_EQ(row.wait_count, 1U);
            EXPECT_NE(row.flags & CALENDAR_EXEC_PACED_WAIT, 0U);
        }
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
        EXPECT_EQ(header.peer_endpoints_offset, 0U);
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
        EXPECT_EQ(row.flags & CALENDAR_EXEC_PEER, 0);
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

TEST(CalendarPhases, SinglePeerConsumersKeepTheSharedPredecessorThreshold) {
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
    ASSERT_EQ(image.peer_single_waits, 2U);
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

TEST(CalendarPhases, SpmdNotificationsPreserveIndependentStartAndOrdinaryInputWaits) {
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto tasks = cube_tasks(fanins);
    constexpr uint32_t clusters = 4;
    for (auto &task : tasks) {
        task.block_num = clusters;
    }
    for (const uint32_t id : {0U, 2U}) {
        tasks[id].active_mask = 2;
        tasks[id].core_type_index = 1;
    }
    tasks[2].sync_start = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
    const std::vector<RangeCalendarInput> inputs{{&phases[0], plan, false}};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, {}, tasks.size(), clusters, &image));
    ASSERT_EQ(image.peer_spmd_edges, 1U);
    ASSERT_FALSE(image.extras.empty());
    const auto sender = image.load<CalendarSpmdPeerExtra>(image.extras[0].offset);
    EXPECT_GT(sender.target_count, 1U);
    EXPECT_NE(sender.fanout_offset, 0U);
    EXPECT_EQ(sender.target_count, image.peer_spmd_wait_rows);
    const auto header = image.load<CalendarRangeHeader>(0);
    uint32_t sends = 0, waits = 0;
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        for (uint32_t row = 0; row < range.row_count; ++row) {
            const auto exec = image.load<CalendarExecutionRow>(range.rows_offset + row * sizeof(CalendarExecutionRow));
            if ((exec.flags & CALENDAR_EXEC_SPMD_SEND) != 0) ++sends;
            if ((exec.flags & CALENDAR_EXEC_SPMD_WAIT) != 0) {
                EXPECT_EQ(exec.wait_count, 1);
                ++waits;
            }
        }
    }
    EXPECT_EQ(sends, clusters);
    EXPECT_EQ(waits, sender.target_count);
}

TEST(CalendarPhases, NarrowMixUsesTheDirectCounterOnlyForItsSoleFullMixSuccessor) {
    constexpr uint32_t clusters = 4;
    for (const uint32_t source_mask : {3U, 5U}) {
        for (const bool second_consumer : {false, true}) {
            SCOPED_TRACE(source_mask);
            SCOPED_TRACE(second_consumer);
            std::vector<std::vector<int32_t>> fanins{{}, {0}};
            if (second_consumer) fanins.push_back({0});
            auto tasks = cube_tasks(fanins);
            tasks[0].is_mix = true;
            tasks[0].active_mask = source_mask;
            tasks[0].subtask_count = 2;
            tasks[0].block_num = 1;
            tasks[1].is_mix = true;
            tasks[1].active_mask = 7;
            tasks[1].subtask_count = 3;
            tasks[1].block_num = clusters;
            if (second_consumer) tasks[2].block_num = clusters;

            std::vector<CalendarPhase> phases;
            ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
            RangeCalendarImage image;
            ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
            if (second_consumer) {
                EXPECT_GT(image.peer_spmd_edges, 0U);
                EXPECT_GE(image.peer_spmd_wait_rows, clusters - 1);
            } else {
                EXPECT_EQ(image.peer_spmd_edges, 0U);
                EXPECT_EQ(image.peer_spmd_wait_rows, 0U);
            }
        }
    }
}

TEST(CalendarPhases, FullVectorWaveSkipsBroadcastOnlyForItsSoleMixConsumer) {
    constexpr uint32_t clusters = 4;
    for (const bool second_consumer : {false, true}) {
        SCOPED_TRACE(second_consumer);
        std::vector<std::vector<int32_t>> fanins{{}, {0}};
        if (second_consumer) fanins.push_back({0});
        auto tasks = cube_tasks(fanins);
        tasks[0].active_mask = 2;
        tasks[0].core_type_index = 1;
        tasks[0].block_num = 2 * clusters;
        tasks[1].is_mix = true;
        tasks[1].active_mask = 7;
        tasks[1].subtask_count = 3;
        tasks[1].block_num = clusters;
        if (second_consumer) tasks[2].block_num = clusters;

        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
        struct Tables {
            PercounterControl control{};
            std::array<PercounterCounter, 3> counters{};
        } tables;
        PercounterLayout layout{};
        layout.task_count = tasks.size();
        layout.counters_offset = offsetof(Tables, counters);
        const auto header = image.load<CalendarRangeHeader>(0);
        EXPECT_EQ(header.barrier_count, 0U);
        std::vector<uint64_t> slots(header.notify_slots_count);
        for (size_t i = 0; i < slots.size(); ++i)
            slots[i] = 0x1000 + i * 32;
        ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, slots));

        uint32_t producers = 0, leaders = 0;
        for (uint32_t i = 0; i < header.range_count; ++i) {
            const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
            for (uint32_t j = 0; j < range.row_count; ++j) {
                const auto row = image.load<CalendarExecutionRow>(range.rows_offset + j * sizeof(CalendarExecutionRow));
                const auto dispatch = image.load<CalendarDispatch>(
                    range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
                );
                const auto task =
                    image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset).task_id;
                if (task == 0) {
                    EXPECT_EQ((row.flags & CALENDAR_EXEC_SPMD_SEND) != 0, second_consumer);
                    ++producers;
                } else if (task == 1 && (row.flags & CALENDAR_EXEC_ROLE_MASK) == 0) {
                    EXPECT_EQ((row.flags & CALENDAR_EXEC_PACED_WAIT) != 0, !second_consumer);
                    EXPECT_EQ((row.flags & CALENDAR_EXEC_SPMD_WAIT) != 0, second_consumer);
                    ASSERT_EQ(row.wait_count, 1U);
                    const auto wait = image.load<CalendarWait>(range.binding_offset + dispatch.waits_offset);
                    EXPECT_EQ(wait.read_cmd, tables.counters[0].completion_notify_address | CALENDAR_WAIT_NOTIFY);
                    EXPECT_EQ(wait.target & CALENDAR_COUNT_MASK, 2 * clusters);
                    ++leaders;
                }
            }
        }
        EXPECT_EQ(producers, 2 * clusters);
        EXPECT_EQ(leaders, clusters);
    }
}

std::shared_ptr<CalendarPlan> place_mix_blocks(
    const CalendarPhase &phase, uint32_t clusters, const std::vector<std::vector<uint32_t>> &block_clusters
) {
    calendar_detail::Shape shape;
    if (!calendar_detail::describe(phase.tasks, clusters, {}, &shape)) return nullptr;
    calendar_detail::PlacementState placement;
    placement.workers.resize(clusters * PLATFORM_CORES_PER_BLOCKDIM);
    placement.free_at.resize(placement.workers.size());
    for (uint32_t id = 0; id < phase.tasks.size(); ++id) {
        const auto &task = phase.tasks[id];
        for (uint32_t block = 0; block < block_clusters[id].size(); ++block) {
            calendar_detail::append_block(
                &placement, clusters, task, shape.tasks[id], id, block, {block_clusters[id][block], task.active_mask},
                0, {}
            );
        }
    }
    auto plan = std::make_shared<CalendarPlan>();
    if (!calendar_detail::pack(placement, phase.tasks, shape.row_count, plan.get())) return nullptr;
    return plan;
}

TEST(CalendarPhases, NarrowMixRequiresEveryRemoteClusterEvenWhenTheLocalCubeHasAnInterveningRow) {
    constexpr uint32_t clusters = 4;
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].is_mix = tasks[2].is_mix = true;
    tasks[0].active_mask = 3;
    tasks[0].subtask_count = 2;
    tasks[2].active_mask = 7;
    tasks[2].subtask_count = 3;
    tasks[2].block_num = clusters;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    for (const uint32_t last_cluster : {0U, 3U}) {
        SCOPED_TRACE(last_cluster);
        const auto plan = place_mix_blocks(phases[0], clusters, {{0}, {0}, {1, 2, 0, last_cluster}});
        ASSERT_TRUE(plan);
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
        EXPECT_EQ(image.peer_spmd_edges, last_cluster == 0 ? 1U : 0U);
        EXPECT_EQ(image.peer_spmd_wait_rows, last_cluster == 0 ? 4U : 0U);
    }
}

void check_mix_leader_handoff(const std::vector<uint32_t> &consumer_clusters) {
    constexpr uint32_t clusters = 4;
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0}};
    auto tasks = cube_tasks(fanins);
    tasks[0].is_mix = tasks[2].is_mix = true;
    tasks[0].active_mask = 7;
    tasks[0].subtask_count = 3;
    tasks[0].block_num = clusters;
    tasks[2].active_mask = 3;
    tasks[2].subtask_count = 2;
    tasks[2].block_num = consumer_clusters.size();

    // Cluster 1 has a Cube-only row between the producer and consumer. Its AIV stays adjacent.
    const bool sends = consumer_clusters.back() == 1;
    for (const bool sync_source : {false, true}) {
        SCOPED_TRACE(sync_source);
        tasks[0].sync_start = sync_source;
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        const auto plan = place_mix_blocks(phases[0], clusters, {{0, 1, 2, 3}, {1}, consumer_clusters});
        ASSERT_TRUE(plan);
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
        ASSERT_EQ(image.peer_spmd_wait_rows, sends ? 1U : 0U);
        const auto header = image.load<CalendarRangeHeader>(0);
        struct Tables {
            PercounterControl control{};
            std::array<PercounterCounter, 3> counters{};
        } tables;
        PercounterLayout layout{};
        layout.task_count = tasks.size();
        layout.counters_offset = offsetof(Tables, counters);
        std::vector<uint64_t> slots(header.notify_slots_count);
        for (size_t i = 0; i < slots.size(); ++i)
            slots[i] = 0x1000 + 32 * i;
        ASSERT_TRUE(bind_range_calendar(image, 0, layout, &tables, slots));
        const auto completion = range_completion_wait(tables.counters[0], 0);
        ASSERT_EQ(completion.read_cmd & CALENDAR_WAIT_TAG_MASK, CALENDAR_WAIT_NOTIFY);
        ASSERT_EQ(completion.target & CALENDAR_COUNT_MASK, 3 * clusters);
        if (sends) {
            ASSERT_FALSE(image.extras.empty());
            const auto sender = image.load<CalendarSpmdPeerExtra>(image.extras[0].offset);
            ASSERT_EQ(sender.target_count, 1U);
            EXPECT_EQ(sender.single_worker, 1U);
            const bool pruned_multicast = consumer_clusters.size() > 1;
            EXPECT_EQ(sender.completion.read_cmd, pruned_multicast ? completion.read_cmd : 0U);
            EXPECT_EQ(sender.completion.target, pruned_multicast ? completion.target : 0U);
            if (pruned_multicast) {
                RangeCalendarImage rebuilt;
                ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &rebuilt));
                Tables rebound;
                for (auto &slot : slots)
                    slot += 0x1000;
                ASSERT_TRUE(bind_range_calendar(rebuilt, 0, layout, &rebound, slots));
                const auto new_completion = range_completion_wait(rebound.counters[0], 0);
                const auto new_sender = rebuilt.load<CalendarSpmdPeerExtra>(rebuilt.extras[0].offset);
                EXPECT_EQ(new_sender.target_count, 1U);
                EXPECT_NE(new_completion.read_cmd, completion.read_cmd);
                EXPECT_EQ(new_sender.completion.read_cmd, new_completion.read_cmd);
                EXPECT_EQ(new_sender.completion.target, new_completion.target);
            }
        }
        uint32_t consumer_rows = 0;
        for (uint32_t i = 0; i < header.range_count; ++i) {
            const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
            for (uint32_t j = 0; j < range.row_count; ++j) {
                const uint32_t offset = range.rows_offset + j * sizeof(CalendarExecutionRow);
                const auto row = image.load<CalendarExecutionRow>(offset);
                const auto dispatch = image.load<CalendarDispatch>(
                    range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
                );
                const auto id =
                    image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset).task_id;
                const uint32_t role = row.flags & CALENDAR_EXEC_ROLE_MASK;
                if (id == 0) {
                    EXPECT_EQ(bool(row.flags & CALENDAR_EXEC_SYNC_START), sync_source);
                    EXPECT_EQ(bool(row.flags & CALENDAR_EXEC_SPMD_SEND), sends && role != 0);
                    EXPECT_EQ(
                        bool(row.flags & CALENDAR_EXEC_SPMD_DEFER_ONLY),
                        sends && sync_source && row.block_index == 1 && role == 1
                    );
                }
                if (id != 2) continue;
                ++consumer_rows;
                ASSERT_LT(row.block_index, consumer_clusters.size());
                ASSERT_NE(row.mix_delta, 0U);
                const auto join = image.load<CalendarLocalJoin>(offset + row.mix_delta);
                EXPECT_EQ(join.leader_lane, 0U);
                EXPECT_GT(join.arrive[0], 0U);
                EXPECT_GT(join.arrive[1], 0U);
                EXPECT_EQ(join.arrive[2], 0U);
                const bool adjacent = consumer_clusters[row.block_index] == 0;
                EXPECT_EQ(bool(row.flags & CALENDAR_EXEC_PACED_WAIT), role == 0 && adjacent);
                EXPECT_EQ(bool(row.flags & CALENDAR_EXEC_SPMD_WAIT), role == 0 && !adjacent);
                ASSERT_EQ(row.wait_count, role == 0 ? 1U : 0U);
                if (role == 0) {
                    const auto wait = image.load<CalendarWait>(range.binding_offset + dispatch.waits_offset);
                    EXPECT_EQ(wait.read_cmd, completion.read_cmd);
                    EXPECT_EQ(wait.target, completion.target);
                }
            }
        }
        EXPECT_EQ(consumer_rows, 2 * consumer_clusters.size());

        if (sends && sync_source) {
            // The independent CUBE row must be able to run before the remaining MIX workers retire.
            phases[0].tasks[0].barrier_resources_available = true;
            RangeCalendarImage with_barrier_resources;
            ASSERT_TRUE(
                build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &with_barrier_resources)
            );
            EXPECT_EQ(with_barrier_resources.barrier_count, 0U);
            EXPECT_EQ(with_barrier_resources.peer_spmd_wait_rows, image.peer_spmd_wait_rows);
            EXPECT_EQ(with_barrier_resources.peer_spmd_edges, image.peer_spmd_edges);
        }
    }
}

TEST(CalendarPhases, AdjacentMixLeaderPollsDoneAndKeepsItsLocalRendezvous) { check_mix_leader_handoff({0}); }

TEST(CalendarPhases, NonadjacentMixLeaderKeepsItsSingleTargetDmb) { check_mix_leader_handoff({1}); }

TEST(CalendarPhases, PruningToOneMixLeaderKeepsTheMulticastDoneThreshold) { check_mix_leader_handoff({0, 1}); }

TEST(CalendarPhases, SharedFanoutRebindsAddressesAndHandlesDifferentInitialTokens) {
    constexpr uint32_t clusters = 3;
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {}, {0}, {1}, {2}};
    auto tasks = cube_tasks(fanins);
    calendar_detail::PlacementState placement;
    placement.workers.resize(clusters * PLATFORM_CORES_PER_BLOCKDIM);
    for (uint32_t task = 0; task < tasks.size(); ++task) {
        tasks[task].block_num = 2;
        if (task < 3) {
            tasks[task].active_mask = 2;
            tasks[task].core_type_index = 1;
        }
        const uint32_t first = task < 3 ? 3 : task == 4 ? 1 : 0;
        const uint32_t second = task < 3 ? 4 : 2;
        placement.workers[first].push_back({{percounter_order_entry(task, 0, 2), CALENDAR_NO_JOIN}, 2 * task});
        placement.workers[second].push_back({{percounter_order_entry(task, 1, 2), CALENDAR_NO_JOIN}, 2 * task + 1});
    }
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(calendar_detail::pack(placement, phases[0].tasks, 12, plan.get()));
    const std::vector<RangeCalendarInput> inputs{{&phases[0], plan, false}};
    RangeCalendarImage image;
    const auto build = [&](RangeCalendarImage &target) {
        return build_range_calendar(inputs, {}, tasks.size(), clusters, &target);
    };
    const auto fanout_offset = [](const RangeCalendarImage &target, uint32_t sender) {
        return target.load<CalendarSpmdPeerExtra>(target.extras[sender].offset).fanout_offset;
    };
    ASSERT_TRUE(build(image));
    const auto offset = fanout_offset(image, 0);
    ASSERT_NE(offset, 0U);
    EXPECT_EQ(offset, fanout_offset(image, 2));
    EXPECT_NE(offset, fanout_offset(image, 1));
    auto *calendar = reinterpret_cast<CalendarRangeHeader *>(image.bytes.data());
    CalendarPeerEndpoint endpoints[clusters * PLATFORM_CORES_PER_BLOCKDIM] = {
        {0x100, UINT32_MAX, CALENDAR_PEER_SPMD_ENDPOINT},
        {0x200, UINT32_MAX, CALENDAR_PEER_SPMD_ENDPOINT},
        {0x300, UINT32_MAX, CALENDAR_PEER_SPMD_ENDPOINT}
    };
    const auto addresses = static_cast<uint32_t>(offset + sizeof(CalendarPeerFanout));
    ASSERT_TRUE(percounter_bind_peer_fanouts(*calendar, image.bytes.size(), endpoints));
    EXPECT_EQ(image.load<CalendarPeerFanout>(offset).common_token_base, uint64_t{UINT32_MAX});
    EXPECT_EQ(image.load<uint64_t>(addresses), 0x100U);
    EXPECT_EQ(image.load<uint64_t>(addresses + sizeof(uint64_t)), 0x300U);
    endpoints[2].address = 0x400;
    endpoints[2].token_base = 17;
    ASSERT_TRUE(percounter_bind_peer_fanouts(*calendar, image.bytes.size(), endpoints));
    EXPECT_EQ(image.load<CalendarPeerFanout>(offset).common_token_base, UINT64_MAX);
    EXPECT_EQ(image.load<uint64_t>(addresses + sizeof(uint64_t)), 0x400U);
    EXPECT_EQ(image.load<uint32_t>(addresses + 2 * sizeof(uint64_t) + sizeof(uint32_t)), 17U);
    RangeCalendarImage rebuilt;
    ASSERT_TRUE(build(rebuilt));
    const auto rebuilt_offset = fanout_offset(rebuilt, 0);
    ASSERT_NE(rebuilt_offset, 0U);
    EXPECT_EQ(rebuilt_offset, fanout_offset(rebuilt, 2));
    EXPECT_NE(rebuilt_offset, fanout_offset(rebuilt, 1));
    EXPECT_EQ(rebuilt.load<uint64_t>(rebuilt_offset + sizeof(CalendarPeerFanout) + sizeof(uint64_t)), 0U);
    endpoints[2].input_count = 0;
    EXPECT_FALSE(percounter_bind_peer_fanouts(*calendar, image.bytes.size(), endpoints));
}

TEST(CalendarPhases, MulticastBurstsCoverOnlySubscribedAddresses) {
    const auto check = [](const std::vector<uint64_t> &addresses, uint32_t expected) {
        std::vector<CalendarPeerBurst> bursts(addresses.size() / 4);
        const auto count = percounter_pack_peer_bursts(addresses.data(), addresses.size(), bursts.data());
        ASSERT_EQ(count, expected);
        if (!count) return;
        std::vector<uint64_t> actual;
        for (uint16_t i = 0; i < count; ++i) {
            for (uint32_t j = 0; j < bursts[i].targets; ++j)
                actual.push_back(bursts[i].start + uint64_t{j} * bursts[i].stride_bytes);
        }
        auto wanted = addresses;
        std::sort(wanted.begin(), wanted.end());
        std::sort(actual.begin(), actual.end());
        EXPECT_EQ(actual, wanted);
    };
    std::vector<uint64_t> pairs;
    for (uint64_t i = 0; i < 16; ++i) {
        pairs.push_back(0x100000 - 0x1000 * i);
        pairs.push_back(0x100100 - 0x1000 * i);
    }
    check(pairs, 2);
    pairs.push_back(0x1000060);
    check(pairs, 3);
    check({4, 8, 12, 16}, 1);
    check({4, 12, 28, 60}, 0);
    check({4, (1ULL << 32) + 4, (2ULL << 32) + 4, (3ULL << 32) + 4}, 0);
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

TEST(CalendarEvents, ScoresImmediateMixAcquireWithPeerEndpoints) {
    constexpr uint32_t clusters = 4;
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {2}};
    auto tasks = cube_tasks(fanins);
    tasks[0].active_mask = 7;
    tasks[0].is_mix = true;
    tasks[0].subtask_count = 3;
    tasks[0].block_num = clusters;
    tasks[0].barrier_resources_available = true;
    tasks[1].block_num = clusters;
    tasks[2].active_mask = 2;
    tasks[2].core_type_index = 1;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    const auto &phase = phases.front();
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, &plan, {.stable_mix_blocks = true}));
    using namespace range_calendar_detail;
    PreparedOrdinaryCalendar without_peer;
    ASSERT_TRUE(prepare_ordinary_calendar(phase, plan, clusters, without_peer));
    PreparedOrdinaryCalendar with_peer;
    ASSERT_TRUE(prepare_ordinary_calendar(phase, plan, clusters, with_peer, true));
    ASSERT_FALSE(with_peer.peers.endpoints.empty());
    ASSERT_NE(with_peer.row(plan.indices[0]).dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE, 0U);
    const std::vector<CalendarRowCost> work(plan.rows.size(), {1, 0});
    CalendarEventCosts timing;
    timing.row_prepare_cycles = 4;
    timing.barrier_exit_cycles = 20;
    uint64_t without_peer_cycles = 0;
    uint64_t with_peer_cycles = 0;
    ASSERT_TRUE(
        evaluate_calendar_protocol(phase, clusters, plan, work, timing, &without_peer_cycles, true, &without_peer)
    );
    ASSERT_TRUE(evaluate_calendar_protocol(phase, clusters, plan, work, timing, &with_peer_cycles, true, &with_peer));
    EXPECT_GT(with_peer_cycles, without_peer_cycles);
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

void expect_bound_graph_sink_commands(
    RangeCalendarImage &image, int32_t shell, std::initializer_list<uint32_t> sinks, bool shares_counter
) {
    struct Tables {
        PercounterControl control{};
        std::array<PercounterCounter, 5> counters{};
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
    shape.may_defer = true;
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{1, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    outer[1].graph_invocation = 0;
    outer[2].active_mask = 7;
    outer[2].is_mix = true;
    outer[2].subtask_count = 3;
    for (bool predicate : {false, true}) {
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
        const auto count = [&](Kind kind, uint32_t index) {
            return std::count_if(image.waits.begin(), image.waits.end(), [&](const auto &wait) {
                return wait.kind == kind && wait.index == index;
            });
        };
        EXPECT_EQ(count(Kind::PHASE_END, 0), 1);
        EXPECT_EQ(count(Kind::PHASE_END, 1), predicate ? 3 : 1);
        EXPECT_EQ(count(Kind::MATERIALIZED, 1), 3);
        const auto &shell = image.completion.tasks[1];
        const auto &sink = image.completion.tasks[outer.size()];
        EXPECT_EQ(shell.slot, sink.slot);
        EXPECT_EQ(shell.target, sink.target);
        EXPECT_EQ(shell.defer_bit, 0U);
        EXPECT_NE(sink.defer_bit, 0U);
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

TEST(CalendarPhases, SharesGraphRowsAndRelocatesBindingsPerInvocation) {
    constexpr uint32_t count = 17;
    HostGraphTemplate body;
    std::vector<BodyTaskShape> shapes(count, {1, false, false, 1, 1});
    shapes.back().may_defer = true;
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

TEST(CalendarPhases, UnifiedLoweringRemapsShellAndHeapDependencies) {
    HostGraphTemplate bodies[2];
    BodyTaskShape split[]{{1, false, false, 1, 1}, {2, false, false, 1, 1}, {1, false, false, 1, 1}};
    split[0].may_defer = true;
    const int32_t split_offsets[]{0, 0, 1, 1};
    const int32_t split_fanins[]{0};
    ASSERT_EQ(build_graph_template(split, 3, split_offsets, split_fanins, 1, 3, &bodies[0]).status, TemplateStatus::OK);

    BodyTaskShape join[]{{1, false, false, 1, 1}, {2, false, false, 1, 1}, {1, false, false, 1, 1}};
    join[1].may_defer = true;
    const int32_t join_offsets[]{0, 0, 0, 2};
    const int32_t join_fanins[]{0, 1};
    ASSERT_EQ(build_graph_template(join, 3, join_offsets, join_fanins, 2, 3, &bodies[1]).status, TemplateStatus::OK);

    const std::vector<std::vector<int32_t>> fanins{{}, {}, {0, 1, 1}, {}, {2, 3, 3}, {}};
    auto outer = cube_tasks(fanins);
    outer[0].inline_completed = true;
    // Invocation ranks need not be in shell order.
    outer[2].graph_invocation = 1;
    outer[3].graph_invocation = 0;
    outer[5].graph_invocation = 2;
    GraphInvocationInput invocations[]{{3, 1, 0x1000, 256}, {2, 0, 0x1000, 128}, {5, 1, 0x2000, 256}};
    const GraphPlanInput graphs{bodies, 2, invocations, 3};
    CalendarPhase phase;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    EXPECT_TRUE(phase.unified_graph);
    EXPECT_EQ(phase.task_ids, (std::vector<uint32_t>{1, 0, 1, 2, 0, 1, 2, 4, 0, 1, 2}));
    EXPECT_EQ(phase.task_invocations, (std::vector<int32_t>{-1, 1, 1, 1, 0, 0, 0, -1, 2, 2, 2}));
    EXPECT_EQ(phase.task_shells, (std::vector<int32_t>{-1, 2, 2, 2, 3, 3, 3, -1, 5, 5, 5}));
    EXPECT_EQ(phase.task_is_sink, (std::vector<uint8_t>{0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1}));
    EXPECT_EQ(phase.graph_sole_sinks, (std::vector<uint32_t>{6, UINT32_MAX, 10}));
    EXPECT_EQ(
        phase.fanins,
        (std::vector<std::vector<int32_t>>{{}, {0}, {1}, {0}, {2, 3}, {2, 3}, {4, 5}, {2, 3, 6}, {}, {}, {8, 9}})
    );
    EXPECT_TRUE(phase.tasks[1].may_defer);
    EXPECT_FALSE(phase.tasks[4].may_defer);
    EXPECT_TRUE(phase.tasks[5].may_defer);
    EXPECT_FALSE(phase.tasks[6].may_defer);
    EXPECT_FALSE(phase.tasks[8].may_defer);
    for (size_t i = 0; i < phase.tasks.size(); ++i) {
        EXPECT_EQ(phase.tasks[i].fanin_count, phase.fanins[i].size());
        EXPECT_EQ(phase.tasks[i].fanin_ids, phase.fanins[i].empty() ? nullptr : phase.fanins[i].data());
    }

    invocations[1].required_heap = 0;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    EXPECT_TRUE(phase.fanins[4].empty());
    EXPECT_TRUE(phase.fanins[5].empty());

    bodies[1].fanin_indices[0] = 2;
    EXPECT_FALSE(plan_unified_calendar_phase(outer, graphs, &phase));
    EXPECT_EQ(phase.graph_sole_sinks[0], 6U);
}

TEST(CalendarPhases, UnifiedImageIsolatesBindingsAndPredicates) {
    constexpr uint32_t count = PERCOUNTER_GRAPH_SLICE_TASKS + 1;
    HostGraphTemplate body;
    std::vector<BodyTaskShape> shapes(count, {1, false, false, 1, 1});
    shapes[0] = {3, false, false, 1, 2};
    shapes[1].has_predicate = true;
    shapes[2].has_predicate = true;
    std::vector<int32_t> offsets(count + 1, 0);
    ASSERT_EQ(
        build_graph_template(shapes.data(), count, offsets.data(), nullptr, 0, 3, &body).status, TemplateStatus::OK
    );
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {}, {}, {}};
    auto outer = cube_tasks(fanins);
    outer[1].graph_invocation = 0;
    outer[3].graph_invocation = 1;
    const GraphInvocationInput invocations[]{{1, 0}, {3, 0}};
    const GraphPlanInput graphs{&body, 1, invocations, 2};
    CalendarPhase phase;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, graphs, outer.size(), 1, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.graph_row_gates_count, image.dispatches.size());
    EXPECT_EQ(image.graph_shells, (std::vector<uint32_t>{1, 3}));
    EXPECT_EQ(image.phase_slot_count, 0U);
    const auto patch = [&](uint32_t task) {
        return image.load<CalendarDispatchPatch>(header.patch_offset + task * sizeof(CalendarDispatchPatch));
    };
    for (uint32_t rank = 0; rank < 2; ++rank) {
        const uint32_t base = static_cast<uint32_t>(outer.size()) + rank * count;
        EXPECT_EQ(patch(base).dispatch_offsets[0] % 64, 0U);
        EXPECT_EQ(patch(base + count - 1).dispatch_offsets[0] % 64, 0U);
        EXPECT_NE(patch(base + count - 2).dispatch_offsets[0] / 64, patch(base + count - 1).dispatch_offsets[0] / 64);
        for (uint32_t child : {1U, 2U}) {
            const auto extra = patch(base + child).predicate_extra_offset;
            ASSERT_NE(extra, 0U);
            EXPECT_EQ(extra % 64, 0U);
            for (const auto &other : image.extras)
                if (other.global_task != base + child) EXPECT_NE(other.offset / 64, extra / 64);
        }
        EXPECT_EQ(image.completion.tasks[invocations[rank].shell_task_id].slot, UINT32_MAX);
    }
    for (const auto &dispatch : image.dispatches) {
        if (dispatch.shell >= 0) continue;
        for (const auto &body_dispatch : image.dispatches)
            if (body_dispatch.shell >= 0) EXPECT_NE(dispatch.offset / 64, body_dispatch.offset / 64);
    }

    uint32_t rows = 0;
    for (uint32_t i = 0; i < header.range_count; ++i) {
        const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
        EXPECT_EQ(range.entry_wait_count, 0U);
        EXPECT_EQ(range.graph_shell_id, UINT32_MAX);
        EXPECT_EQ(range.phase_row_offset, 0U);
        EXPECT_EQ(range.binding_offset % 64, 0U);
        for (uint32_t j = 0; j < range.row_count; ++j) {
            const auto row = image.load<CalendarExecutionRow>(range.rows_offset + j * sizeof(CalendarExecutionRow));
            const auto dispatch = image.load<CalendarDispatch>(
                range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
            );
            const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
            const auto gate_index = range.graph_row_gate_index +
                                    calendar_dispatch_offset(row.dispatch_and_barriers) / sizeof(CalendarDispatch);
            ASSERT_LT(gate_index, header.graph_row_gates_count);
            const auto gate = image.load<CalendarGraphRowGate>(
                header.graph_row_gates_offset + gate_index * sizeof(CalendarGraphRowGate)
            );
            if (extra.shell_task_id < 0) {
                EXPECT_EQ(row.dispatch_and_barriers & CALENDAR_EXEC_GRAPH_BODY, 0U);
                EXPECT_EQ(gate.invocation_rank, UINT32_MAX);
                EXPECT_EQ(gate.need, 0U);
            } else {
                EXPECT_NE(row.dispatch_and_barriers & CALENDAR_EXEC_GRAPH_BODY, 0U);
                EXPECT_EQ(row.flags & CALENDAR_EXEC_SINK, 0);
                EXPECT_EQ(gate.invocation_rank, static_cast<uint32_t>(outer[extra.shell_task_id].graph_invocation));
                EXPECT_EQ(gate.need, extra.local_task_id < count - 1 ? count - 1 : count);
            }
            ++rows;
        }
    }
    EXPECT_EQ(rows, plan->rows.size());
}

TEST(CalendarPhases, DistributesUnpolledTasksAcrossActiveWorkers) {
    constexpr uint32_t clusters = 3;
    constexpr uint32_t task_count = 7;
    const std::vector<std::vector<int32_t>> fanins(task_count);
    auto tasks = cube_tasks(fanins);
    for (auto &t : tasks)
        t.may_defer = true;
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    ASSERT_EQ(phases.size(), 1U);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan.get()));

    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), clusters, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    std::vector<uint32_t> exit_tasks;
    for (uint32_t worker = 0; worker < header.worker_count; ++worker) {
        const auto first = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        const auto last = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
        if (worker >= clusters) {
            EXPECT_EQ(first, last);
            continue;
        }
        ASSERT_LT(first, last);
        for (uint32_t index = first; index < last; ++index) {
            const auto range = image.load<CalendarRange>(header.range_offset + index * sizeof(CalendarRange));
            EXPECT_EQ(range.exit_wait_count, index + 1 == last ? (worker == 0 ? 3U : 2U) : 0U);
            for (uint32_t wait = 0; wait < range.exit_wait_count; ++wait) {
                const auto offset = range.exit_wait_offset + wait * sizeof(CalendarWait);
                const auto patch = std::find_if(image.waits.begin(), image.waits.end(), [offset](const auto &entry) {
                    return entry.offset == offset;
                });
                ASSERT_NE(patch, image.waits.end());
                EXPECT_EQ(patch->kind, RangeCalendarImage::WaitKind::COMPLETION);
                exit_tasks.push_back(patch->index);
            }
        }
    }
    EXPECT_EQ(exit_tasks, (std::vector<uint32_t>{0, 3, 6, 1, 4, 2, 5}));
}

TEST(CalendarPhases, UnifiedImageFusesInternalProducersAndAliasesTheSoleSink) {
    constexpr uint32_t clusters = 2;
    const BodyTaskShape shapes[]{
        {1, false, false, 1, 1}, {1, false, false, 1, 1}, {1, false, false, 2, 2}, {1, false, false, 1, 1}
    };
    const int32_t offsets[]{0, 0, 0, 2, 3};
    const int32_t edges[]{0, 1, 2};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(shapes, 4, offsets, edges, 3, clusters * 3, &body).status, TemplateStatus::OK);

    const std::vector<std::vector<int32_t>> fanins{{}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    CalendarPhase phase;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, graphs, outer.size(), clusters, &image));
    ASSERT_EQ(image.fused_fanins.size(), 1U);
    const auto &fused = image.fused_fanins.front();
    EXPECT_EQ(fused.producer_count, 2U);
    EXPECT_EQ(fused.producers[0], 1U);
    EXPECT_EQ(fused.producers[1], 2U);
    EXPECT_EQ(image.completion.tasks[1].slot, UINT32_MAX);
    EXPECT_EQ(image.completion.tasks[2].slot, UINT32_MAX);
    EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_NE(image.completion.tasks[4].slot, UINT32_MAX);
    EXPECT_EQ(image.completion.tasks[4].target, 3U);
    for (const auto &wait : image.waits)
        if (wait.kind == RangeCalendarImage::WaitKind::COMPLETION) {
            EXPECT_NE(wait.index, fused.producers[0]);
            EXPECT_NE(wait.index, fused.producers[1]);
        }
}

TEST(CalendarPhases, UnifiedImageEmitsPeerAndSpmdHintsForGraphRows) {
    constexpr uint32_t clusters = 4;
    for (bool spmd : {false, true}) {
        const BodyTaskShape diamond[]{
            {1, false, false, 1, 1}, {2, false, false, 1, 1}, {2, false, false, 1, 1}, {1, false, false, 1, 1}
        };
        const BodyTaskShape chain[]{
            {2, false, false, clusters, clusters},
            {1, false, false, clusters, clusters},
            {2, true, false, clusters, clusters}
        };
        const int32_t diamond_offsets[]{0, 0, 1, 2, 4};
        const int32_t diamond_edges[]{0, 0, 1, 2};
        const int32_t chain_offsets[]{0, 0, 1, 2};
        const int32_t chain_edges[]{0, 1};
        HostGraphTemplate body;
        ASSERT_EQ(
            build_graph_template(
                spmd ? chain : diamond, spmd ? 3 : 4, spmd ? chain_offsets : diamond_offsets,
                spmd ? chain_edges : diamond_edges, spmd ? 2 : 4, clusters * 3, &body
            )
                .status,
            TemplateStatus::OK
        );
        const std::vector<std::vector<int32_t>> fanins{{}, {0}};
        auto outer = cube_tasks(fanins);
        outer[0].graph_invocation = 0;
        const GraphInvocationInput invocation{0, 0};
        const GraphPlanInput graphs{&body, 1, &invocation, 1};
        CalendarPhase phase;
        ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, graphs, outer.size(), clusters, &image));
        if (spmd) {
            EXPECT_GE(image.peer_spmd_edges, 1U);
            EXPECT_GE(image.peer_spmd_wait_rows, 1U);
        } else {
            EXPECT_EQ(image.peer_double_waits, 1U);
        }
        const auto header = image.load<CalendarRangeHeader>(0);
        bool found = false;
        for (uint32_t i = 0; i < header.range_count; ++i) {
            const auto range = image.load<CalendarRange>(header.range_offset + i * sizeof(CalendarRange));
            for (uint32_t j = 0; j < range.row_count; ++j) {
                const auto row = image.load<CalendarExecutionRow>(range.rows_offset + j * sizeof(CalendarExecutionRow));
                if ((row.dispatch_and_barriers & CALENDAR_EXEC_GRAPH_BODY) != 0) {
                    EXPECT_EQ(row.flags & CALENDAR_EXEC_SINK, 0);
                    found |= (row.flags & (spmd ? CALENDAR_EXEC_SPMD_WAIT : CALENDAR_EXEC_PEER)) != 0;
                }
            }
        }
        EXPECT_TRUE(found);
    }
}

TEST(CalendarPhases, UnifiedOuterSinkMultiSinkGraphUsesDirectBodySinksAndPlainCalls) {
    constexpr uint32_t clusters = 2;
    HostGraphTemplate body;
    const BodyTaskShape shapes[]{{1, false, false, 1, 1}, {1, false, false, 1, 1}};
    const int32_t offsets[]{0, 0, 0};
    ASSERT_EQ(build_graph_template(shapes, 2, offsets, nullptr, 0, clusters * 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    const std::vector<std::vector<int32_t>> fanins{{}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    CalendarPhase phase;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, graphs, outer.size(), clusters, &image));
    EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_NE(image.completion.tasks[1].slot, UINT32_MAX);
    EXPECT_NE(image.completion.tasks[2].slot, UINT32_MAX);
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_GT(header.range_count, 0U);
    const auto range = image.load<CalendarRange>(header.range_offset);
    EXPECT_NE(range.flags & CALENDAR_RANGE_PLAIN_CALLS, 0U);
    for (const auto &patch : image.extras)
        EXPECT_FALSE(patch.shell_completion);
    PercounterLayout layout{};
    GraphLayoutInput graph_layout{2, 1, sizeof(PercounterGraphTemplate)};
    ASSERT_TRUE(plan_layout(outer.size(), 3, &layout, clusters, 0, graph_layout, 0, 0, false, 0));
    std::vector<std::byte> storage(static_cast<size_t>(layout.upload_size));
    ASSERT_TRUE(build_tables(outer, layout, storage.data(), ExternalAddresses{}, graphs, true));
    const auto *control = region_at<PercounterControl>(storage.data(), layout.control_offset);
    const auto *sinks = region_at<uint64_t>(storage.data(), layout.sinks_offset);
    ASSERT_EQ(control->sink_count, 2U);
    EXPECT_EQ(sinks[0], 1U);
    EXPECT_EQ(sinks[1], 2U);
}

TEST(CalendarPhases, UnifiedPhaseFoldsInteriorGraphBodyDependencyTasksAndEnablesPlainCalls) {
    HostGraphTemplate body{};
    body.tasks.resize(4);
    for (uint32_t i : {0U, 2U, 3U}) {
        body.tasks[i].active_mask = 2U;
        body.tasks[i].block_num = 1;
        body.tasks[i].subtask_total = 1;
    }
    // Task 1 is a dependency-only control join inside the Graph body with two consumers.
    body.tasks[1].active_mask = 0;
    body.tasks[1].block_num = 1;
    body.tasks[1].subtask_total = 1;
    body.tasks[2].sink = true;
    body.tasks[3].sink = true;
    body.sink_subtask_total = 2;
    body.fanin_offsets = {0, 0, 1, 2, 3};
    body.fanin_indices = {0, 1, 1};

    std::vector<TaskInput> outer(3);
    outer[0].core_type_index = 1;
    outer[0].active_mask = 2U;
    outer[1].graph_invocation = 0;
    const int32_t shell_fanin[] = {0};
    outer[1].fanin_count = 1;
    outer[1].fanin_ids = shell_fanin;
    outer[2].core_type_index = 1;
    outer[2].active_mask = 2U;
    const int32_t consumer_fanin[] = {1};
    outer[2].fanin_count = 1;
    outer[2].fanin_ids = consumer_fanin;

    const GraphInvocationInput invocation{1, 0, 0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    CalendarPhase phase;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    // Outer 0, body {0, 2, 3} (body 1 folded), outer 2 => 5 tasks.
    ASSERT_EQ(phase.tasks.size(), 5U);
    for (const auto &task : phase.tasks) {
        EXPECT_NE(task.active_mask, 0U);
    }
    // Body sinks 2 and 3 (unified indices 2 and 3) now depend directly on body 0 (unified index 1).
    EXPECT_EQ(phase.fanins[2], (std::vector<int32_t>{1}));
    EXPECT_EQ(phase.fanins[3], (std::vector<int32_t>{1}));
    EXPECT_EQ(phase.graph_body_sizes, (std::vector<uint32_t>{4U}));

    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, graphs, outer.size(), 1, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_GT(header.range_count, 0U);
    const auto first_range = image.load<CalendarRange>(header.range_offset);
    EXPECT_NE(first_range.flags & CALENDAR_RANGE_PLAIN_CALLS, 0U);
    EXPECT_EQ(header.graph_row_gates_count, image.dispatches.size());
}

TEST(CalendarPhases, UnifiedInteriorMultiSinkGraphElidesShellCreditsAndEnablesPlainCalls) {
    constexpr uint32_t clusters = 2;
    HostGraphTemplate body;
    const BodyTaskShape shapes[]{{1, false, false, 1, 1}, {1, false, false, 1, 1}};
    const int32_t offsets[]{0, 0, 0};
    ASSERT_EQ(build_graph_template(shapes, 2, offsets, nullptr, 0, clusters * 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    outer[1].block_num = clusters;
    CalendarPhase phase;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
    ASSERT_TRUE(plan->waits.summarized_fanins[2]);
    EXPECT_EQ(plan->waits.fused_fanin_credits[2], 2U);
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, graphs, outer.size(), clusters, &image));
    EXPECT_EQ(image.fused_fanins.size(), 1U);
    EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_GT(header.range_count, 0U);
    const auto range = image.load<CalendarRange>(header.range_offset);
    EXPECT_NE(range.flags & CALENDAR_RANGE_PLAIN_CALLS, 0U);
    for (const auto &patch : image.extras) {
        if (patch.shell == 0) EXPECT_FALSE(patch.shell_completion);
    }
}

TEST(CalendarPhases, UnifiedGraphSinkSharesInputsAcrossTheShellBoundary) {
    HostGraphTemplate body;
    const BodyTaskShape shape{1, false, false, 1, 1, {17, UINT16_MAX, UINT16_MAX}};
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(build_graph_template(&shape, 1, offsets, nullptr, 0, 3, &body).status, TemplateStatus::OK);
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput graphs{&body, 1, &invocation, 1};
    const std::vector<std::vector<int32_t>> fanins{{}, {0}};
    auto outer = cube_tasks(fanins);
    outer[0].graph_invocation = 0;
    outer[1].active_mask = 2;
    outer[1].core_type_index = 1;
    outer[1].block_num = 4;
    CalendarPhase phase;
    ASSERT_TRUE(plan_unified_calendar_phase(outer, graphs, &phase));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    std::array<SchedulerTaskMetadata, 2> pmu{};
    pmu[1].kernel_ids[1] = 23;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, graphs, outer.size(), 1, &image, pmu.data(), false));
    ASSERT_TRUE(image.uses_cluster_input_share);
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.range_count, 3U);
    const auto cube = image.load<CalendarRange>(header.range_offset);
    const auto owner = image.load<CalendarRange>(header.range_offset + sizeof(CalendarRange));
    const auto follower = image.load<CalendarRange>(header.range_offset + 2 * sizeof(CalendarRange));
    const auto owner_row = image.load<CalendarExecutionRow>(owner.rows_offset);
    const auto follower_row = image.load<CalendarExecutionRow>(follower.rows_offset);
    EXPECT_NE(owner_row.flags & CALENDAR_EXEC_INPUT_OWNER, 0);
    EXPECT_NE(follower_row.flags & CALENDAR_EXEC_INPUT_FOLLOWER, 0);
    EXPECT_EQ(owner.sequence_base + owner.phase_row_offset + 1, follower.sequence_base + follower_row.mix_delta);
    EXPECT_EQ(image.load<CalendarPmuCell>(cube.pmu_offset).kernel_id, 17);
    EXPECT_EQ(image.load<CalendarPmuCell>(owner.pmu_offset).kernel_id, 23);
    EXPECT_EQ(image.completion.tasks[0].slot, UINT32_MAX);
    for (const auto &patch : image.extras) {
        if (patch.global_task == 2 && patch.shell == 0) EXPECT_FALSE(patch.shell_completion);
    }
}

TEST(CalendarPhases, UnifiedBoundaryEdgeBudgetFallsBackToMultiPhase) {
    HostGraphTemplate wide{};
    constexpr uint32_t kWidth = 1024;
    wide.tasks.resize(kWidth);
    wide.fanin_offsets.assign(kWidth + 1, 0);
    wide.sink_subtask_total = kWidth;
    for (uint32_t i = 0; i < kWidth; ++i) {
        wide.tasks[i].active_mask = 1U;
        wide.tasks[i].block_num = 1;
        wide.tasks[i].subtask_total = 1;
        wide.tasks[i].sink = true;
    }

    // Case 1: explicit shell dependency across 1024 sinks x 1024 entries = 1,048,576 edges.
    {
        const int32_t dep[] = {0};
        TaskInput g0{};
        g0.graph_invocation = 0;
        TaskInput g1{};
        g1.graph_invocation = 1;
        g1.fanin_ids = dep;
        g1.fanin_count = 1;
        const std::vector<TaskInput> outer{g0, g1};
        const std::array<GraphInvocationInput, 2> invocations{
            GraphInvocationInput{0, 0, 0, 0},
            GraphInvocationInput{1, 0, 0, 0},
        };
        const GraphPlanInput graphs{&wide, 1, invocations.data(), invocations.size()};
        CalendarPhase unified{};
        EXPECT_FALSE(plan_unified_calendar_phase(outer, graphs, &unified));
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
        EXPECT_EQ(phases.size(), 2U);
    }

    // Case 2: shared packed_buffer_base heap reuse across 1024 sinks x 1024 entries.
    {
        TaskInput g0{};
        g0.graph_invocation = 0;
        TaskInput g1{};
        g1.graph_invocation = 1;
        const std::vector<TaskInput> outer{g0, g1};
        const std::array<GraphInvocationInput, 2> invocations{
            GraphInvocationInput{0, 0, 0x1000, 64},
            GraphInvocationInput{1, 0, 0x1000, 64},
        };
        const GraphPlanInput graphs{&wide, 1, invocations.data(), invocations.size()};
        CalendarPhase unified{};
        EXPECT_FALSE(plan_unified_calendar_phase(outer, graphs, &unified));
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
        EXPECT_EQ(phases.size(), 2U);
    }
}

}  // namespace

TEST(GraphCalendarCache, TrainsUnifiedPlanNormallyWithLongSample) {
    CalendarTraining training{};
    training.cache = std::make_shared<CalendarCache>();
    training.key = {static_cast<uint64_t>(CalendarKeyKind::UNIFIED_GRAPH), 0};
    training.cluster_count = 1;
    CalendarPhase phase{};
    phase.unified_graph = true;
    phase.task_ids = {0};
    phase.task_invocations = {-1};
    TaskInput input{};
    input.active_mask = 1U;
    input.block_num = 1;
    input.subtask_count = 1;
    phase.tasks = {input};
    phase.fanins = {{}};
    training.copy_phase(phase);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(training.tasks, training.cluster_count, {}, plan.get()));
    ASSERT_EQ(plan->logical_row_by_packed.size(), 1U);
    training.baseline = plan;

    HostApiOps ops{};
    ops.copy_from_device = [](void *, void *dest, const void *source, size_t size) {
        std::memcpy(dest, source, size);
        return 0;
    };
    const HostApi api(nullptr, 0, 0, 0, &ops);
    const CalendarTiming sample{1, 1 + PLATFORM_PROF_SYS_CNT_FREQ / 1000, 0, 0};
    training.finish(api, &sample);
    ASSERT_EQ(training.cache->plans.count(training.key), 1U);
    EXPECT_EQ(training.cache->plans.at(training.key), plan);
}

}  // namespace simpler::percounter
