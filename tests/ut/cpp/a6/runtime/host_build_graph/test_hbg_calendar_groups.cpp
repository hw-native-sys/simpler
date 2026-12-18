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

#include "calendar_image.h"
#include "calendar_plan.h"
#include "scheduler/scheduler_topology.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace {
using namespace simpler::percounter;
constexpr uint32_t CLUSTERS = 54;
static_assert(PLATFORM_CALENDAR_GROUPS == 32 && PLATFORM_CORES_PER_BLOCKDIM == 2);

TaskInput task(uint32_t mask, int blocks, const int32_t *parents = nullptr, int count = 0) {
    TaskInput t{};
    t.active_mask = mask;
    t.core_type_index = mask == 2;
    t.subtask_count = __builtin_popcount(mask);
    t.is_mix = t.subtask_count == 2;
    t.block_num = blocks;
    t.fanin_ids = parents;
    t.fanin_count = count;
    t.barrier_resources_available = true;
    return t;
}

struct Image {
    RangeCalendarImage calendar;
    struct State {
        PercounterControl control{};
        PercounterCounter counters[PLATFORM_CALENDAR_GROUPS + 1]{};
    } state;

    bool plan(const std::vector<TaskInput> &tasks) {
        std::vector<CalendarPhase> phases;
        if (!plan_calendar_phases(tasks, {}, &phases) || phases.size() != 1) return false;
        auto plan = std::make_shared<CalendarPlan>();
        return build_static_calendar(phases[0].tasks, CLUSTERS, {}, plan.get()) &&
               build_range_calendar({{&phases[0], plan, false}}, {}, tasks.size(), CLUSTERS, &calendar);
    }

    bool bind(uint64_t graph_progress = 0) {
        PercounterLayout layout{};
        layout.task_count = calendar.completion.tasks.size();
        if (layout.task_count > std::size(state.counters)) return false;
        layout.counters_offset = offsetof(State, counters);
        std::vector<uint64_t> progress;
        for (uint32_t i = 0; i < calendar.completion.slot_count; ++i)
            progress.push_back(0x1000 + i * sizeof(CalendarExitProgress));
        if (graph_progress) progress.push_back(graph_progress);
        return bind_range_calendar(calendar, layout, &state, progress);
    }
};

TEST(CalendarGroups, WorkerCoordinatesMatchPlacementForPartialAndFullLaunches) {
    for (const int clusters : {1, 8, 54}) {
        SchedulerClusterCoordinate coordinate{};
        for (int worker = 0; worker < 2 * clusters; ++worker) {
            const bool cube = worker < clusters;
            ASSERT_TRUE(scheduler_cluster_coordinate_from_worker(worker, cube, clusters, &coordinate));
            EXPECT_EQ(coordinate.cluster_index, static_cast<int>(calendar_detail::worker_cluster(clusters, worker)));
            EXPECT_EQ(coordinate.cluster_lane, cube ? 0 : 1);
            EXPECT_FALSE(scheduler_cluster_coordinate_from_worker(worker, !cube, clusters, &coordinate));
        }
        EXPECT_FALSE(scheduler_cluster_coordinate_from_worker(2 * clusters, false, clusters, &coordinate));
    }
    Image image;
    EXPECT_FALSE(image.plan({task(4, 1)}));
    EXPECT_FALSE(image.plan({task(5, 1)}));
}

TEST(CalendarGroups, MixedChainKeepsHardwareBarriersAndOnlyCreditsTheExit) {
    const int32_t parents[] = {0, 1, 2, 3, 4};
    Image image;
    ASSERT_TRUE(image.plan(
        {task(1, 54), task(3, 54, parents, 1), task(2, 54, parents + 1, 1), task(3, 54, parents + 2, 1),
         task(3, 1, parents + 3, 1), task(3, 54, parents + 4, 1)}
    ));
    ASSERT_TRUE(image.bind());
    const auto &calendar = image.calendar;
    EXPECT_EQ(calendar.barrier_count, 5U);
    EXPECT_EQ(image.state.control.completion_groups, 1U);
    for (const auto &patch : calendar.dispatches) {
        const auto row = calendar.load<CalendarDispatch>(patch.offset);
        EXPECT_EQ(row.done_add_cmd, patch.global_task == 5 ? 1U : 0U);
    }
    ASSERT_EQ(calendar.waits.size(), 1U);
    const auto exit = calendar.load<CalendarWait>(calendar.waits.front().offset);
    EXPECT_EQ(exit.target, (1ULL << 32) | 108);
    EXPECT_EQ(exit.read_cmd, image.state.counters[5].completion_notify_address);
}

TEST(CalendarGroups, IndependentParentsHaveDistinctGroupsAndRetainThresholdsForBothConsumers) {
    const int32_t parents[] = {0, 1};
    Image image;
    ASSERT_TRUE(image.plan({task(1, 5), task(2, 65), task(3, 4, parents, 2), task(1, 3, parents, 2)}));
    ASSERT_TRUE(image.bind());
    const auto &calendar = image.calendar;
    const auto &tasks = calendar.completion.tasks;
    EXPECT_NE(tasks[0].slot, tasks[1].slot);
    EXPECT_EQ(tasks[0].target, 5U);
    EXPECT_EQ(tasks[1].target, 65U);
    std::array<unsigned, 4> seen{};
    for (const auto &patch : calendar.waits) {
        ASSERT_EQ(patch.kind, RangeCalendarImage::WaitKind::COMPLETION);
        ASSERT_LT(patch.index, seen.size());
        const auto wait = calendar.load<CalendarWait>(patch.offset);
        const auto &parent = tasks[patch.index];
        EXPECT_EQ(wait.target >> 32, parent.slot + 1);
        EXPECT_EQ(static_cast<uint32_t>(wait.target), parent.target);
        ++seen[patch.index];
    }
    EXPECT_GE(seen[0], 2U);
    EXPECT_GE(seen[1], 2U);
    for (const auto &patch : calendar.dispatches) {
        const auto slot = tasks[patch.global_task].slot;
        for (uint32_t i = 0; i < CALENDAR_DISPATCH_REPLICAS; ++i) {
            const auto dispatch = calendar.load<CalendarDispatch>(patch.offset + i * patch.replica_stride);
            EXPECT_EQ(dispatch.done_add_cmd, slot + 1);
        }
    }
}

TEST(CalendarGroups, SerialTasksAccumulateAndRejectInvalidWaits) {
    const int32_t parents[] = {0, 1};
    Image image;
    // Partial-wave HWTS can remove these waits. Isolate the cumulative group protocol.
    std::vector<TaskInput> tasks{task(2, 64), task(1, 32, parents, 1), task(2, 64, parents + 1, 1)};
    for (auto &input : tasks)
        input.barrier_resources_available = false;
    ASSERT_TRUE(image.plan(tasks));
    ASSERT_TRUE(image.bind());
    auto &plan = image.calendar.completion;
    EXPECT_EQ(plan.slot_count, 1U);
    EXPECT_EQ(plan.tasks[0].target, 64U);
    EXPECT_EQ(plan.tasks[1].target, 96U);
    EXPECT_EQ(plan.tasks[2].target, 160U);
    plan.tasks[0].target = 0;
    EXPECT_FALSE(image.bind());
}

TEST(CalendarGroups, PredicateKeepsAnObservableCompletionForItsConsumer) {
    const int32_t parents[] = {0, 1, 2};
    std::vector<TaskInput> tasks{task(1, 1), task(1, 1), task(1, 1, parents, 2), task(1, 1, parents + 2, 1)};
    tasks[2].has_predicate = true;
    Image image;
    ASSERT_TRUE(image.plan(tasks));
    image.state.counters[2].predicate_address = 0x8000;
    ASSERT_TRUE(image.bind());
    const auto &calendar = image.calendar;
    bool found = false;
    for (const auto &patch : calendar.dispatches) {
        if (patch.global_task != 2) continue;
        found = true;
        const auto row = calendar.load<CalendarDispatch>(patch.offset);
        EXPECT_EQ(calendar.load<CalendarExecutionExtra>(row.extra_offset).predicate_address, 0x8000U);
        EXPECT_NE(row.done_add_cmd, 0U);
    }
    ASSERT_TRUE(found);
    EXPECT_TRUE(std::any_of(calendar.waits.begin(), calendar.waits.end(), [](const auto &wait) {
        return wait.index == 2;
    }));
}

TEST(CalendarGroups, GraphBoundariesUseSeparateProgressAndPreserveBodyBindings) {
    const int32_t parents[] = {0, 1, 2};
    std::vector<TaskInput> outer{task(2, 1), {}, {}, task(2, 1, parents + 2, 1)};
    const GraphInvocationInput invocations[] = {{1, 0}, {2, 0}};
    for (int i = 0; i < 2; ++i) {
        outer[i + 1].graph_invocation = i;
        outer[i + 1].fanin_ids = parents + i;
        outer[i + 1].fanin_count = 1;
    }
    HostGraphTemplate body{};
    body.tasks = {{1, 2, 1, false, false, false}, {1, 2, 1, false, true, false}};
    body.fanin_offsets = {0, 0, 1};
    body.fanin_indices = {0};
    const GraphPlanInput graph{&body, 1, invocations, 2};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
    ASSERT_EQ(phases.size(), 4U);
    std::vector<RangeCalendarInput> ranges;
    for (auto &phase : phases) {
        auto plan = std::make_shared<CalendarPlan>();
        for (auto &input : phase.tasks)
            input.barrier_resources_available = false;
        ASSERT_TRUE(build_static_calendar(phase.tasks, CLUSTERS, {}, plan.get()));
        ranges.push_back({&phase, plan, false});
    }
    Image image;
    auto &calendar = image.calendar;
    ASSERT_TRUE(build_range_calendar(ranges, graph, outer.size(), CLUSTERS, &calendar));
    ASSERT_EQ(calendar.completion.slot_count, 1U);
    EXPECT_FALSE(image.bind());
    EXPECT_FALSE(image.bind(0x2001));
    ASSERT_TRUE(image.bind(0x2000));
    const auto header = calendar.load<CalendarRangeHeader>(0);
    EXPECT_EQ(header.boundary_count, 3U);
    EXPECT_EQ(header.progress_notify, 0x2000U);
    EXPECT_EQ(header.notify_slots_count, 2U);
    EXPECT_EQ(calendar.load<uint64_t>(header.notify_slots_offset + sizeof(uint64_t)), header.progress_notify);
    EXPECT_EQ(image.state.control.completion_groups, 1U);
    ASSERT_EQ(calendar.waits.size(), 2U);
    for (size_t i = 0; i < calendar.waits.size(); ++i) {
        const auto wait = calendar.load<CalendarWait>(calendar.waits[i].offset);
        EXPECT_EQ(wait.target, (1ULL << 32) + i + 1);
        EXPECT_NE(wait.read_cmd, header.progress_notify);
    }
    unsigned children = 0;
    for (const auto &patch : calendar.dispatches) {
        if (!patch.graph_body) continue;
        ++children;
        const auto row = calendar.load<CalendarDispatch>(patch.offset);
        EXPECT_EQ(row.done_add_cmd, calendar.barrier_only_completion[patch.global_task] ? 0U : 1U);
    }
    EXPECT_EQ(children, 4U);
}

TEST(CalendarGroups, IndependentChainsBindDistinctGroupsUpToCapacity) {
    for (const auto count : {29U, PLATFORM_CALENDAR_GROUPS}) {
        SCOPED_TRACE(count);
        Image image;
        ASSERT_TRUE(image.plan(std::vector<TaskInput>(count, task(1, 1))));
        ASSERT_EQ(image.calendar.completion.slot_count, count);
        ASSERT_TRUE(image.bind());
        EXPECT_EQ(image.state.control.completion_groups, count);
        std::array<bool, PLATFORM_CALENDAR_GROUPS> seen{};
        ASSERT_EQ(image.calendar.dispatches.size(), count);
        for (const auto &patch : image.calendar.dispatches) {
            const auto command = image.calendar.load<CalendarDispatch>(patch.offset).done_add_cmd;
            ASSERT_GT(command, 0U);
            ASSERT_LE(command, count);
            EXPECT_FALSE(seen[command - 1]);
            seen[command - 1] = true;
        }
    }
}

TEST(CalendarGroups, TooManyIndependentChainsFailBinding) {
    Image image;
    ASSERT_TRUE(image.plan(std::vector<TaskInput>(PLATFORM_CALENDAR_GROUPS + 1, task(1, 1))));
    ASSERT_EQ(image.calendar.completion.slot_count, PLATFORM_CALENDAR_GROUPS + 1);
    EXPECT_FALSE(image.bind());
}
}  // namespace
