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

#include <memory>

#include "scheduler/scheduler_context.h"

// One tick per read makes nested timing visible without wall-clock assumptions.
uint64_t get_sys_cnt_aicpu() {
    static uint64_t ticks = 0;
    return ++ticks;
}

class SchedulerContextTestPeer {
public:
    static void check_handoff(SchedulerContext &context, SchedulerState &scheduler, int owners) {
        context.sched_ = &scheduler;
        context.aic_count_ = 2;
        context.active_sched_threads_ = owners;
        context.chip_swimlane_level_ = ChipSwimlaneLevel::SCHED_PHASES;
        auto &counts = context.sched_chip_swimlane_[0];
        auto &queue = scheduler.ready_queues[static_cast<int>(ResourceShape::MIX)];
        ChipTaskSlotState ordinary{};
        ordinary.active_mask = LaneMask::all();
        ordinary.logical_block_num = 2;
        CapturedReadySlot head;
        ASSERT_TRUE(queue.push_mix(&ordinary));
        ASSERT_EQ(context.pop_ready_tasks_batch(scheduler.ready_queues, ResourceShape::MIX, 0, &head, 1), 1);
        ASSERT_EQ(head.ptr(), &ordinary);
        const uint64_t dispatch_pop = counts.sched_dispatch_pop_cycle;
        ASSERT_GT(dispatch_pop, 0u);
        ASSERT_GT(scheduler_get_profiling(0).pop_atomic_count, 0u);
        ASSERT_EQ(counts.pop_hit, 1u);

        scheduler.ready_full_mix_count.store(1);
        if (owners > 1) context.drain_state_.sync_start_pending.store(2);

        EXPECT_FALSE(context.try_handoff_ready_mix());
        EXPECT_EQ(counts.pop_hit, 1u);
        EXPECT_EQ(counts.pop_miss, 1u);
        EXPECT_EQ(counts.sched_dispatch_pop_cycle, dispatch_pop);

        ASSERT_TRUE(queue.push_mix(&ordinary));
        ASSERT_TRUE(context.try_handoff_ready_mix());
        EXPECT_EQ(counts.pop_hit, 2u);
        EXPECT_EQ(counts.pop_miss, 1u);
        EXPECT_EQ(counts.sched_dispatch_pop_cycle, dispatch_pop);
        const auto handoff = scheduler_get_profiling(0);
        EXPECT_EQ(handoff.pop_wait_cycle, 0u);
        EXPECT_EQ(handoff.pop_atomic_count, 0u);
        EXPECT_EQ(counts.phase_dispatch_count, 0u);
        EXPECT_EQ(context.drain_state_.pending_task.load(), &ordinary);
        EXPECT_EQ(scheduler.ready_full_mix_count.load(), 1u);
    }
};

class HandoffPopCounters : public testing::TestWithParam<int> {};

TEST_P(HandoffPopCounters, CountsHitsAndMissesWithoutChargingDispatchPop) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    ChipReadyQueueSlot cells[2]{};
    auto &queue = scheduler->ready_queues[static_cast<int>(ResourceShape::MIX)];
    queue.capacity = 2;
    queue.mask = 1;
    queue.slots = cells;
    queue.mixed_lanes.reset();
    cells[0].sequence.store(0);
    cells[1].sequence.store(1);
    SchedulerContextTestPeer::check_handoff(*context, *scheduler, GetParam());
}

INSTANTIATE_TEST_SUITE_P(SchedulerOwners, HandoffPopCounters, testing::Values(1, 2));
