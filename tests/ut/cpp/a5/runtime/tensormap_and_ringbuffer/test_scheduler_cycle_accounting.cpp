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

#include <cstdint>
#include <memory>

#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "callable.h"
#include "runtime.h"
#include "runtime_core.h"
#include "scheduler/scheduler_context.h"
#include "support/shared_memory_fixture.h"

class SchedulerDispatchTestPeer {
public:
    static void bind(
        SchedulerContext &context, SchedulerState &scheduler, RuntimeContext &runtime, ChipSwimlaneLevel level,
        uint64_t *callables, ChipTaskSlotState &running, uint32_t *condition
    ) {
        context.sched_ = &scheduler;
        context.rt_ = &runtime;
        context.active_sched_threads_ = 1;
        context.func_id_to_addr_ = callables;
        context.func_id_to_addr_count_ = 1;
        context.chip_swimlane_level_ = level;
        scheduler.core_publications = &context.core_publications_;
        auto &tracker = context.core_trackers_[0];
        tracker.init(1);
        tracker.set_cluster(0, 0, 1, 2);
        tracker.change_core_state(0);
        for (int i = 0; i < 3; ++i) {
            auto &core = context.core_exec_states_[i];
            core = {};
            core.reg_addr = i + 1;
            core.running_reg_task_id = AICPU_TASK_INVALID;
            core.pending_reg_task_id = AICPU_TASK_INVALID;
        }
        auto &core = context.core_exec_states_[0];
        core.running_slot_state = &running;
        core.dispatch_seq = 1;
        core.running_reg_task_id = 1;
        core.cond_ptr = condition;
    }

    static void stop(SchedulerContext &context) { context.completed_.store(true, std::memory_order_release); }
};

namespace {
struct Trace {
    SchedulerContext *context;
    uint64_t ticks;
    uint64_t at_probe;
    uint64_t at_publish;
    uint64_t async_start;
    uint64_t async_end;
    uint64_t dispatch_start;
};

Trace trace{};
}  // namespace

// The first clock sample after DATA_MAIN_BASE lets this iteration finish before the next poll.
uint64_t get_sys_cnt_aicpu() {
    if (trace.at_publish != 0 && trace.context != nullptr) {
        SchedulerDispatchTestPeer::stop(*trace.context);
        trace.context = nullptr;
    }
    return ++trace.ticks;
}

uint32_t reg_load_acquire(const volatile uint32_t *p) {
    trace.at_probe = trace.ticks;
    return *p;
}

uint64_t inner_get_deinit_timeout_ticks() { return 10 * PLATFORM_PROF_SYS_CNT_FREQ; }

uint64_t read_reg(uint64_t address, RegId reg) { return reg_load_acquire(get_reg_ptr(address, reg)); }

void write_reg(uint64_t, RegId reg, uint64_t) {
    if (reg == RegId::DATA_MAIN_BASE) trace.at_publish = trace.ticks;
}

void chip_swimlane_aicpu_record_sched_phase(
    int, SchedPhaseKind kind, uint64_t start, uint64_t end, uint32_t, uint32_t tasks, uint32_t, uint32_t,
    const int16_t *, const int16_t *
) {
    EXPECT_NE(kind, SchedPhaseKind::Complete);
    if (kind == SchedPhaseKind::AsyncPoll) {
        EXPECT_EQ(tasks, 0u);
        trace.async_start = start;
        trace.async_end = end;
    }
    if (kind == SchedPhaseKind::Dispatch && tasks > 0) trace.dispatch_start = start;
}

void chip_swimlane_aicpu_on_aicore_dispatch(int, int, uint32_t) {}
void chip_swimlane_aicpu_on_aicore_ack(int, int, uint32_t) {}
void chip_swimlane_aicpu_flush(int, const int *, int) {}
void chip_swimlane_aicpu_flush_sched_phase_buffer(int) {}
void chip_swimlane_aicpu_record_task_phase(int, SchedPhaseKind, uint64_t, uint64_t, uint32_t, TaskId, uint32_t) {}
int chip_swimlane_aicpu_complete_task(int, int, uint32_t, uint64_t, uint64_t) { return 0; }

namespace {
class SchedulerCycleAccounting : public testing::Test {
protected:
    void TearDown() override { trace = {}; }

    void run_iteration(ChipSwimlaneLevel level) {
        DeviceArena shared_arena, scheduler_arena;
        auto *shared = simpler::ut::make_shared_memory(shared_arena, 16, 4096);
        ASSERT_NE(shared, nullptr);
        auto scheduler = std::make_unique<SchedulerState>();
        auto layout = SchedulerState::reserve_layout(scheduler_arena, 128);
        ASSERT_NE(scheduler_arena.commit(), nullptr);
        ASSERT_TRUE(scheduler->init_data_from_layout(layout, scheduler_arena, shared->header));
        scheduler->wire_arena_pointers(layout, scheduler_arena);

        auto runtime = std::make_unique<RuntimeContext>();
        auto mailbox = std::make_unique<AICoreCompletionMailbox>();
        runtime->aicore_mailbox = mailbox.get();
        alignas(64) uint32_t counter = 0;
        ASSERT_TRUE(mailbox->try_push_condition(
            TaskId::make(0, 0), reinterpret_cast<uint64_t>(&counter), 0, 1, COMPLETION_ENGINE_CCU,
            COMPLETION_TYPE_COUNTER
        ));

        auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
        reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(1);
        uint64_t address = reinterpret_cast<uint64_t>(callable.data());
        auto context = std::make_unique<SchedulerContext>();
        uint32_t condition = MAKE_ACK_VALUE(1);
        auto &ring = shared->header->rings[0];
        auto task = [&](int id, LaneMask mask) -> ChipTaskSlotState & {
            auto &slot = ring.get_slot_state_by_task_id(id);
            slot.reset_for_reuse(0);
            slot.task = &ring.get_task_by_task_id(id);
            slot.task->task_id = TaskId::make(0, id);
            slot.payload = &ring.get_payload_by_task_id(id);
            slot.active_mask = mask;
            slot.logical_block_num = 1;
            slot.total_required_subtasks = 1;
            return slot;
        };
        auto &running = task(1, LaneMask::aic());
        SchedulerDispatchTestPeer::bind(*context, *scheduler, *runtime, level, &address, running, &condition);

        auto &ready = task(2, LaneMask::aiv0());
        ASSERT_TRUE(scheduler->ready_queues[static_cast<int>(ResourceShape::AIV)].push(&ready));

        auto launch = std::make_unique<Runtime>();
        trace = {};
        trace.context = context.get();
        EXPECT_EQ(context->resolve_and_dispatch(launch.get(), 0), 0);
        EXPECT_EQ(trace.context, nullptr);
        EXPECT_EQ(scheduler->async_wait_list.count.load(), 1);
        EXPECT_EQ(ready.next_block_idx.load(), 1);
        EXPECT_NE(trace.at_probe, 0u);
        EXPECT_NE(trace.at_publish, 0u);
    }
};

TEST_F(SchedulerCycleAccounting, UnconsumedAccumulatorsDoNotSampleTheClock) {
    uint64_t idle = 19, complete = 23, dispatch = 29, async = 31;
    CYCLE_COUNT_START();
    CYCLE_COUNT_LAP(idle);
    CYCLE_COUNT_LAP(complete);
    CYCLE_COUNT_LAP(dispatch);
    CYCLE_COUNT_LAP(async);
    EXPECT_EQ(trace.ticks, 0u);
    EXPECT_EQ(idle, 19u);
    EXPECT_EQ(complete, 23u);
    EXPECT_EQ(dispatch, 29u);
    EXPECT_EQ(async, 31u);
}

TEST_F(SchedulerCycleAccounting, DisabledPhasesOnlyReadWindowAndWatchdogClocks) {
    run_iteration(ChipSwimlaneLevel::DISABLED);
    // Window start and initial watchdog sample precede the poll. Progress and window end follow publication.
    EXPECT_EQ(trace.at_probe, 2u);
    EXPECT_EQ(trace.at_publish, trace.at_probe);
    EXPECT_EQ(trace.ticks, 4u);
}

TEST_F(SchedulerCycleAccounting, EmptyCompletionAndAsyncPollAdvancePhaseBoundaries) {
    run_iteration(ChipSwimlaneLevel::SCHED_PHASES);
    EXPECT_EQ(trace.async_start, trace.at_probe + 1);
    EXPECT_EQ(trace.async_end, trace.async_start + 1);
    EXPECT_EQ(trace.dispatch_start, trace.async_end);
}
}  // namespace
