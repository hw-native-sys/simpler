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

#include "a2a3/runtime/in_die_queue.h"
#include "scheduler/scheduler.h"
#include "support/shared_memory_fixture.h"

namespace {

class HbgRdma : public testing::Test,
                public simpler::ut::InDieQueue {
protected:
    DeviceArena sm_arena, runtime_arena;
    SharedMemoryHandle *shared = nullptr;
    SchedulerState sched{};
    ChipTaskStorage task{};
    ChipTaskStorage consumer{};
    int32_t producer_id = 0;
    std::unique_ptr<AICoreCompletionMailbox> mailbox = std::make_unique<AICoreCompletionMailbox>();

    void SetUp() override {
        shared = simpler::ut::make_shared_memory(sm_arena, CHIP_DEFAULT_GRAPH_TASKS);
        ASSERT_NE(shared, nullptr);
        const auto layout = SchedulerState::reserve_layout(runtime_arena);
        ASSERT_NE(runtime_arena.commit(), nullptr);
        // A pooled arena can hold arbitrary indices before the first bind.
        auto &progress = sched.async_wait_list.poll_context.rdma;
        progress.count = progress.next = 0xaaaaaaaa;
        ASSERT_TRUE(sched.init_data_from_layout(layout, runtime_arena, shared->sm_base));
        ASSERT_EQ(progress.count, 0U);
        ASSERT_EQ(progress.next, 0U);
        sched.wire_arena_pointers(layout, runtime_arena);
        sched.seed_queue_slots();
        mailbox->init_empty();
        task.task.task_id = TaskId::make_global(producer_id);
        consumer.task.task_id = TaskId::make_global(1);
        consumer.slot.active_mask = LaneMask::aiv0();
        consumer.payload.bind_regions(nullptr, nullptr, &producer_id);
        consumer.payload.fanin_count = 1;
        ASSERT_TRUE(sched.register_wake(&task.slot, &consumer.slot, 0));
    }

    void TearDown() override {
        sched.destroy();
        runtime_arena.release();
        sm_arena.release();
    }

    void post(uint32_t target) {
        ASSERT_TRUE(mailbox->try_push_condition(
            task.task.task_id, (uint64_t{1} << 32) | target, reinterpret_cast<uint64_t>(&workspace), 0,
            COMPLETION_ENGINE_ROCE, static_cast<int32_t>(simpler::comm::async::CompletionType::RDMA_IN_DIE_EVENT_HANDLE)
        ));
    }

    void finish() {
        ASSERT_TRUE(mailbox->try_push_normal_done(task.task.task_id, reinterpret_cast<uint64_t>(&task.slot)));
    }

    ChipTaskSlotState *pop_aiv() { return sched.ready_queues[static_cast<int>(ResourceShape::AIV)].pop(); }

    AsyncPollResult poll() { return sched.async_wait_list.poll_and_complete<false>(mailbox.get(), &sched, 0); }
};

TEST_F(HbgRdma, FinWaitsForEveryTransfer) {
    head = 2;
    post(1);
    post(2);
    finish();
    cqe[0][0] = 0x80;
    const auto pending = poll();
    ASSERT_EQ(pending.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(pending.resolved, 0);
    EXPECT_FALSE(shared->header->tasks.is_completed(producer_id));
    EXPECT_EQ(tail, 1U);
    EXPECT_EQ(pop_aiv(), nullptr);
    cqe[1][0] = 0x80;
    const auto ready = poll();
    EXPECT_EQ(ready.completed, 1);
    EXPECT_TRUE(shared->header->tasks.is_completed(producer_id));
    EXPECT_EQ(tail, 2U);
    EXPECT_EQ(sq_tail, 2U);
    EXPECT_EQ(pop_aiv(), &consumer.slot);
    EXPECT_EQ(poll().resolved, 0);
    EXPECT_EQ(pop_aiv(), nullptr);
}

TEST_F(HbgRdma, SecondTransferFailureReclaimsOnlyTheSuccessfulPrefix) {
    head = 2;
    post(1);
    post(2);
    finish();
    cqe[0][0] = 0x80;
    cqe[1][0] = 0x780;

    const auto failed = poll();
    EXPECT_EQ(failed.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(failed.failed_slot_state, &task.slot);
    EXPECT_EQ(failed.resolved, 0);
    EXPECT_EQ(tail, 1U);
    EXPECT_EQ(sq_tail, 1U);
    EXPECT_FALSE(shared->header->tasks.is_completed(producer_id));
    EXPECT_EQ(task.slot.wake_list_head.load(), &consumer.slot);
    EXPECT_EQ(pop_aiv(), nullptr);
}

TEST_F(HbgRdma, CompletionBeforeFinDoesNotReleaseDependencies) {
    post(1);
    cqe[0][0] = 0x80;
    EXPECT_EQ(poll().resolved, 0);
    ASSERT_EQ(tail, 1U);
    EXPECT_FALSE(shared->header->tasks.is_completed(producer_id));
    finish();
    EXPECT_EQ(poll().resolved, 1);
    EXPECT_TRUE(shared->header->tasks.is_completed(producer_id));
}

TEST_F(HbgRdma, MixedCompletionsReleaseTheConsumerOnlyAfterTheLastCondition) {
    alignas(CHIP_ALIGN_SIZE) uint32_t counter = 0;
    alignas(CHIP_ALIGN_SIZE) uint64_t post_done = 6;
    ASSERT_TRUE(mailbox->try_push_condition(
        task.task.task_id, reinterpret_cast<uint64_t>(&counter), 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER
    ));
    post(1);
    ASSERT_TRUE(mailbox->try_push_condition(
        task.task.task_id, reinterpret_cast<uint64_t>(&post_done), 7, 0, COMPLETION_ENGINE_SDMA,
        COMPLETION_TYPE_SDMA_EVENT_RECORD
    ));
    finish();
    cqe[0][0] = 0x80;
    ASSERT_EQ(poll().error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(tail, 1U);
    ASSERT_EQ(sched.async_wait_list.count, 1);
    EXPECT_EQ(sched.async_wait_list.entries[0].waiting_completion_count, 2);
    EXPECT_EQ(pop_aiv(), nullptr);

    post_done = 7;
    ASSERT_EQ(poll().error_code, SIMPLER_ERROR_NONE);
    ASSERT_EQ(sched.async_wait_list.count, 1);
    EXPECT_EQ(sched.async_wait_list.entries[0].waiting_completion_count, 1);
    EXPECT_EQ(pop_aiv(), nullptr);
    counter = 1;
    EXPECT_EQ(poll().resolved, 1);
    EXPECT_EQ(pop_aiv(), &consumer.slot);
    EXPECT_EQ(pop_aiv(), nullptr);
}

TEST_F(HbgRdma, FailedQueueDoesNotReleaseTaskOrPoisonNextRun) {
    post(1);
    finish();
    cqe[0][0] = 0x780;
    const auto failed = poll();
    EXPECT_EQ(failed.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(failed.failed_slot_state, &task.slot);
    EXPECT_FALSE(shared->header->tasks.is_completed(producer_id));
    EXPECT_EQ(tail, 0U);
    EXPECT_EQ(doorbell, 0U);

    // Rebind with a new queue at the very same workspace address and sequence.
    sched.async_wait_list.reset_for_reuse();
    post(1);
    finish();
    cqe[0][0] = 0x80;
    EXPECT_EQ(poll().resolved, 1);
    EXPECT_TRUE(shared->header->tasks.is_completed(producer_id));
}

}  // namespace
