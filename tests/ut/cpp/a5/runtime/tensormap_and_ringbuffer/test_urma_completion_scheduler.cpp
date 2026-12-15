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

#include <array>
#include <cstdint>
#include <memory>

#include "../urma_queue_fixture.h"
#include "async_wait.h"
#include "scheduler/scheduler.h"
#include "utils/device_arena.h"

namespace {

using pto::comm::urma::UrmaCqCtx;
using pto::comm::urma::UrmaInfo;
using pto::comm::urma::UrmaWQCtx;

CompletionPollResult poll_urma_event(uint32_t row, uint32_t target_bb, uint32_t target_cqe, uint64_t workspace) {
    simpler::comm::async::HostAtomicIo io;
    return simpler::comm::async::urma::poll(
        simpler::comm::async::urma::event_token(row, target_bb, target_cqe, workspace), io
    );
}

using simpler::test::kDepth;
using simpler::test::kRows;
using simpler::test::TestCqe;

struct WorkspaceFixture : simpler::test::UrmaQueueFixture {
    CompletionPollResult poll(uint32_t row, uint32_t target_bb, uint32_t target_cqe) {
        return poll_urma_event(row, target_bb, target_cqe, addr());
    }
};

}  // namespace

TEST(A5UrmaCompletionScheduler, NullWorkspaceFailsEvenForZeroTarget) {
    const auto result = poll_urma_event(0, 0, 0, 0);
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(A5UrmaCompletionScheduler, ActualQueueRowIsIndependentOfPeerNumber) {
    WorkspaceFixture fixture;
    fixture.set_cqe(6, 0, true);

    EXPECT_EQ(fixture.poll(6, 1, 1).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[6], 1u);
    EXPECT_EQ(fixture.sq_tail[6], 1u);
    EXPECT_EQ(fixture.cq_tail[1], 0u);
    EXPECT_EQ(fixture.sq_tail[1], 0u);
}

TEST(A5UrmaCompletionScheduler, QueueRowOutsideWorkspaceFails) {
    WorkspaceFixture fixture;
    EXPECT_EQ(fixture.poll(kRows, 1, 1).state, CompletionPollState::FAILED);
}

TEST(A5UrmaCompletionScheduler, EmptyWorkspaceMetadataFails) {
    WorkspaceFixture fixture;
    fixture.info.rankCount = 0;
    EXPECT_EQ(fixture.poll(0, 1, 1).state, CompletionPollState::FAILED);
}

TEST(A5UrmaCompletionScheduler, InvalidCqDepthFails) {
    WorkspaceFixture fixture;
    fixture.cq[0].depth = 3;
    EXPECT_EQ(fixture.poll(0, 1, 1).state, CompletionPollState::FAILED);
}

TEST(A5UrmaCompletionScheduler, SqDepthMustFitTheCqeEntryIndexBeforeRetirement) {
    WorkspaceFixture fixture;
    fixture.set_cqe(0, 0, true);
    fixture.sq[0].depth = 131072;
    EXPECT_EQ(fixture.poll(0, 1, 1).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.cq_doorbell[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);

    fixture.sq[0].depth = 65536;
    fixture.sq_tail[0] = 65536;
    EXPECT_EQ(fixture.poll(0, 65537, 1).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.sq_tail[0], 65537u);
}

TEST(A5UrmaCompletionScheduler, MissingSqTailFails) {
    WorkspaceFixture fixture;
    fixture.sq[0].tailAddr = 0;
    EXPECT_EQ(fixture.poll(0, 1, 1).state, CompletionPollState::FAILED);
}

TEST(A5UrmaCompletionScheduler, IndependentBbAndCqeTargetsArePublished) {
    WorkspaceFixture fixture;
    fixture.set_cqe(0, 0, true, 0, 0, 1);
    fixture.set_cqe(0, 1, true, 0, 0, 4);

    EXPECT_EQ(fixture.poll(0, 5, 2).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.sq_tail[0], 5u);
    EXPECT_EQ(fixture.cq_tail[0], 2u);
    EXPECT_EQ(fixture.cq_doorbell[0], 2u);
}

TEST(A5UrmaCompletionScheduler, GenericCompletionConditionForwardsCqeTarget) {
    WorkspaceFixture fixture;
    fixture.set_cqe(6, 0, true, 0, 0, 1);
    fixture.set_cqe(6, 1, true, 0, 0, 4);
    CompletionCondition condition{};
    condition.addr = ((static_cast<uint64_t>(6) << 32) | 5);
    condition.backend_cookie = fixture.addr();
    condition.expected_value = 2;
    condition.completion_type = COMPLETION_TYPE_URMA_EVENT_HANDLE;

    EXPECT_EQ(condition.test().state, CompletionPollState::READY);
    EXPECT_EQ(fixture.sq_tail[6], 5u);
    EXPECT_EQ(fixture.cq_tail[6], 2u);
}

TEST(A5UrmaCompletionScheduler, RejectsCqeTargetWithoutItsBbTarget) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = 2;
    fixture.cq_doorbell[0] = 2;
    fixture.sq_tail[0] = 4;

    EXPECT_EQ(fixture.poll(0, 5, 2).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], 2u);
    EXPECT_EQ(fixture.cq_doorbell[0], 2u);
    EXPECT_EQ(fixture.sq_tail[0], 4u);
}

TEST(A5UrmaCompletionScheduler, RejectsMalformedRetiredTargetsWithoutWriting) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = 2;
    fixture.cq_doorbell[0] = 2;
    fixture.sq_tail[0] = 5;

    EXPECT_EQ(fixture.poll(0, 4, 2).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.poll(0, 4, 0).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], 2u);
    EXPECT_EQ(fixture.cq_doorbell[0], 2u);
    EXPECT_EQ(fixture.sq_tail[0], 5u);
}

TEST(A5UrmaCompletionScheduler, AcceptsRetiredPrefixAcrossCounterWrapAndBeyondQueueDepth) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = 2;
    fixture.cq_doorbell[0] = 2;
    fixture.sq_tail[0] = 5;

    EXPECT_EQ(fixture.poll(0, 5, 2).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.poll(0, 2, 1).state, CompletionPollState::READY);
    const uint32_t old_cqe = 2u - (kDepth + 1u);
    const uint32_t old_bb = 5u - (kDepth + 4u);
    EXPECT_EQ(fixture.poll(0, old_bb, old_cqe).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[0], 2u);
    EXPECT_EQ(fixture.cq_doorbell[0], 2u);
    EXPECT_EQ(fixture.sq_tail[0], 5u);
}

TEST(A5UrmaCompletionScheduler, RejectsBbTargetsNotProvedByTheCqePrefix) {
    struct Target {
        uint32_t bb, cqe, entry_idx;
    };
    for (const auto target : {Target{2, 1, 0}, Target{2, 1, 2}, Target{3, 2, 0}}) {
        WorkspaceFixture fixture;
        fixture.set_cqe(0, 0, true, 0, 0, target.entry_idx);
        if (target.cqe == 2) fixture.set_cqe(0, 1, true);
        EXPECT_EQ(fixture.poll(0, target.bb, target.cqe).state, CompletionPollState::FAILED);
        EXPECT_EQ(fixture.cq_tail[0], 0u);
        EXPECT_EQ(fixture.cq_doorbell[0], 0u);
        EXPECT_EQ(fixture.sq_tail[0], 0u);
    }
}

TEST(A5UrmaCompletionScheduler, RejectsHardwareDoorbellWithoutPublishing) {
    WorkspaceFixture fixture;
    fixture.cq[0].dbMode = pto::comm::urma::UrmaDbMode::HW_DB;
    fixture.set_cqe(0, 0, true);
    EXPECT_EQ(fixture.poll(0, 1, 1).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.cq_doorbell[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);
}

TEST(A5UrmaCompletionScheduler, RejectsMisalignedCqeBufferWithoutPublishing) {
    WorkspaceFixture fixture;
    fixture.set_cqe(0, 0, true);
    fixture.cq[0].bufAddr += sizeof(uint32_t);
    fixture.entries[0][0].words[1] = 1u << 2;
    EXPECT_EQ(fixture.poll(0, 1, 1).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.cq_doorbell[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);
}

TEST(A5UrmaCompletionScheduler, PendingPrefixPublishesNoPartialTargets) {
    WorkspaceFixture fixture;
    fixture.set_cqe(0, 0, true);
    fixture.set_cqe(0, 1, false);

    EXPECT_EQ(fixture.poll(0, 3, 2).state, CompletionPollState::PENDING);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);
    EXPECT_EQ(fixture.cq_doorbell[0], 0u);

    fixture.set_cqe(0, 1, true, 0, 0, 2);
    EXPECT_EQ(fixture.poll(0, 3, 2).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[0], 2u);
    EXPECT_EQ(fixture.sq_tail[0], 3u);
}

TEST(A5UrmaCompletionScheduler, ErrorPrefixNeverBecomesSuccessfulWatermark) {
    WorkspaceFixture fixture;
    fixture.set_cqe(0, 0, true);
    fixture.set_cqe(0, 1, true, 7);
    fixture.set_cqe(0, 2, true);

    EXPECT_EQ(fixture.poll(0, 2, 2).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);
    EXPECT_EQ(fixture.cq_doorbell[0], 0u);
    EXPECT_EQ(fixture.poll(0, 2, 2).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.poll(0, 3, 3).state, CompletionPollState::FAILED);
}

TEST(A5UrmaCompletionScheduler, SubstatusInPrefixFails) {
    WorkspaceFixture fixture;
    fixture.set_cqe(0, 0, true, 0, 3);

    const auto result = fixture.poll(0, 1, 1);
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);
}

TEST(A5UrmaCompletionScheduler, ZeroTargetRemainsPendingAcrossCounterWrap) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = UINT32_MAX;
    fixture.sq_tail[0] = UINT32_MAX;
    fixture.set_cqe(0, UINT32_MAX, false);

    EXPECT_EQ(fixture.poll(0, 0, 0).state, CompletionPollState::PENDING);
    EXPECT_EQ(fixture.cq_tail[0], UINT32_MAX);
    EXPECT_EQ(fixture.sq_tail[0], UINT32_MAX);
}

TEST(A5UrmaCompletionScheduler, ZeroTargetCanCompleteAcrossCounterWrap) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = UINT32_MAX;
    fixture.sq_tail[0] = UINT32_MAX;
    fixture.set_cqe(0, UINT32_MAX, true);

    EXPECT_EQ(fixture.poll(0, 0, 0).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);
    EXPECT_EQ(fixture.cq_doorbell[0], 0u);
}

TEST(A5UrmaCompletionScheduler, IndependentTargetsCrossCounterWrap) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = UINT32_MAX;
    fixture.sq_tail[0] = UINT32_MAX;
    fixture.set_cqe(0, UINT32_MAX, true, 0, 0, 0);

    EXPECT_EQ(fixture.poll(0, 1, 0).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 1u);
}

TEST(A5UrmaCompletionScheduler, OwnerPhaseChangesAcrossRingWrap) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = kDepth - 1;
    fixture.sq_tail[0] = kDepth - 1;
    fixture.set_cqe(0, kDepth - 1, true);
    fixture.set_cqe(0, kDepth, false);

    EXPECT_EQ(fixture.poll(0, kDepth + 1, kDepth + 1).state, CompletionPollState::PENDING);
    fixture.set_cqe(0, kDepth, true, 0, 0, kDepth);
    EXPECT_EQ(fixture.poll(0, kDepth + 2, kDepth + 1).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], kDepth - 1);
    EXPECT_EQ(fixture.sq_tail[0], kDepth - 1);
    EXPECT_EQ(fixture.cq_doorbell[0], 0u);

    EXPECT_EQ(fixture.poll(0, kDepth + 1, kDepth + 1).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[0], kDepth + 1);
    EXPECT_EQ(fixture.sq_tail[0], kDepth + 1);
    EXPECT_EQ(fixture.cq_doorbell[0], kDepth + 1);
}

TEST(A5UrmaCompletionScheduler, DelayedObservationSurvivesCqeSlotReuse) {
    WorkspaceFixture fixture;
    fixture.cq_tail[0] = kDepth + 1;
    fixture.sq_tail[0] = kDepth + 1;
    fixture.cq_doorbell[0] = kDepth + 1;
    fixture.set_cqe(0, kDepth, true);

    EXPECT_EQ(fixture.poll(0, 1, 1).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[0], kDepth + 1);
    EXPECT_EQ(fixture.sq_tail[0], kDepth + 1);
    EXPECT_EQ(fixture.cq_doorbell[0], kDepth + 1);
}

TEST(A5UrmaCompletionScheduler, NewerEventCanRetireBeforeOlderEventIsObserved) {
    WorkspaceFixture fixture;
    fixture.set_cqe(0, 0, true, 0, 0, 1);
    fixture.set_cqe(0, 1, true, 0, 0, 2);
    fixture.set_cqe(0, 2, true, 0, 0, 3);
    fixture.set_cqe(0, 3, true, 0, 0, 5);

    EXPECT_EQ(fixture.poll(0, 6, 4).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.poll(0, 2, 1).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.sq_tail[0], 6u);
    EXPECT_EQ(fixture.cq_tail[0], 4u);
}

TEST(A5UrmaCompletionScheduler, MultipleRowsMakeIndependentProgress) {
    WorkspaceFixture fixture;
    fixture.set_cqe(2, 0, true);
    fixture.set_cqe(3, 0, false);

    EXPECT_EQ(fixture.poll(2, 1, 1).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.poll(3, 1, 1).state, CompletionPollState::PENDING);
    fixture.set_cqe(3, 0, true);
    EXPECT_EQ(fixture.poll(3, 1, 1).state, CompletionPollState::READY);
    EXPECT_EQ(fixture.cq_tail[2], 1u);
    EXPECT_EQ(fixture.cq_tail[3], 1u);
}

TEST(A5UrmaCompletionScheduler, TargetOutsideOutstandingWindowFails) {
    WorkspaceFixture fixture;
    EXPECT_EQ(fixture.poll(0, kDepth + 1, kDepth + 1).state, CompletionPollState::FAILED);
    EXPECT_EQ(fixture.cq_tail[0], 0u);
    EXPECT_EQ(fixture.sq_tail[0], 0u);
}

static_assert(sizeof(TestCqe) == 64);

class A5MixedCompletionTest : public ::testing::TestWithParam<bool> {
protected:
    WorkspaceFixture urma;
    alignas(64) uint64_t sdma_record = 0;
    std::unique_ptr<SchedulerState> sched = std::make_unique<SchedulerState>();
    DeviceArena sm_arena;
    DeviceArena sched_arena;
    ChipTaskSlotState producer{};
    TaskPayload payload{};
    ChipTaskSlotState *releases[1]{};
    int32_t release_count = 0;

    void SetUp() override {
        auto *sm = SharedMemoryHandle::create_and_init_default(sm_arena);
        ASSERT_NE(sm, nullptr);
        const auto layout = SchedulerState::reserve_layout(sched_arena);
        ASSERT_NE(sched_arena.commit(), nullptr);
        ASSERT_TRUE(sched->init_data_from_layout(layout, sched_arena, sm->header));
        sched->wire_arena_pointers(layout, sched_arena);
        producer.task_state.store(CHIP_TASK_PENDING);
        producer.active_mask = LaneMask::aiv0();
        producer.total_required_subtasks = 1;
        producer.logical_block_num = 1;
        producer.fanout_count = 1;
        producer.payload = &payload;

        auto &waits = sched->async_wait_list;
        waits.count = 1;
        auto &entry = waits.entries[0];
        entry.slot_state = &producer;
        entry.task_token = TaskId::make(0, 0);
        entry.normal_done = true;
        int32_t error = SIMPLER_ERROR_NONE;
        auto sdma = [&] {
            ASSERT_TRUE(waits.append_condition_locked(
                entry, reinterpret_cast<uint64_t>(&sdma_record), 1, 0, ASYNC_ENGINE_SDMA,
                COMPLETION_TYPE_SDMA_EVENT_RECORD, error
            ));
        };
        auto urma_condition = [&] {
            ASSERT_TRUE(waits.append_condition_locked(
                entry, 1, urma.addr(), 1, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
            ));
        };
        if (GetParam()) {
            sdma();
            urma_condition();
        } else {
            urma_condition();
            sdma();
        }
        ASSERT_EQ(error, SIMPLER_ERROR_NONE);
        ASSERT_EQ(entry.waiting_completion_count, 2);
    }

    void TearDown() override {
        sched->destroy();
        sched_arena.release();
        sm_arena.release();
    }

    AsyncPollResult poll() {
        return sched->async_wait_list.poll_and_complete<false>(nullptr, sched.get(), releases, release_count, 1);
    }

    void complete_first() {
        if (GetParam()) sdma_record = 1;
        else urma.set_cqe(0, 0, true);
    }

    void complete_second() {
        if (GetParam()) urma.set_cqe(0, 0, true);
        else sdma_record = 1;
    }
};

TEST_P(A5MixedCompletionTest, BothEnginesMustCompleteBeforeProducerRelease) {
    EXPECT_EQ(poll().completed, 0);
    complete_first();
    auto first = poll();
    EXPECT_EQ(first.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(first.completed, 0);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
    EXPECT_EQ(release_count, 0);
    ASSERT_EQ(sched->async_wait_list.count, 1);
    EXPECT_EQ(sched->async_wait_list.entries[0].waiting_completion_count, 1);
    complete_second();
    auto second = poll();
    EXPECT_EQ(second.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(second.completed, 1);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_COMPLETED);
    EXPECT_EQ(release_count, 1);
    EXPECT_EQ(releases[0], &producer);
    EXPECT_EQ(sched->async_wait_list.count, 0);
    EXPECT_EQ(poll().completed, 0);
}

TEST_P(A5MixedCompletionTest, CompletedEngineCannotHideOtherEngineFailure) {
    complete_first();
    ASSERT_EQ(poll().error_code, SIMPLER_ERROR_NONE);
    ASSERT_EQ(sched->async_wait_list.entries[0].waiting_completion_count, 1);
    if (GetParam()) {
        urma.set_cqe(0, 0, true, 7);
    } else {
        for (auto &condition : sched->async_wait_list.entries[0].conditions) {
            if (condition.completion_type == COMPLETION_TYPE_SDMA_EVENT_RECORD) condition.addr = 0;
        }
    }
    auto result = poll();
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.failed_slot_state, &producer);
    EXPECT_EQ(result.completed, 0);
    EXPECT_EQ(release_count, 0);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
}

INSTANTIATE_TEST_SUITE_P(EngineOrder, A5MixedCompletionTest, ::testing::Bool());

class A5MultiJettyCompletionTest : public A5MixedCompletionTest {
protected:
    void SetUp() override {
        A5MixedCompletionTest::SetUp();
        auto &waits = sched->async_wait_list;
        auto &entry = waits.entries[0];
        entry.condition_count = 0;
        entry.waiting_completion_count = 0;
        int32_t error = SIMPLER_ERROR_NONE;
        const std::array<uint64_t, 3> targets{1, (uint64_t{1} << 32) | 1, 2};
        for (uint32_t i = 0; i < targets.size(); ++i) {
            const uint64_t target = targets[GetParam() ? i : targets.size() - 1 - i];
            ASSERT_TRUE(waits.append_condition_locked(
                entry, target, urma.addr(), static_cast<uint32_t>(target), ASYNC_ENGINE_URMA,
                COMPLETION_TYPE_URMA_EVENT_HANDLE, error
            ));
        }
        ASSERT_EQ(error, SIMPLER_ERROR_NONE);
    }
};

TEST_P(A5MultiJettyCompletionTest, CompletedFirstJettyDoesNotReleaseConsumer) {
    ChipTaskSlotState consumer{};
    consumer.fanin_count = 2;
    consumer.fanin_refcount.store(0);
    DepListEntry edge{&consumer, nullptr};
    producer.fanout_head = &edge;
    urma.set_cqe(0, 0, true);
    urma.set_cqe(0, 1, true);
    urma.set_cqe(1, 0, false);

    const auto pending = poll();
    EXPECT_EQ(pending.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(pending.completed, 0);
    EXPECT_EQ(release_count, 0);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
    EXPECT_EQ(consumer.fanin_refcount.load(), 0);
    EXPECT_EQ(urma.cq_tail[0], 2u);
    EXPECT_EQ(urma.cq_tail[1], 0u);
    ASSERT_EQ(sched->async_wait_list.count, 1);
    EXPECT_EQ(sched->async_wait_list.entries[0].waiting_completion_count, 1);

    urma.set_cqe(1, 0, true);
    const auto complete = poll();
    EXPECT_EQ(complete.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(complete.completed, 1);
    EXPECT_EQ(release_count, 1);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_COMPLETED);
    EXPECT_EQ(consumer.fanin_refcount.load(), 1);
    EXPECT_EQ(urma.cq_tail[1], 1u);
}

TEST_P(A5MultiJettyCompletionTest, CompletedFirstJettyCannotHideSecondJettyError) {
    urma.set_cqe(0, 0, true);
    urma.set_cqe(0, 1, true);
    urma.set_cqe(1, 0, false);
    ASSERT_EQ(poll().error_code, SIMPLER_ERROR_NONE);
    urma.set_cqe(1, 0, true, 7);

    const auto failed = poll();
    EXPECT_EQ(failed.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(failed.failed_slot_state, &producer);
    EXPECT_EQ(failed.completed, 0);
    EXPECT_EQ(release_count, 0);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
    EXPECT_EQ(urma.cq_tail[1], 0u);
}

INSTANTIATE_TEST_SUITE_P(ConditionOrder, A5MultiJettyCompletionTest, ::testing::Bool());

// =============================================================================
// Append-time merging: same-resource SDMA/URMA conditions share one slot
// =============================================================================

TEST(A5UrmaCompletionMerge, CounterAppendKeepsSeparateSlots) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(
            waits->append_condition_locked(entry, 0x1000, 0, i + 1, ASYNC_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, error)
        );
    }
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 3);
    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_EQ(entry.conditions[i].expected_value, i + 1);
    }
    EXPECT_EQ(entry.waiting_completion_count, 3);
}

TEST(A5UrmaCompletionMerge, CounterDifferentAddressesDoNotMerge) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(waits->append_condition_locked(
            entry, 0x1000 + i * 16, 0, i + 1, ASYNC_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, error
        ));
    }
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    EXPECT_EQ(entry.condition_count, 3);
    EXPECT_EQ(entry.waiting_completion_count, 3);
}

TEST(A5UrmaCompletionMerge, SdmaAppendFoldsLaterPostId) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(waits->append_condition_locked(
            entry, 0x2000, 100 + i, 0, ASYNC_ENGINE_SDMA, COMPLETION_TYPE_SDMA_EVENT_RECORD, error
        ));
    }
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 1);
    EXPECT_EQ(entry.conditions[0].backend_cookie, 102u);
    EXPECT_EQ(entry.waiting_completion_count, 1);
}

TEST(A5UrmaCompletionMerge, UrmaAppendFoldsLaterTarget) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    constexpr uint64_t kWorkspace = 0x100000;
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t target = 1; target <= 3; ++target) {
        ASSERT_TRUE(waits->append_condition_locked(
            entry, target, kWorkspace, target, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
        ));
    }
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 1);
    EXPECT_EQ(entry.conditions[0].expected_value, 3u);
    EXPECT_EQ(static_cast<uint32_t>(entry.conditions[0].addr), 3u);
    EXPECT_EQ(entry.waiting_completion_count, 1);
}

TEST(A5UrmaCompletionMerge, UrmaAppendDropsCoveredTarget) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    constexpr uint64_t kWorkspace = 0x100000;
    int32_t error = SIMPLER_ERROR_NONE;
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 3, kWorkspace, 3, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 1, kWorkspace, 1, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 1);
    EXPECT_EQ(entry.conditions[0].expected_value, 3u);
    EXPECT_EQ(entry.waiting_completion_count, 1);
}

TEST(A5UrmaCompletionMerge, UrmaAppendSeparatesRows) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    constexpr uint64_t kWorkspace = 0x100000;
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t target = 1; target <= 3; ++target) {
        ASSERT_TRUE(waits->append_condition_locked(
            entry, target, kWorkspace, target, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
        ));
    }
    for (uint32_t target = 1; target <= 2; ++target) {
        ASSERT_TRUE(waits->append_condition_locked(
            entry, (uint64_t{1} << 32) | target, kWorkspace, target, ASYNC_ENGINE_URMA,
            COMPLETION_TYPE_URMA_EVENT_HANDLE, error
        ));
    }
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 2);
    EXPECT_EQ(entry.waiting_completion_count, 2);
}

TEST(A5UrmaCompletionMerge, UrmaAppendKeepsIncomparableWatermarks) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    constexpr uint64_t kWorkspace = 0x100000;
    int32_t error = SIMPLER_ERROR_NONE;
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 1, kWorkspace, 5, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 5, kWorkspace, 1, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 2);
    EXPECT_EQ(entry.waiting_completion_count, 2);
}

TEST(A5UrmaCompletionMerge, UrmaAppendAfterSatisfiedAddsSlot) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    constexpr uint64_t kWorkspace = 0x100000;
    int32_t error = SIMPLER_ERROR_NONE;
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 1, kWorkspace, 1, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    entry.conditions[0].satisfied = true;
    entry.waiting_completion_count = 0;
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 2, kWorkspace, 2, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 2);
    EXPECT_EQ(entry.waiting_completion_count, 1);
}

TEST(A5UrmaCompletionMerge, UrmaAppendKeepsInconsistentPairSeparate) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    constexpr uint64_t kWorkspace = 0x100000;
    int32_t error = SIMPLER_ERROR_NONE;
    // One CQE can advance only one BB, so (bb=2, cqe=1) is inconsistent.
    // The later (bb=2, cqe=2) must not fold it away before poll_row can
    // reject the invalid target.
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 2, kWorkspace, 1, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    ASSERT_TRUE(waits->append_condition_locked(
        entry, 2, kWorkspace, 2, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 2);
    EXPECT_EQ(entry.conditions[0].expected_value, 1u);
    EXPECT_EQ(entry.conditions[1].expected_value, 2u);
}

TEST(A5UrmaCompletionMerge, SdmaAppendOverflowsWithoutMerge) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MAX_COMPLETIONS_PER_TASK); ++i) {
        ASSERT_TRUE(waits->append_condition_locked(
            entry, 0x2000 + i * 0x100, i + 1, 0, ASYNC_ENGINE_SDMA, COMPLETION_TYPE_SDMA_EVENT_RECORD, error
        ));
    }
    EXPECT_FALSE(waits->append_condition_locked(
        entry, 0x2000 + 0x100 * static_cast<uint64_t>(MAX_COMPLETIONS_PER_TASK),
        static_cast<uint64_t>(MAX_COMPLETIONS_PER_TASK) + 1u, 0, ASYNC_ENGINE_SDMA, COMPLETION_TYPE_SDMA_EVENT_RECORD,
        error
    ));
    EXPECT_EQ(error, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(entry.condition_count, MAX_COMPLETIONS_PER_TASK);
}

TEST(A5UrmaCompletionMerge, SdmaAppendFoldsTwoPostDoneStreams) {
    auto waits = std::make_unique<AsyncWaitList>();
    auto &entry = waits->entries[0];
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t lane = 0; lane < 2; ++lane) {
        const uint64_t addr = 0x2000 + lane * 0x100;
        for (uint32_t post_id = 1; post_id <= 33; ++post_id) {
            ASSERT_TRUE(waits->append_condition_locked(
                entry, addr, post_id, 0, ASYNC_ENGINE_SDMA, COMPLETION_TYPE_SDMA_EVENT_RECORD, error
            ));
        }
    }
    EXPECT_EQ(error, SIMPLER_ERROR_NONE);
    ASSERT_EQ(entry.condition_count, 2);
    EXPECT_EQ(entry.conditions[0].backend_cookie, 33u);
    EXPECT_EQ(entry.conditions[1].backend_cookie, 33u);
    EXPECT_EQ(entry.waiting_completion_count, 2);
}
