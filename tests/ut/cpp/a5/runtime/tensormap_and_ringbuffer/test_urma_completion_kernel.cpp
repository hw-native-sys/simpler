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

#include "../urma_queue_fixture.h"
#include "../urma_request_fixture.h"
#include "backend/urma/urma_completion_kernel.h"
#include "platform_comm/async/io.h"
#include "scheduler/scheduler_context.h"
#include "support/shared_memory_fixture.h"

class SchedulerRetirementTestPeer {
public:
    static void finish_failed_submission(
        SchedulerContext &context, SchedulerState &scheduler, const DeferredCompletionSlab &slab,
        ChipTaskSlotState &producer, int32_t &completed, ChipTaskSlotState **release, int32_t &release_count
    ) {
        context.sched_ = &scheduler;
        context.deferred_slab_per_core_[0][0] = slab;
        context.complete_slot_task(
            producer, 0, SubtaskSlot::AIV0, 0, 0, nullptr, completed, release, release_count
#if SIMPLER_DFX
            ,
            0, 0
#endif
        );
    }
};

namespace {
using pto::comm::BuildAsyncSession;
using pto::comm::DmaEngine;

struct RegistrationFixture : simpler::test::UrmaQueueFixtureStorage<16> {
    DeferredCompletionSlab slab{};
    AsyncCtx ctx{AsyncCtx::make(TaskId::make(0, 7), &slab)};
    AsyncSession session{};
    TestEvent event{};

    RegistrationFixture() {
        session_build_result = {};
        info.gatherRuntimeBase = 0x100000;
        info.gatherRuntimeStride = 1024;
        EXPECT_TRUE(BuildAsyncSession<DmaEngine::URMA>(workspace(), 1, session));
    }

    uint8_t *workspace() { return reinterpret_cast<uint8_t *>(&info); }
    CommWorkspace managed_workspace() { return {reinterpret_cast<uint64_t>(workspace()), workspace_size()}; }

    template <typename Fn>
    decltype(auto) with_runtime(Fn &&fn) {
        using Writer = simpler::comm::async::SlabCompletionWriter<AsyncCtx>;
        Writer writer{ctx};
        simpler::comm::async::urma::WriterRuntime<Writer> runtime{
            writer, simpler::comm::async::urma::writer_remaining(writer, 0)
        };
        return fn(runtime);
    }

    bool capacity_available(uint64_t required) {
        return with_runtime([&](auto &runtime) {
            return runtime.capacity_available(required);
        });
    }

    void set_request_error(simpler::urma::RequestError error) {
        with_runtime([&](auto &runtime) {
            runtime.set_error(error);
        });
    }

    // register_urma_async_event commits through an already-open reservation.
    bool register_event() {
        return with_runtime([&](auto &runtime) {
            if (event.urmaJettyCount != 0) (void)runtime.reserve(event.urmaJettyCount);
            const bool accepted = simpler::urma::register_urma_async_event(runtime, event, session, workspace());
            if (runtime.open && !runtime.finish()) return false;
            return accepted;
        });
    }

    bool preflight(uint64_t chunks) {
        return with_runtime([&](auto &runtime) {
            return simpler::urma::preflight_urma_request(runtime, session, chunks, session.destRankId);
        });
    }
};

}  // namespace

TEST(A5UrmaCompletionKernel, NativeWaitAcceptsOnlySuccessfulEmptyEventsOnALiveSession) {
    RegistrationFixture f;
    f.event.handle = 0;
    f.event.urmaJettyCount = f.event.urmaActiveSlotMask = 0;
    EXPECT_TRUE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    EXPECT_EQ(f.slab.count, 0u);
    EXPECT_EQ(f.slab.error_code, SIMPLER_ERROR_NONE);
    f.event.postFailed = true;
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    f.event.postFailed = false;
    f.event.urmaActiveSlotMask = 1;
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    f.event.urmaActiveSlotMask = 0;
    // A nonempty NoCqe post has a handle but no completion targets.
    f.event.handle = (uint64_t{1} << 32) | 1;
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    f.event.handle = 0;
    f.session.rt.urma.sessionEpoch = 2;
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
}

TEST(A5UrmaCompletionKernel, NativeWaitAcceptsPublishedFinalButRejectsStagedTargets) {
    using namespace pto::comm;
    RegistrationFixture f;
    f.session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
    f.session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
    f.event.urmaActiveSlotMask = 1;
    f.event.urmaTargetCqePerJetty[0] = 1;
    f.event.wait_result = true;
    f.cq[6].cqConsumer = urma::UrmaCqConsumer::ExternalPoller;
    f.set_cqe(6, 0, true, 0, 0, 3);

    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    EXPECT_EQ(f.cq_tail[6], 0u);
    f.sq[6].bbProducer = 4;
    f.sq[6].submittedWqeCount = 1;
    ASSERT_TRUE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    EXPECT_EQ(f.sq_tail[6], 4u);
    EXPECT_EQ(f.cq_tail[6], 1u);
}

TEST(A5UrmaCompletionKernel, NativeWaitRetiresDeferredPrefixOnActiveJettyOnly) {
    RegistrationFixture f;
    f.session.destRankId = 0;  // The native post selected peer 1 explicitly.
    f.event.handle = (uint64_t{1} << 32) | 2;
    f.event.urmaActiveSlotMask = 2;
    f.event.urmaTargetBbPerJetty[1] = f.event.urmaTargetCqePerJetty[1] = 2;
    f.cq[7].cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;
    f.set_cqe(7, 0, true);
    f.set_cqe(7, 1, true);
    f.sq[7].bbProducer = f.sq[7].submittedWqeCount = 2;
    f.event.wait_result = true;
    ASSERT_TRUE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    EXPECT_EQ(f.cq_tail[6], 0u);
    EXPECT_EQ(f.sq_tail[7], 2u);
    EXPECT_EQ(f.cq_tail[7], 2u);
    EXPECT_EQ(f.event.wait_calls, 1u);
}

TEST(A5UrmaCompletionKernel, NativeWaitRetiresPublishedTargetsAcrossSequenceWrap) {
    RegistrationFixture f;
    f.event.handle = (uint64_t{1} << 32) | 1;
    f.event.urmaActiveSlotMask = 1;
    f.event.urmaTargetBbPerJetty[0] = f.event.urmaTargetCqePerJetty[0] = 0;
    f.sq_tail[6] = f.cq_tail[6] = UINT32_MAX;
    f.cq[6].cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;
    f.set_cqe(6, UINT32_MAX, true);
    f.event.wait_result = true;
    ASSERT_TRUE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    EXPECT_EQ(f.sq_tail[6], 0u);
    EXPECT_EQ(f.cq_tail[6], 0u);
}

TEST(A5UrmaCompletionKernel, NativeWaitPublishesBothRowsBeforeReportingIsaFailure) {
    RegistrationFixture f;
    f.sq[6].bbProducer = 4;
    f.sq[6].submittedWqeCount = 1;
    f.sq[7].bbProducer = f.sq[7].submittedWqeCount = 1;
    f.event.urmaTargetBbPerJetty = {4, 1};
    f.event.urmaTargetCqePerJetty = {1, 1};
    f.cq[6].cqConsumer = f.cq[7].cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;
    f.set_cqe(6, 0, true, 0, 0, 3);
    f.set_cqe(7, 0, true);
    f.event.wait_result = false;
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    EXPECT_EQ(f.sq_tail[6], 4u);
    EXPECT_EQ(f.cq_tail[6], 1u);
    EXPECT_EQ(f.sq_tail[7], 1u);
    EXPECT_EQ(f.cq_tail[7], 1u);
    EXPECT_EQ(f.event.wait_calls, 1u);
}

TEST(A5UrmaCompletionKernel, NativeWaitRejectsInvalidSessionAndCqErrorsBeforeIsaWait) {
    RegistrationFixture f;
    f.event.handle = (uint64_t{1} << 32) | 1;
    f.event.urmaActiveSlotMask = 1;
    f.event.urmaTargetBbPerJetty[0] = f.event.urmaTargetCqePerJetty[0] = 1;
    f.cq[6].cqConsumer = pto::comm::urma::UrmaCqConsumer::ExternalPoller;
    f.set_cqe(6, 0, true);
    f.sq[6].bbProducer = f.sq[6].submittedWqeCount = 1;
    f.session.rt.urma.sessionEpoch = 2;
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    f.session.rt.urma.sessionEpoch = 1;
    f.event.urmaActiveSlotMask = 5;
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    f.event.urmaActiveSlotMask = 1;
    f.set_cqe(6, 0, true, 1);
    EXPECT_FALSE(simpler::urma::wait_native_event(f.ctx, f.session, f.event));
    EXPECT_EQ(f.cq_tail[6], 0u);
    EXPECT_EQ(f.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, RegistersEveryActualJettyAndIndependentTarget) {
    RegistrationFixture fixture;

    ASSERT_TRUE(fixture.register_event());
    ASSERT_EQ(fixture.slab.count, 2u);
    EXPECT_EQ(fixture.slab.entries[0].addr, ((static_cast<uint64_t>(6) << 32) | 4));
    EXPECT_EQ(fixture.slab.entries[1].addr, ((static_cast<uint64_t>(7) << 32) | 9));
    EXPECT_EQ(fixture.slab.entries[0].expected_value, 3u);
    EXPECT_EQ(fixture.slab.entries[1].expected_value, 7u);
    EXPECT_EQ(fixture.slab.entries[0].backend_cookie, reinterpret_cast<uint64_t>(fixture.workspace()));
    EXPECT_EQ(fixture.slab.entries[0].completion_type, COMPLETION_TYPE_URMA_EVENT_HANDLE);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, RegistersOnlyActiveSlotsAndRejectsOutOfRangeMask) {
    RegistrationFixture fixture;
    fixture.event.urmaActiveSlotMask = 2;
    ASSERT_TRUE(fixture.register_event());
    ASSERT_EQ(fixture.slab.count, 1u);
    EXPECT_EQ(fixture.slab.entries[0].addr, (uint64_t{7} << 32) | 9);
    EXPECT_EQ(fixture.slab.entries[0].expected_value, 7u);
    fixture.event.urmaActiveSlotMask = 4;
    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 1u);
}

TEST(A5UrmaCompletionKernel, ZeroHandleWithRealTargetsIsRegistered) {
    RegistrationFixture fixture;
    fixture.session.destRankId = 0;
    fixture.session.qpIdxBase = 0;
    fixture.session.cfg.urma.qpCount = 1;
    fixture.info.jettiesPerCore = 1;
    fixture.event.handle = 0;
    fixture.event.urmaJettyBase = 0;
    fixture.event.urmaJettyCount = 1;
    fixture.event.urmaActiveSlotMask = 1;
    fixture.event.urmaTargetBbPerJetty[0] = 0;
    fixture.event.urmaTargetCqePerJetty[0] = 0;

    ASSERT_TRUE(fixture.register_event());
    ASSERT_EQ(fixture.slab.count, 1u);
    EXPECT_EQ(fixture.slab.entries[0].addr, 0u);
    EXPECT_EQ(fixture.slab.entries[0].expected_value, 0u);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, NoCapacityForWholeEventRegistersNothing) {
    RegistrationFixture fixture;
    fixture.ctx.completion_capacity = 1;

    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, ExistingConditionsSurviveCapacityFailure) {
    RegistrationFixture fixture;
    fixture.ctx.completion_capacity = 2;
    fixture.slab.count = 1;
    fixture.slab.entries[0].addr = 0x1234;

    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 1u);
    EXPECT_EQ(fixture.slab.entries[0].addr, 0x1234u);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, FailedPostWithNoSubmittedTargetsFails) {
    RegistrationFixture fixture;
    fixture.event.postFailed = true;
    fixture.event.handle = 0;
    fixture.event.urmaJettyCount = 0;

    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, PartialFailedPostRetainsAllSubmittedTargets) {
    RegistrationFixture fixture;
    fixture.event.postFailed = true;

    EXPECT_FALSE(fixture.register_event());
    ASSERT_EQ(fixture.slab.count, 2u);
    EXPECT_EQ(fixture.slab.entries[0].addr, ((static_cast<uint64_t>(6) << 32) | 4));
    EXPECT_EQ(fixture.slab.entries[1].expected_value, 7u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, InvalidDeferredContextDoesNotWaitOrSucceed) {
    RegistrationFixture fixture;
    fixture.ctx.completion_entries = nullptr;

    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, WrongEngineFailsWithoutWaiting) {
    RegistrationFixture fixture;
    fixture.event.engine = pto::comm::DmaEngine::SDMA;

    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, InvalidJettyRangeRegistersNothing) {
    RegistrationFixture fixture;
    fixture.event.urmaJettyBase = 3;
    fixture.event.urmaJettyCount = 2;

    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, InvalidSessionRegistersNothing) {
    RegistrationFixture fixture;
    fixture.session.valid = false;

    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, RepeatedEventsAppendWithoutLosingEarlierTargets) {
    RegistrationFixture fixture;
    ASSERT_TRUE(fixture.register_event());
    fixture.event.urmaTargetBbPerJetty[0] = 5;
    fixture.event.urmaTargetCqePerJetty[0] = 4;
    fixture.event.handle = (uint64_t{1} << 32) | 5;

    ASSERT_TRUE(fixture.register_event());
    ASSERT_EQ(fixture.slab.count, 4u);
    EXPECT_EQ(fixture.slab.entries[0].addr, ((static_cast<uint64_t>(6) << 32) | 4));
    EXPECT_EQ(fixture.slab.entries[2].addr, ((static_cast<uint64_t>(6) << 32) | 5));
    EXPECT_EQ(fixture.slab.entries[2].expected_value, 4u);
}

TEST(A5UrmaCompletionKernel, CapacityBudgetAccountsForEachParticipatingChunk) {
    RegistrationFixture fixture;
    fixture.ctx.completion_capacity = 8;
    fixture.slab.count = 3;

    EXPECT_TRUE(fixture.preflight(5));
    EXPECT_FALSE(fixture.preflight(6));
    EXPECT_EQ(fixture.slab.count, 3u);
}

TEST(A5UrmaCompletionKernel, InvalidPublishedCountCannotUnderflowCapacity) {
    RegistrationFixture fixture;
    fixture.ctx.completion_capacity = 2;
    fixture.slab.count = 3;

    EXPECT_FALSE(fixture.capacity_available(1));
    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 3u);
    EXPECT_EQ(fixture.event.wait_calls, 0u);
}

TEST(A5UrmaCompletionKernel, FailedContextCannotAdmitMoreWork) {
    RegistrationFixture fixture;
    fixture.slab.error_code = SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;

    EXPECT_FALSE(fixture.capacity_available(1));
    EXPECT_FALSE(fixture.register_event());
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST(A5UrmaCompletionKernel, ChunkBudgetHandlesEmptyBoundaryAndMaximumSize) {
    constexpr uint64_t limit = pto::comm::urma::kUrmaMaxWqeTransferBytes;
    EXPECT_EQ(simpler::urma::chunk_count(0), 0u);
    EXPECT_EQ(simpler::urma::chunk_count(limit), 1u);
    EXPECT_EQ(simpler::urma::chunk_count(limit + 1), 2u);
    EXPECT_EQ(simpler::urma::chunk_count(UINT64_MAX), 1u + (UINT64_MAX - 1u) / limit);
}

TEST(A5UrmaCompletionKernel, OversizedChunkBudgetFailsBeforeQueueAccess) {
    RegistrationFixture fixture;

    EXPECT_FALSE(fixture.preflight(UINT64_MAX));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(fixture.slab.count, 0u);
}

TEST(A5UrmaCompletionKernel, SharedPoolResolvesQueueIndependentlyOfPeer) {
    RegistrationFixture fixture;
    fixture.info.layout = pto::comm::urma::UrmaLayout::SHARED_POOL;
    fixture.info.rowsPerPeer = 1;
    fixture.info.jettyCount = 4;

    ASSERT_TRUE(fixture.register_event());
    ASSERT_EQ(fixture.slab.count, 2u);
    EXPECT_EQ(fixture.slab.entries[0].addr, ((static_cast<uint64_t>(2) << 32) | 4));
    EXPECT_EQ(fixture.slab.entries[1].addr, ((static_cast<uint64_t>(3) << 32) | 9));
}

TEST(A5UrmaCompletionKernel, WholeRequestPreflightAcceptsRoomInEveryQueue) {
    RegistrationFixture fixture;

    EXPECT_TRUE(fixture.preflight(3));
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.sq_head[6], 0u);
    EXPECT_EQ(fixture.sq[6].submittedWqeCount, 0u);
}

TEST(A5UrmaCompletionKernel, PreflightReservesOnlyTheChunksAssignedToEachQueue) {
    RegistrationFixture fixture;
    fixture.ctx.completion_capacity = 3;
    fixture.sq_head[6] = 14;
    fixture.sq[6].submittedWqeCount = 14;
    fixture.sq_head[7] = 15;
    fixture.sq[7].submittedWqeCount = 15;

    EXPECT_TRUE(fixture.preflight(3));
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.sq_doorbell[6], 0u);
    EXPECT_EQ(fixture.sq_doorbell[7], 0u);
}

TEST(A5UrmaCompletionKernel, FullUnusedJettyDoesNotRejectSmallRequest) {
    RegistrationFixture fixture;
    fixture.sq_head[7] = 16;
    fixture.sq[7].submittedWqeCount = 16;

    EXPECT_TRUE(fixture.preflight(1));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.sq_head[7], 16u);
}

TEST(A5UrmaCompletionKernel, SharedPoolKeepsFullGroupCompletionBudget) {
    RegistrationFixture fixture;
    fixture.info.layout = pto::comm::urma::UrmaLayout::SHARED_POOL;
    fixture.info.rowsPerPeer = 1;
    fixture.info.jettyCount = 4;
    fixture.ctx.completion_capacity = 3;

    EXPECT_FALSE(fixture.preflight(2));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(fixture.slab.count, 0u);
}

TEST(A5UrmaCompletionKernel, FullSqInOneJettyRejectsWholeRequest) {
    RegistrationFixture fixture;
    fixture.sq_head[6] = 16;

    EXPECT_FALSE(fixture.preflight(1));
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.sq_head[6], 16u);
    EXPECT_EQ(fixture.sq_head[7], 0u);
    EXPECT_EQ(fixture.sq_doorbell[6], 0u);
    EXPECT_EQ(fixture.sq_doorbell[7], 0u);
}

TEST(A5UrmaCompletionKernel, FullCqInAnotherJettyRejectsWholeRequest) {
    RegistrationFixture fixture;
    fixture.sq[7].submittedWqeCount = 16;

    EXPECT_FALSE(fixture.preflight(2));
    EXPECT_EQ(fixture.slab.count, 0u);
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.sq[7].submittedWqeCount, 16u);
    EXPECT_EQ(fixture.sq_head[6], 0u);
    EXPECT_EQ(fixture.sq_doorbell[6], 0u);
}

TEST(A5UrmaCompletionKernel, PreflightReservesAllChunksBeforeFirstSubmission) {
    RegistrationFixture fixture;
    fixture.sq_head[6] = 14;
    fixture.sq[6].submittedWqeCount = 14;

    EXPECT_FALSE(fixture.preflight(5));
    EXPECT_EQ(fixture.sq_head[6], 14u);
    EXPECT_EQ(fixture.sq[6].submittedWqeCount, 14u);
    EXPECT_EQ(fixture.slab.count, 0u);
}

TEST(A5UrmaCompletionKernel, ExactRemainingRingCapacityCanBeReserved) {
    RegistrationFixture fixture;
    fixture.sq_head[6] = 14;
    fixture.sq[6].submittedWqeCount = 14;

    EXPECT_TRUE(fixture.preflight(3));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.sq_head[6], 14u);
    EXPECT_EQ(fixture.sq[6].submittedWqeCount, 14u);
}

TEST(A5UrmaCompletionKernel, PreflightUsesUnsignedDistancesAcrossCounterWrap) {
    RegistrationFixture fixture;
    fixture.sq_head[6] = 1;
    fixture.sq_tail[6] = UINT32_MAX;
    fixture.sq[6].submittedWqeCount = 2;
    fixture.cq_tail[6] = UINT32_MAX;

    EXPECT_TRUE(fixture.preflight(3));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(fixture.sq_tail[6], UINT32_MAX);
    EXPECT_EQ(fixture.cq_tail[6], UINT32_MAX);
}

TEST(A5UrmaCompletionKernel, CompletionBudgetRejectsBeforeReadingQueueTables) {
    RegistrationFixture fixture;
    fixture.ctx.completion_capacity = 2;
    fixture.info.sqPtr = 0;
    fixture.info.scqPtr = 0;

    EXPECT_FALSE(fixture.preflight(3));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    EXPECT_EQ(fixture.slab.count, 0u);
}

TEST(A5UrmaCompletionKernel, PreflightRejectsMalformedRingDepth) {
    RegistrationFixture fixture;
    fixture.cq[7].depth = 15;

    EXPECT_FALSE(fixture.preflight(1));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.sq_head[6], 0u);
    EXPECT_EQ(fixture.sq_head[7], 0u);
    EXPECT_EQ(fixture.slab.count, 0u);
}

TEST(A5UrmaCompletionKernel, PreflightRejectsJettyOutsideWorkspace) {
    RegistrationFixture fixture;
    fixture.session.qpIdxBase = 3;

    EXPECT_FALSE(fixture.preflight(1));
    EXPECT_EQ(fixture.slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(fixture.sq_head[7], 0u);
    EXPECT_EQ(fixture.slab.count, 0u);
}

class A5UrmaSessionBinding : public testing::TestWithParam<pto::comm::urma::UrmaLayout>,
                             public RegistrationFixture {
protected:
    PostScript script;

    void SetUp() override {
        info.layout = GetParam();
        if (info.layout == pto::comm::urma::UrmaLayout::SHARED_POOL) {
            info.rowsPerPeer = 1;
            info.jettyCount = 4;
        }
        script.post_from_queue = true;
        active_script = &script;
    }
    void TearDown() override { active_script = nullptr; }

    uint32_t first_row() const { return info.layout == pto::comm::urma::UrmaLayout::PER_PEER ? 6 : 2; }

    bool put(AsyncCtx &task, uint8_t *root, uint32_t peer) {
        using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
        using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
        using Tensor = pto::GlobalTensor<float, Shape, Stride>;
        Tensor dst({0x100000000ULL}, Shape(1, 1, 1, 1, 8), Stride(8, 8, 8, 8, 1));
        Tensor src({0x200000000ULL}, Shape(1, 1, 1, 1, 8), Stride(8, 8, 8, 8, 1));
        return send_request_entry(task, UrmaTput(dst, src, root, peer));
    }

    void post_two_unretired_tasks(DeferredCompletionSlab &next_slab) {
        const uint32_t row = first_row();
        sq_head[row] = 15;
        sq[row].submittedWqeCount = 15;
        sq_tail[row] = 14;
        cq_tail[row] = 14;
        cq_doorbell[row] = 14;
        ASSERT_TRUE(put(ctx, workspace(), 1));
        ASSERT_EQ(sq_head[row], 16u);
        ASSERT_EQ(sq[row].submittedWqeCount, 16u);
        ASSERT_EQ(sq_tail[row], 14u);
        ASSERT_EQ(cq_tail[row], 14u);
        ASSERT_EQ(slab.count, 1u);

        AsyncCtx next = AsyncCtx::make(TaskId::make(0, 99), &next_slab);
        EXPECT_NE(TaskId::to_uint64(next.task_token), TaskId::to_uint64(ctx.task_token));
        ASSERT_TRUE(put(next, workspace(), 1));
        ASSERT_EQ(next_slab.count, 1u);
        EXPECT_EQ(sq_head[row], 17u);
        EXPECT_EQ(sq[row].submittedWqeCount, 17u);
        EXPECT_EQ(sq_tail[row], 14u);
        EXPECT_EQ(cq_tail[row], 14u);
        EXPECT_EQ(cq_doorbell[row], 14u);
        EXPECT_EQ(slab.entries[0].addr, (static_cast<uint64_t>(row) << 32) | 16u);
        EXPECT_EQ(slab.entries[0].expected_value, 16u);
        EXPECT_EQ(next_slab.entries[0].addr, (static_cast<uint64_t>(row) << 32) | 17u);
        EXPECT_EQ(next_slab.entries[0].expected_value, 17u);
        EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
        EXPECT_EQ(next_slab.error_code, SIMPLER_ERROR_NONE);
    }

    void set_cqe(uint32_t sequence, bool ready, uint32_t status = 0) {
        UrmaQueueFixtureStorage::set_cqe(first_row(), sequence, ready, status);
    }

    CompletionPollResult poll(const volatile DeferredCompletionEntry &entry) {
        simpler::comm::async::HostAtomicIo io;
        const auto token = simpler::comm::async::urma::event_token(
            static_cast<uint32_t>(entry.addr >> 32), static_cast<uint32_t>(entry.addr), entry.expected_value,
            entry.backend_cookie
        );
        return simpler::comm::async::urma::poll(token, io);
    }
};

TEST_P(A5UrmaSessionBinding, CrossTaskReusePreservesOutstandingTargetsAcrossWrap) {
    DeferredCompletionSlab next_slab{};
    post_two_unretired_tasks(next_slab);
    ASSERT_EQ(next_slab.count, 1u);
    set_cqe(14, false);
    set_cqe(15, true);
    set_cqe(16, true);
    EXPECT_EQ(poll(next_slab.entries[0]).state, CompletionPollState::PENDING);
    EXPECT_EQ(sq_tail[first_row()], 14u);
    EXPECT_EQ(cq_tail[first_row()], 14u);

    set_cqe(14, true);
    EXPECT_EQ(poll(next_slab.entries[0]).state, CompletionPollState::READY);
    EXPECT_EQ(poll(slab.entries[0]).state, CompletionPollState::READY);
    EXPECT_EQ(sq_tail[first_row()], 17u);
    EXPECT_EQ(cq_tail[first_row()], 17u);
    EXPECT_EQ(cq_doorbell[first_row()], 17u);
    EXPECT_EQ(sq_head[first_row()], 17u);
    EXPECT_EQ(sq[first_row()].submittedWqeCount, 17u);
}

TEST_P(A5UrmaSessionBinding, CrossTaskReuseCannotHideAnOlderRequestError) {
    DeferredCompletionSlab next_slab{};
    post_two_unretired_tasks(next_slab);
    ASSERT_EQ(next_slab.count, 1u);
    set_cqe(14, true);
    set_cqe(15, true, 7);
    set_cqe(16, true);
    EXPECT_EQ(poll(next_slab.entries[0]).state, CompletionPollState::FAILED);
    EXPECT_EQ(poll(slab.entries[0]).state, CompletionPollState::FAILED);
    EXPECT_EQ(sq_tail[first_row()], 14u);
    EXPECT_EQ(cq_tail[first_row()], 14u);
    EXPECT_EQ(cq_doorbell[first_row()], 14u);
}

TEST_P(A5UrmaSessionBinding, RegistersCompletionForEachRequestedPeer) {
    ASSERT_TRUE(put(ctx, workspace(), 1));
    ctx.task_token = TaskId::make(0, 99);
    ASSERT_TRUE(put(ctx, workspace(), 0));

    ASSERT_EQ(script.submissions.size(), 2u);
    EXPECT_EQ(script.submissions[0].peer, 1u);
    EXPECT_EQ(script.submissions[1].peer, 0u);
    ASSERT_EQ(slab.count, 2u);
    EXPECT_EQ(slab.entries[0].addr, (static_cast<uint64_t>(first_row()) << 32) | 1);
    const uint32_t posts = info.layout == pto::comm::urma::UrmaLayout::SHARED_POOL ? 2 : 1;
    EXPECT_EQ(slab.entries[1].addr, (uint64_t{2} << 32) | posts);
}

TEST_P(A5UrmaSessionBinding, RejectsMalformedLayoutAndQueueGeometry) {
    const auto reject = [&] {
        slab.error_code = SIMPLER_ERROR_NONE;
        EXPECT_FALSE(put(ctx, workspace(), 1));
        EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_TRUE(script.submissions.empty());
        EXPECT_EQ(slab.count, 0u);
    };
    info.layout = static_cast<pto::comm::urma::UrmaLayout>(99);
    reject();
    info.layout = GetParam();
    info.jettiesPerCore = 0;
    reject();
    info.jettiesPerCore = 9;
    reject();
    info.jettiesPerCore = 2;
    info.jettyCount = 3;
    reject();
}

TEST_P(A5UrmaSessionBinding, RejectsMissingWorkspaceAndOutOfRangePeer) {
    EXPECT_FALSE(put(ctx, nullptr, 1));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    slab.error_code = SIMPLER_ERROR_NONE;
    EXPECT_FALSE(put(ctx, workspace(), info.rankCount));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(slab.count, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    QueueLayouts, A5UrmaSessionBinding,
    testing::Values(pto::comm::urma::UrmaLayout::PER_PEER, pto::comm::urma::UrmaLayout::SHARED_POOL)
);

class A5UrmaChunkedSubmission : public testing::TestWithParam<UrmaOp>,
                                public RegistrationFixture {
protected:
    static constexpr uint64_t kLimit = pto::comm::urma::kUrmaMaxWqeTransferBytes;
    static constexpr uint64_t kElements = 2 * (kLimit / sizeof(float)) + 8192;
    static constexpr uint64_t kDstBase = 0x100000000ULL;
    static constexpr uint64_t kSrcBase = 0x200000000ULL;
    PostScript script;

    void SetUp() override {
        total_wait_calls = 0;
        TestEvent outcome = event;
        --outcome.urmaTargetBbPerJetty[0];
        --outcome.urmaTargetCqePerJetty[0];
        for (uint32_t chunk = 0; chunk < 3; ++chunk) {
            const uint32_t slot = chunk % 2;
            ++outcome.urmaTargetBbPerJetty[slot];
            ++outcome.urmaTargetCqePerJetty[slot];
            script.events.push_back(outcome);
        }
        active_script = &script;
    }
    void TearDown() override { active_script = nullptr; }

    template <typename T = float>
    bool submit(uint64_t elements = kElements) {
        return with_runtime([&](auto &runtime) {
            return submit_with<T>(runtime, elements);
        });
    }

    template <typename T = float, typename Runtime>
    bool submit_with(Runtime &adapter, uint64_t elements = kElements) {
        using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
        using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
        using Tensor = pto::GlobalTensor<T, Shape, Stride>;
        Tensor dst({kDstBase}, Shape(1, 1, 1, 1, elements), Stride(elements, elements, elements, elements, 1));
        Tensor src({kSrcBase}, Shape(1, 1, 1, 1, elements), Stride(elements, elements, elements, elements, 1));
        return simpler::urma::submit_chunked_urma_request(
            adapter, UrmaRequestDescriptor<Tensor, Tensor>{GetParam(), dst, src, workspace(), session.destRankId}
        );
    }

    void expect_consumer_blocked() {
        auto context = std::make_unique<SchedulerContext>();
        auto scheduler = std::make_unique<SchedulerState>();
        auto header = std::make_unique<SharedMemoryHeader>();
        scheduler->sm_header = header.get();
        header->sched_error_code.store(SIMPLER_ERROR_NONE);
        ChipTaskSlotState producer{}, consumer{};
        TaskPayload payload{};
        TaskDescriptor task{};
        TaskId::assign(task.task_id, ctx.task_token);
        producer.task = &task;
        producer.payload = &payload;
        producer.total_required_subtasks = 1;
        producer.task_state.store(CHIP_TASK_PENDING);
        consumer.fanin_count = 2;
        consumer.fanin_refcount.store(0);
        consumer.task_state.store(CHIP_TASK_PENDING);
        DepListEntry edge{&consumer, nullptr};
        producer.fanout_head = &edge;
        producer.fanout_count = 1;
        int32_t completed = 0, release_count = 0;
        ChipTaskSlotState *release[1]{};

        SchedulerRetirementTestPeer::finish_failed_submission(
            *context, *scheduler, slab, producer, completed, release, release_count
        );
        EXPECT_TRUE(context->is_completed());
        EXPECT_EQ(header->sched_error_code.load(), slab.error_code);
        EXPECT_EQ(producer.completed_subtasks.load(), 0);
        EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
        ASSERT_EQ(consumer.fanin_refcount.load(), 0);
        EXPECT_EQ(consumer.task_state.load(), CHIP_TASK_PENDING);
        EXPECT_EQ(completed, 0);
        EXPECT_EQ(release_count, 0);

        // The same edge releases a dependency when normal completion is called.
        // This checks the fanout wiring, rather than observing an unrelated slot.
        scheduler->on_task_complete(producer);
        EXPECT_EQ(consumer.fanin_refcount.load(), 1);
    }
};

TEST_P(A5UrmaChunkedSubmission, PostsEveryChunkOnceWithExactOffsetsAndPackedExtents) {
    ASSERT_TRUE(submit());
    ASSERT_EQ(script.submissions.size(), 3u);
    const uint64_t offsets[] = {0, kLimit, 2 * kLimit};
    const int64_t lengths[] = {kLimit / sizeof(float), kLimit / sizeof(float), 8192};
    for (size_t i = 0; i < script.submissions.size(); ++i) {
        const auto &post = script.submissions[i];
        EXPECT_EQ(post.put, GetParam() == UrmaOp::TPUT);
        EXPECT_EQ(post.dst, kDstBase + offsets[i]);
        EXPECT_EQ(post.src, kSrcBase + offsets[i]);
        EXPECT_EQ(post.shape, (std::array<int64_t, 5>{1, 1, 1, 1, lengths[i]}));
        EXPECT_EQ(post.stride, (std::array<int64_t, 5>{lengths[i], lengths[i], lengths[i], lengths[i], 1}));
    }
    EXPECT_EQ(slab.count, 3u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(total_wait_calls, 0u);
}

TEST_P(A5UrmaChunkedSubmission, RotatesActualQueuePostsWithinOneLargeRequest) {
    script.post_from_queue = true;
    ASSERT_TRUE(submit());
    ASSERT_EQ(script.submissions.size(), 3u);
    EXPECT_EQ(sq_head[6], 2u);
    EXPECT_EQ(sq[6].submittedWqeCount, 2u);
    EXPECT_EQ(sq_doorbell[6], 2u);
    EXPECT_EQ(sq_head[7], 1u);
    EXPECT_EQ(sq[7].submittedWqeCount, 1u);
    EXPECT_EQ(sq_doorbell[7], 1u);
    ASSERT_EQ(slab.count, 3u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{6} << 32) | 1);
    EXPECT_EQ(slab.entries[1].addr, (uint64_t{7} << 32) | 1);
    EXPECT_EQ(slab.entries[2].addr, (uint64_t{6} << 32) | 2);
    EXPECT_EQ(slab.entries[0].expected_value, 1u);
    EXPECT_EQ(slab.entries[1].expected_value, 1u);
    EXPECT_EQ(slab.entries[2].expected_value, 2u);
    EXPECT_EQ(sq_tail[6], 0u);
    EXPECT_EQ(sq_tail[7], 0u);
    EXPECT_EQ(cq_tail[6], 0u);
    EXPECT_EQ(cq_tail[7], 0u);
}

TEST_P(A5UrmaChunkedSubmission, QueueUsageMatchesChunkBoundariesAndTail) {
    script.post_from_queue = true;
    for (const uint64_t bytes :
         {kLimit - sizeof(float), kLimit, kLimit + sizeof(float), 2 * kLimit, 2 * kLimit + 32768}) {
        SCOPED_TRACE(bytes);
        sq_head.fill(0);
        for (auto &queue : sq)
            queue.submittedWqeCount = 0;
        slab.count = 0;
        script.submissions.clear();
        ASSERT_TRUE(submit(bytes / sizeof(float)));
        const uint32_t chunks = bytes > 2 * kLimit ? 3 : (bytes > kLimit ? 2 : 1);
        EXPECT_EQ(sq_head[6], (chunks + 1) / 2);
        EXPECT_EQ(sq_head[7], chunks / 2);
        EXPECT_EQ(slab.count, chunks);
        ASSERT_EQ(script.submissions.size(), chunks);
        uint64_t posted_bytes = 0;
        for (const auto &post : script.submissions) {
            const uint64_t length = post.shape[4] * sizeof(float);
            EXPECT_LE(length, kLimit);
            EXPECT_EQ(post.dst, kDstBase + posted_bytes);
            EXPECT_EQ(post.src, kSrcBase + posted_bytes);
            posted_bytes += length;
        }
        EXPECT_EQ(posted_bytes, bytes);
    }
}

TEST_P(A5UrmaChunkedSubmission, ConsecutiveSmallRequestsStartAtFirstJetty) {
    script.post_from_queue = true;
    for (uint32_t request = 0; request < 3; ++request)
        ASSERT_TRUE(submit(8));
    EXPECT_EQ(sq_head[6], 3u);
    EXPECT_EQ(sq[6].submittedWqeCount, 3u);
    EXPECT_EQ(sq_head[7], 0u);
    EXPECT_EQ(sq[7].submittedWqeCount, 0u);
    ASSERT_EQ(slab.count, 3u);
    for (uint32_t request = 0; request < 3; ++request) {
        EXPECT_EQ(slab.entries[request].addr, (uint64_t{6} << 32) | (request + 1));
        EXPECT_EQ(slab.entries[request].expected_value, request + 1);
    }
}

TEST_P(A5UrmaChunkedSubmission, SingleJettyKeepsEveryChunkOnItsQueue) {
    script.post_from_queue = true;
    session_build_result = {1, 1};
    info.jettiesPerCore = 1;
    ASSERT_TRUE(submit());
    EXPECT_EQ(sq_head[5], 3u);
    ASSERT_EQ(slab.count, 3u);
    for (uint32_t chunk = 0; chunk < 3; ++chunk) {
        EXPECT_EQ(slab.entries[chunk].addr, (uint64_t{5} << 32) | (chunk + 1));
        EXPECT_EQ(slab.entries[chunk].expected_value, chunk + 1);
    }
    EXPECT_EQ(sq_head[4], 0u);
    EXPECT_EQ(sq_head[6], 0u);
}

TEST_P(A5UrmaChunkedSubmission, ThreeJettiesDistributeWholeChunksAndTail) {
    script.post_from_queue = true;
    info.jettiesPerCore = 3;
    info.rowsPerPeer = 3;
    info.jettyCount = 6;
    session_build_result = {0, 3};
    ASSERT_TRUE(submit(3 * kLimit / sizeof(float) + 8192));
    EXPECT_EQ(sq_head[3], 2u);
    EXPECT_EQ(sq_head[4], 1u);
    EXPECT_EQ(sq_head[5], 1u);
    ASSERT_EQ(slab.count, 4u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{3} << 32) | 1);
    EXPECT_EQ(slab.entries[1].addr, (uint64_t{4} << 32) | 1);
    EXPECT_EQ(slab.entries[2].addr, (uint64_t{5} << 32) | 1);
    EXPECT_EQ(slab.entries[3].addr, (uint64_t{3} << 32) | 2);
}

TEST_P(A5UrmaChunkedSubmission, NextTaskPreservesBothUnretiredQueueTargets) {
    script.post_from_queue = true;
    ASSERT_TRUE(submit());
    DeferredCompletionSlab next_slab{};
    ctx = AsyncCtx::make(TaskId::make(0, 99), &next_slab);
    ASSERT_TRUE(submit());
    ASSERT_EQ(slab.count, 3u);
    ASSERT_EQ(next_slab.count, 3u);
    EXPECT_EQ(slab.entries[2].addr, (uint64_t{6} << 32) | 2);
    EXPECT_EQ(slab.entries[1].addr, (uint64_t{7} << 32) | 1);
    EXPECT_EQ(next_slab.entries[0].addr, (uint64_t{6} << 32) | 3);
    EXPECT_EQ(next_slab.entries[1].addr, (uint64_t{7} << 32) | 2);
    EXPECT_EQ(next_slab.entries[2].addr, (uint64_t{6} << 32) | 4);
    EXPECT_EQ(sq_head[6], 4u);
    EXPECT_EQ(sq_head[7], 2u);
    EXPECT_EQ(sq_tail[6], 0u);
    EXPECT_EQ(sq_tail[7], 0u);
    EXPECT_EQ(cq_tail[6], 0u);
    EXPECT_EQ(cq_tail[7], 0u);
}

TEST_P(A5UrmaChunkedSubmission, BothQueueTargetsSurviveCounterWrap) {
    script.post_from_queue = true;
    for (uint32_t row : {6u, 7u}) {
        sq_head[row] = UINT32_MAX;
        sq[row].submittedWqeCount = UINT32_MAX;
        sq_tail[row] = UINT32_MAX - 1;
        cq_tail[row] = UINT32_MAX - 1;
    }
    ASSERT_TRUE(submit());
    ASSERT_EQ(slab.count, 3u);
    EXPECT_EQ(slab.entries[0].addr, uint64_t{6} << 32);
    EXPECT_EQ(slab.entries[1].addr, uint64_t{7} << 32);
    EXPECT_EQ(slab.entries[2].addr, (uint64_t{6} << 32) | 1);
    EXPECT_EQ(slab.entries[0].expected_value, 0u);
    EXPECT_EQ(slab.entries[1].expected_value, 0u);
    EXPECT_EQ(slab.entries[2].expected_value, 1u);
    EXPECT_EQ(sq_tail[6], UINT32_MAX - 1);
    EXPECT_EQ(sq_tail[7], UINT32_MAX - 1);

    DeviceArena sm_arena, sched_arena;
    auto scheduler = std::make_unique<SchedulerState>();
    auto *sm = simpler::ut::make_shared_memory(sm_arena, CHIP_TASK_WINDOW_SIZE, CHIP_HEAP_SIZE);
    ASSERT_NE(sm, nullptr);
    const auto layout = SchedulerState::reserve_layout(sched_arena);
    ASSERT_NE(sched_arena.commit(), nullptr);
    ASSERT_TRUE(scheduler->init_data_from_layout(layout, sched_arena, sm->header));
    scheduler->wire_arena_pointers(layout, sched_arena);
    ChipTaskSlotState producer{}, consumer{};
    TaskPayload payload{};
    producer.task_state.store(CHIP_TASK_PENDING);
    producer.active_mask = LaneMask::aiv0();
    producer.total_required_subtasks = 1;
    producer.logical_block_num = 1;
    producer.payload = &payload;
    TaskPayload consumer_payload{};
    TaskDescriptor consumer_task{};
    consumer.payload = &consumer_payload;
    consumer.task = &consumer_task;
    consumer.task_state.store(CHIP_TASK_PENDING);
    consumer.active_mask = LaneMask::aiv0();
    consumer.logical_block_num = 1;
    consumer.total_required_subtasks = 1;
    consumer.fanin_count = 1;
    consumer.fanin_refcount.store(0);
    auto &ready = scheduler->ready_queues[static_cast<int32_t>(consumer.active_mask.to_shape())];
    DepListEntry edge{&consumer, nullptr};
    producer.fanout_head = &edge;
    producer.fanout_count = 1;
    auto &waits = scheduler->async_wait_list;
    waits.count = 1;
    auto &entry = waits.entries[0];
    entry.slot_state = &producer;
    entry.task_token = ctx.task_token;
    entry.normal_done = true;
    int32_t error = SIMPLER_ERROR_NONE;
    for (uint32_t i = 0; i < slab.count; ++i) {
        const auto &condition = slab.entries[i];
        ASSERT_TRUE(waits.append_condition_locked(
            entry, condition.addr, condition.backend_cookie, condition.expected_value, ASYNC_ENGINE_URMA,
            COMPLETION_TYPE_URMA_EVENT_HANDLE, error
        ));
    }
    ASSERT_EQ(error, SIMPLER_ERROR_NONE);
    for (uint32_t row : {6u, 7u}) {
        set_cqe(row, UINT32_MAX - 1, false);
        set_cqe(row, UINT32_MAX, false);
    }
    set_cqe(6, 0, false);
    ChipTaskSlotState *releases[1]{};
    int32_t release_count = 0;
    auto poll = [&] {
        return waits.poll_and_complete<false>(nullptr, scheduler.get(), releases, release_count, 1);
    };
    auto expect_pending = [&](int32_t remaining) {
        const auto result = poll();
        EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
        EXPECT_EQ(result.completed, 0);
        EXPECT_EQ(release_count, 0);
        EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
        EXPECT_EQ(consumer.fanin_refcount.load(), 0);
        EXPECT_EQ(ready.pop(), nullptr);
        ASSERT_EQ(waits.count, 1);
        EXPECT_EQ(waits.entries[0].waiting_completion_count, remaining);
    };
    // The two row-6 targets (bb=0/cqe=0 and bb=1/cqe=1) fold into the later
    // one at append time, so the entry tracks two conditions instead of three.
    expect_pending(2);
    for (uint32_t sequence : {UINT32_MAX - 1, UINT32_MAX, 0u})
        set_cqe(6, sequence, true);
    expect_pending(1);
    EXPECT_EQ(sq_tail[6], 1u);
    EXPECT_EQ(cq_tail[6], 1u);
    EXPECT_EQ(sq_tail[7], UINT32_MAX - 1);
    EXPECT_EQ(cq_tail[7], UINT32_MAX - 1);
    // Completing only the older CQE must not satisfy the wrapped zero target.
    set_cqe(7, UINT32_MAX - 1, true);
    expect_pending(1);
    set_cqe(7, UINT32_MAX, true);
    const auto complete = poll();
    EXPECT_EQ(complete.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(complete.completed, 1);
    EXPECT_EQ(release_count, 1);
    EXPECT_EQ(releases[0], &producer);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_COMPLETED);
    EXPECT_EQ(consumer.fanin_refcount.load(), 1);
    EXPECT_EQ(ready.pop(), &consumer);
    EXPECT_EQ(ready.pop(), nullptr);
    EXPECT_EQ(sq_tail[7], 0u);
    EXPECT_EQ(cq_tail[7], 0u);
    EXPECT_EQ(waits.count, 0);
}

TEST_P(A5UrmaChunkedSubmission, FoldKeepsInconsistentBbCqeTarget) {
    DeviceArena sm_arena, sched_arena;
    auto scheduler = std::make_unique<SchedulerState>();
    auto *sm = simpler::ut::make_shared_memory(sm_arena, CHIP_TASK_WINDOW_SIZE, CHIP_HEAP_SIZE);
    ASSERT_NE(sm, nullptr);
    const auto layout = SchedulerState::reserve_layout(sched_arena);
    ASSERT_NE(sched_arena.commit(), nullptr);
    ASSERT_TRUE(scheduler->init_data_from_layout(layout, sched_arena, sm->header));
    scheduler->wire_arena_pointers(layout, sched_arena);
    ChipTaskSlotState producer{}, consumer{};
    TaskPayload payload{};
    TaskDescriptor consumer_task{};
    producer.task_state.store(CHIP_TASK_PENDING);
    producer.active_mask = LaneMask::aiv0();
    producer.total_required_subtasks = 1;
    producer.logical_block_num = 1;
    producer.payload = &payload;
    TaskPayload consumer_payload{};
    consumer.payload = &consumer_payload;
    consumer.task = &consumer_task;
    consumer.task_state.store(CHIP_TASK_PENDING);
    consumer.active_mask = LaneMask::aiv0();
    consumer.logical_block_num = 1;
    consumer.total_required_subtasks = 1;
    consumer.fanin_count = 1;
    consumer.fanin_refcount.store(0);
    auto &ready = scheduler->ready_queues[static_cast<int32_t>(consumer.active_mask.to_shape())];
    DepListEntry edge{&consumer, nullptr};
    producer.fanout_head = &edge;
    producer.fanout_count = 1;
    auto &waits = scheduler->async_wait_list;
    waits.count = 1;
    auto &entry = waits.entries[0];
    entry.slot_state = &producer;
    entry.task_token = ctx.task_token;
    entry.normal_done = true;
    constexpr uint64_t row = 6;
    const uint64_t workspace_addr = reinterpret_cast<uint64_t>(workspace());
    int32_t error = SIMPLER_ERROR_NONE;
    // One CQE can advance only one BB, so (bb=2, cqe=1) is inconsistent.
    ASSERT_TRUE(waits.append_condition_locked(
        entry, (row << 32) | 2u, workspace_addr, 1, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    // The later (bb=2, cqe=2) must not fold the invalid target away.
    ASSERT_TRUE(waits.append_condition_locked(
        entry, (row << 32) | 2u, workspace_addr, 2, ASYNC_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, error
    ));
    ASSERT_EQ(entry.condition_count, 2);
    UrmaQueueFixtureStorage<16>::set_cqe(6, 0, true, 0, 0, 0);
    UrmaQueueFixtureStorage<16>::set_cqe(6, 1, true, 0, 0, 1);
    ChipTaskSlotState *releases[1]{};
    int32_t release_count = 0;
    const auto result = waits.poll_and_complete<false>(nullptr, scheduler.get(), releases, release_count, 1);
    EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(result.completed, 0);
    EXPECT_EQ(release_count, 0);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
    EXPECT_EQ(consumer.fanin_refcount.load(), 0);
    EXPECT_EQ(ready.pop(), nullptr);
}

TEST_P(A5UrmaChunkedSubmission, SecondChunkPartialFailureRetainsTargetsAndBlocksConsumer) {
    script.events[1].postFailed = true;
    ASSERT_FALSE(submit());
    ASSERT_EQ(script.submissions.size(), 2u);
    ASSERT_EQ(slab.count, 2u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{6} << 32) | 4);
    EXPECT_EQ(slab.entries[0].expected_value, 3u);
    EXPECT_EQ(slab.entries[1].addr, (uint64_t{7} << 32) | 10);
    EXPECT_EQ(slab.entries[1].expected_value, 8u);
    for (uint32_t i = 0; i < slab.count; ++i)
        EXPECT_EQ(slab.entries[i].backend_cookie, reinterpret_cast<uint64_t>(workspace()));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    set_request_error(simpler::urma::RequestError::REGISTRATION_FAILED);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(total_wait_calls, 0u);
    expect_consumer_blocked();
}

TEST_P(A5UrmaChunkedSubmission, SecondChunkUnsubmittedFailureKeepsFirstChunkTargets) {
    script.events[1].postFailed = true;
    script.events[1].handle = 0;
    script.events[1].urmaJettyCount = 0;
    ASSERT_FALSE(submit());
    ASSERT_EQ(script.submissions.size(), 2u);
    ASSERT_EQ(slab.count, 1u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{6} << 32) | 4);
    EXPECT_EQ(slab.entries[0].expected_value, 3u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    expect_consumer_blocked();
}

TEST_P(A5UrmaChunkedSubmission, WholeRequestBudgetRejectsBeforeFirstPost) {
    ctx.completion_capacity = 2;
    EXPECT_FALSE(submit());
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
}

TEST_P(A5UrmaChunkedSubmission, ExistingErrorRejectsBeforePostingAndStaysFirst) {
    slab.error_code = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
    EXPECT_FALSE(submit());
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
}

TEST_P(A5UrmaChunkedSubmission, SessionFailureDoesNotPost) {
    session_build_result.valid = false;
    EXPECT_FALSE(submit());
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaChunkedSubmission, EmptyRequestSucceedsWithoutUsableQueues) {
    info.jettiesPerCore = 0;
    EXPECT_TRUE(submit(0));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
}

namespace {
struct IndependentRuntime {
    uint64_t capacity{8};
    uint64_t reserved{};
    uint32_t finishes{};
    bool reject_reservation{};
    bool failed{};
    simpler::urma::RequestError error{};
    std::vector<simpler::urma::CompletionTarget> targets;

    bool capacity_available(uint64_t count) const { return !failed && count <= capacity - targets.size(); }
    bool reserve(uint64_t count) {
        EXPECT_TRUE(active_script->submissions.empty());
        if (reject_reservation) return false;
        reserved = count;
        return true;
    }
    bool register_target(const simpler::urma::CompletionTarget &target) {
        EXPECT_LT(targets.size(), reserved);
        targets.push_back(target);
        return true;
    }
    void set_error(simpler::urma::RequestError value) {
        if (!failed) error = value;
        failed = true;
    }
    bool finish() {
        ++finishes;
        return !failed;
    }
};
}  // namespace

TEST_P(A5UrmaChunkedSubmission, IndependentRuntimeReceivesExactQueueTargets) {
    IndependentRuntime adapter;
    ASSERT_TRUE(submit_with(adapter));
    ASSERT_EQ(adapter.targets.size(), 3u);
    EXPECT_EQ(adapter.reserved, 3u);
    EXPECT_EQ(adapter.finishes, 1u);
    EXPECT_EQ(slab.count, 0u);
    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_EQ(adapter.targets[i].workspace, workspace());
        EXPECT_EQ(adapter.targets[i].queue_row, 6 + i % 2);
        EXPECT_EQ(adapter.targets[i].target_bb, script.events[i].urmaTargetBbPerJetty[i % 2]);
        EXPECT_EQ(adapter.targets[i].target_cqe, script.events[i].urmaTargetCqePerJetty[i % 2]);
    }
}

TEST_P(A5UrmaChunkedSubmission, FailedReservationDoesNotPost) {
    IndependentRuntime adapter;
    adapter.reject_reservation = true;
    EXPECT_FALSE(submit_with(adapter));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_TRUE(adapter.targets.empty());
    EXPECT_EQ(adapter.finishes, 0u);
    EXPECT_EQ(adapter.error, simpler::urma::RequestError::REGISTRATION_FAILED);
}

TEST_P(A5UrmaChunkedSubmission, PartialFailureFinishesReservationWithSubmittedPrefix) {
    IndependentRuntime adapter;
    script.events[1].postFailed = true;
    EXPECT_FALSE(submit_with(adapter));
    ASSERT_EQ(script.submissions.size(), 2u);
    ASSERT_EQ(adapter.targets.size(), 2u);
    EXPECT_EQ(adapter.targets[1].target_bb, script.events[1].urmaTargetBbPerJetty[1]);
    EXPECT_EQ(adapter.targets[1].target_cqe, script.events[1].urmaTargetCqePerJetty[1]);
    EXPECT_EQ(adapter.finishes, 1u);
    EXPECT_EQ(adapter.error, simpler::urma::RequestError::INVALID);
    EXPECT_EQ(total_wait_calls, 0u);
}

INSTANTIATE_TEST_SUITE_P(GetAndPut, A5UrmaChunkedSubmission, testing::Values(UrmaOp::TGET, UrmaOp::TPUT));

class A5UrmaDescriptorSubmission : public testing::TestWithParam<UrmaOp>,
                                   public RegistrationFixture {
protected:
    PostScript script;
    AsyncSession bound_session{};
    std::array<uint8_t, 32> local{}, remote{};
    pto::comm::GatherSegment put_src{local.data(), 32};
    uint32_t gather_peer{1};

    void SetUp() override {
        active_script = &script;
        ASSERT_TRUE(BuildAsyncSession<DmaEngine::URMA>(workspace(), 1, bound_session));
        bound_session.rt.urma.nextWqeSeq = 1;
        event.urmaActiveSlotMask = 2;
        event.handle = (uint64_t{1} << 32) | (bound_session.destRankId + 1);
        event.urmaJettyBase = bound_session.qpIdxBase;
        event.urmaTargetBbPerJetty.fill(12);
        event.urmaTargetCqePerJetty.fill(11);
        script.events.push_back(event);
    }

    void TearDown() override { active_script = nullptr; }

    template <typename Binding>
    bool submit_with(Binding &binding, uint32_t segment_count = 1) {
        return send_request_entry(ctx, UrmaTput(remote.data(), &put_src, segment_count, gather_peer), binding);
    }

    bool submit(uint32_t segment_count = 1) { return submit_with(bound_session, segment_count); }

    bool submit_tensor(uint32_t peer, uint64_t elements = 8, AsyncSession *bound = nullptr) {
        using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
        using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
        using Tensor = pto::GlobalTensor<float, Shape, Stride>;
        Tensor dst({0x100000000ULL}, Shape(1, 1, 1, 1, elements), Stride(elements, elements, elements, elements, 1));
        Tensor src({0x200000000ULL}, Shape(1, 1, 1, 1, elements), Stride(elements, elements, elements, elements, 1));
        const auto domain = managed_workspace();
        const auto request =
            GetParam() == UrmaOp::TGET ? UrmaTget(dst, src, domain, peer) : UrmaTput(dst, src, domain, peer);
        return bound != nullptr ? send_request_entry(ctx, request, *bound) : send_request_entry(ctx, request);
    }
};

TEST_P(A5UrmaDescriptorSubmission, PostsWithCallerSessionAndRegistersEndProgress) {
    ASSERT_TRUE(submit());
    EXPECT_EQ(script.descriptor_session, &bound_session);
    EXPECT_EQ(script.descriptor_dst, remote.data());
    EXPECT_EQ(script.descriptor_src, &put_src);
    EXPECT_EQ(script.descriptor_segment_count, 1u);
    EXPECT_EQ(script.descriptor_peer, gather_peer);
    ASSERT_EQ(slab.count, 1u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{7} << 32) | 12);
    EXPECT_EQ(slab.entries[0].expected_value, 11u);
    EXPECT_EQ(slab.entries[0].backend_cookie, reinterpret_cast<uint64_t>(workspace()));
    const auto &entry = slab.entries[0];
    EXPECT_EQ(entry.completion_type, COMPLETION_TYPE_URMA_EVENT_HANDLE);
    // The CQ tail already reached the event's begin sequence when the AIV returned.
    cq_tail[7] = 10;
    sq_tail[7] = 11;
    auto poll = [&] {
        simpler::comm::async::HostAtomicIo io;
        const auto token = simpler::comm::async::urma::event_token(
            static_cast<uint32_t>(entry.addr >> 32), static_cast<uint32_t>(entry.addr), entry.expected_value,
            entry.backend_cookie
        );
        return simpler::comm::async::urma::poll(token, io);
    };
    EXPECT_EQ(poll().state, CompletionPollState::PENDING);
    set_cqe(7, 10, true, 0, 0, 11);
    EXPECT_EQ(poll().state, CompletionPollState::READY);
    EXPECT_EQ(cq_tail[7], 11u);
    EXPECT_EQ(sq_tail[7], 12u);
}

TEST_P(A5UrmaDescriptorSubmission, BuildsSessionForDescriptorRequest) {
    script.events[0].urmaActiveSlotMask = 1;
    const auto domain = managed_workspace();

    ASSERT_TRUE(submit_with(domain));
    EXPECT_EQ(script.descriptor_peer, gather_peer);
    EXPECT_EQ(script.descriptor_workspace, workspace());
    ASSERT_EQ(slab.count, 1u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{6} << 32) | 12);
    EXPECT_EQ(slab.entries[0].expected_value, 11u);
    EXPECT_EQ(slab.entries[0].backend_cookie, domain.addr);
}

TEST_P(A5UrmaDescriptorSubmission, BuildsSessionForTensorRequest) {
    script.post_from_queue = true;
    const auto domain = managed_workspace();

    ASSERT_TRUE(submit_tensor(1));
    ASSERT_EQ(script.submissions.size(), 1u);
    EXPECT_EQ(script.submissions[0].put, GetParam() == UrmaOp::TPUT);
    EXPECT_EQ(script.submissions[0].workspace, workspace());
    ASSERT_EQ(slab.count, 1u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{6} << 32) | 1);
    EXPECT_EQ(slab.entries[0].expected_value, 1u);
    EXPECT_EQ(slab.entries[0].backend_cookie, domain.addr);
}

TEST_P(A5UrmaDescriptorSubmission, ReusesSessionAcrossTensorAndDescriptorRequests) {
    script.post_from_queue = true;
    constexpr uint64_t elements = pto::comm::urma::kUrmaMaxWqeTransferBytes / sizeof(float) + 1;

    ASSERT_TRUE(submit_tensor(0, elements, &bound_session));
    ASSERT_EQ(script.submissions.size(), 2u);
    EXPECT_EQ(script.submissions[0].active_slot, 1u);
    EXPECT_EQ(script.submissions[1].active_slot, 0u);
    for (const auto &post : script.submissions) {
        EXPECT_EQ(post.put, GetParam() == UrmaOp::TPUT);
        EXPECT_EQ(post.workspace, workspace());
        EXPECT_EQ(post.peer, 0u);
        EXPECT_EQ(post.jetty_base, 2u);
        EXPECT_EQ(post.jetty_count, 2u);
    }
    EXPECT_EQ(script.last_validated_peer, 0u);
    EXPECT_EQ(bound_session.qpIdxBase, 2u);
    EXPECT_EQ(bound_session.cfg.urma.qpCount, 2u);
    EXPECT_EQ(bound_session.destRankId, 1u);
    EXPECT_EQ(bound_session.rt.urma.nextWqeSeq, 3u);

    ASSERT_TRUE(submit());
    EXPECT_EQ(script.descriptor_workspace, workspace());
    EXPECT_EQ(bound_session.rt.urma.nextWqeSeq, 4u);
    ASSERT_EQ(slab.count, 3u);
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{3} << 32) | 1);
    EXPECT_EQ(slab.entries[1].addr, (uint64_t{2} << 32) | 1);
    EXPECT_EQ(slab.entries[2].addr, (uint64_t{7} << 32) | 12);
    for (uint32_t i = 0; i < slab.count; ++i) {
        EXPECT_EQ(slab.entries[i].backend_cookie, reinterpret_cast<uint64_t>(workspace()));
    }
}

TEST_P(A5UrmaDescriptorSubmission, PreflightsThreeJettyGroupAcrossSequenceWrap) {
    info.rowsPerPeer = 3;
    info.jettyCount = 6;
    info.jettiesPerCore = 3;
    session_build_result = {0, 3};
    ASSERT_TRUE(BuildAsyncSession<DmaEngine::URMA>(workspace(), 1, bound_session));
    bound_session.rt.urma.nextWqeSeq = UINT32_MAX;
    script.post_from_queue = true;
    constexpr uint64_t elements = pto::comm::urma::kUrmaMaxWqeTransferBytes / sizeof(float) + 1;

    // Both UINT32_MAX and the wrapped zero select jetty zero for a three-jetty group.
    sq_head[0] = 15;
    EXPECT_FALSE(submit_tensor(0, elements, &bound_session));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(bound_session.rt.urma.nextWqeSeq, UINT32_MAX);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);

    slab.error_code = SIMPLER_ERROR_NONE;
    sq_head[0] = 14;
    ASSERT_TRUE(submit_tensor(0, elements, &bound_session));
    ASSERT_EQ(script.submissions.size(), 2u);
    EXPECT_EQ(script.submissions[0].jetty_base, 0u);
    EXPECT_EQ(script.submissions[1].jetty_base, 0u);
    EXPECT_EQ(script.submissions[0].jetty_count, 3u);
    EXPECT_EQ(script.submissions[1].jetty_count, 3u);
    EXPECT_EQ(script.submissions[0].active_slot, 0u);
    EXPECT_EQ(script.submissions[1].active_slot, 0u);
    EXPECT_EQ(bound_session.rt.urma.nextWqeSeq, 1u);
    EXPECT_EQ(bound_session.cfg.urma.qpCount, 3u);
    ASSERT_EQ(slab.count, 2u);
    EXPECT_EQ(slab.entries[0].addr, 15u);
    EXPECT_EQ(slab.entries[1].addr, 16u);
}

TEST_P(A5UrmaDescriptorSubmission, PreservesSessionAfterTensorPostFails) {
    script.events[0].postFailed = true;
    script.events[0].handle = 0;
    script.events[0].urmaJettyCount = 0;

    EXPECT_FALSE(submit_tensor(0, 8, &bound_session));
    ASSERT_EQ(script.submissions.size(), 1u);
    EXPECT_EQ(script.submissions[0].jetty_base, 2u);
    EXPECT_EQ(script.submissions[0].jetty_count, 2u);
    EXPECT_EQ(script.submissions[0].active_slot, 1u);
    EXPECT_EQ(script.submissions[0].peer, 0u);
    EXPECT_EQ(bound_session.qpIdxBase, 2u);
    EXPECT_EQ(bound_session.cfg.urma.qpCount, 2u);
    EXPECT_EQ(bound_session.destRankId, 1u);
    EXPECT_EQ(bound_session.rt.urma.nextWqeSeq, 1u);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, RejectsStaleSessionWithoutClaimingANewEpoch) {
    ++bound_session.rt.urma.sessionEpoch;
    const auto builds = script.session_builds;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.session_builds, builds);
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
}

TEST_P(A5UrmaDescriptorSubmission, TensorRequestPreservesPendingNativeBatch) {
    bound_session.rt.urma.pendingStateMask = 1;

    EXPECT_FALSE(submit_tensor(0, 8, &bound_session));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(bound_session.rt.urma.pendingStateMask, 1u);
    EXPECT_EQ(bound_session.qpIdxBase, 2u);
    EXPECT_EQ(bound_session.cfg.urma.qpCount, 2u);
    EXPECT_EQ(bound_session.destRankId, 1u);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, TensorRequestRejectsPendingWorkInSharedAivStage) {
    script.has_pending_stage = true;

    EXPECT_FALSE(submit_tensor(0, 8, &bound_session));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(bound_session.qpIdxBase, 2u);
    EXPECT_EQ(bound_session.cfg.urma.qpCount, 2u);
    EXPECT_EQ(bound_session.destRankId, 1u);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, DescriptorPeerOverridesSessionDefault) {
    for (const bool explicit_peer : {false, true}) {
        SCOPED_TRACE(explicit_peer);
        slab.count = 0;
        if (explicit_peer) {
            ASSERT_TRUE(BuildAsyncSession<DmaEngine::URMA>(workspace(), 1, bound_session));
        } else {
            ASSERT_TRUE(BuildAsyncSession<DmaEngine::URMA>(workspace(), bound_session));
        }
        const uint32_t default_peer = explicit_peer ? 1 : 0;
        ASSERT_EQ(bound_session.destRankId, default_peer);

        for (uint32_t peer : {0u, 1u}) {
            SCOPED_TRACE(peer);
            gather_peer = peer;
            auto &outcome = script.events[0];
            outcome.handle = (uint64_t{1} << 32) | (peer + 1);
            outcome.urmaActiveSlotMask = 1U << peer;
            const uint32_t row = peer * info.rowsPerPeer + outcome.urmaJettyBase + peer;
            // Only the descriptor's queue can accept the post.
            sq_head.fill(sq[row].depth);
            sq_head[row] = 0;
            ASSERT_TRUE(submit());
            EXPECT_EQ(script.last_validated_peer, peer);
            EXPECT_EQ(script.descriptor_peer, peer);
            EXPECT_EQ(bound_session.destRankId, default_peer);
            ASSERT_EQ(slab.count, peer + 1);
            const auto &entry = slab.entries[peer];
            EXPECT_EQ(entry.addr, (static_cast<uint64_t>(row) << 32) | 12);
            EXPECT_EQ(entry.expected_value, 11u);
            EXPECT_EQ(entry.backend_cookie, reinterpret_cast<uint64_t>(workspace()));
        }
    }
}

TEST_P(A5UrmaDescriptorSubmission, OutOfDomainDescriptorPeerIsRejectedBeforePosting) {
    ASSERT_TRUE(BuildAsyncSession<DmaEngine::URMA>(workspace(), bound_session));
    gather_peer = info.rankCount;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, LiveSessionsRegisterCompletionsAgainstTheirOwnWorkspace) {
    RegistrationFixture other;
    AsyncSession second{};
    ASSERT_TRUE(BuildAsyncSession<DmaEngine::URMA>(other.workspace(), 1, second));
    ASSERT_NE(bound_session.contextGm, second.contextGm);
    const auto post = [&](AsyncSession &bound, uint32_t jetty, uint32_t cqe) {
        auto &outcome = script.events[0];
        const uint32_t slot = jetty - bound.qpIdxBase;
        outcome.urmaActiveSlotMask = 1U << slot;
        outcome.urmaTargetCqePerJetty[slot] = cqe;
        outcome.urmaTargetBbPerJetty[slot] = cqe;
        return submit_with(bound);
    };

    // The second domain is active between two posts on the first caller session.
    ASSERT_TRUE(post(bound_session, 3, 1));
    EXPECT_EQ(script.descriptor_workspace, workspace());
    ASSERT_TRUE(post(second, 2, 1));
    EXPECT_EQ(script.descriptor_workspace, other.workspace());
    ASSERT_TRUE(post(bound_session, 2, 2));
    EXPECT_EQ(script.descriptor_workspace, workspace());
    EXPECT_EQ(bound_session.contextGm, workspace());
    EXPECT_EQ(second.contextGm, other.workspace());
    EXPECT_EQ(bound_session.rt.urma.nextWqeSeq, 3u);
    EXPECT_EQ(second.rt.urma.nextWqeSeq, 1u);

    ASSERT_EQ(slab.count, 3u);
    EXPECT_EQ(slab.entries[0].backend_cookie, reinterpret_cast<uint64_t>(workspace()));
    EXPECT_EQ(slab.entries[1].backend_cookie, reinterpret_cast<uint64_t>(other.workspace()));
    EXPECT_EQ(slab.entries[2].backend_cookie, reinterpret_cast<uint64_t>(workspace()));
    EXPECT_EQ(slab.entries[0].addr, (uint64_t{7} << 32) | 1);
    EXPECT_EQ(slab.entries[1].addr, (uint64_t{6} << 32) | 1);
    EXPECT_EQ(slab.entries[2].addr, (uint64_t{6} << 32) | 2);
}

TEST_P(A5UrmaDescriptorSubmission, RejectsInvalidWorkspaceBeforePosting) {
    const auto domain = managed_workspace();
    const std::array<CommWorkspace, 3> invalid_workspaces{
        CommWorkspace{0, domain.size},
        CommWorkspace{domain.addr, sizeof(info) - 1},
        CommWorkspace{domain.addr + 1, domain.size},
    };
    for (const auto &invalid : invalid_workspaces) {
        SCOPED_TRACE(invalid.addr);
        slab.error_code = SIMPLER_ERROR_NONE;
        EXPECT_FALSE(submit_with(invalid));
        EXPECT_EQ(script.descriptor_session, nullptr);
        EXPECT_EQ(slab.count, 0u);
        EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
}

TEST_P(A5UrmaDescriptorSubmission, TensorRejectsSessionFromAnotherWorkspace) {
    RegistrationFixture other;
    AsyncSession second{};
    ASSERT_TRUE(BuildAsyncSession<DmaEngine::URMA>(other.workspace(), 1, second));
    EXPECT_FALSE(submit_tensor(1, 8, &second));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, FullCompletionSlabRejectsBeforePosting) {
    ctx.completion_capacity = slab.count = 1;
    slab.entries[0].addr = 123;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, nullptr);
    ASSERT_EQ(slab.count, 1u);
    EXPECT_EQ(slab.entries[0].addr, 123u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
}

TEST_P(A5UrmaDescriptorSubmission, RejectsMultipleGatherSegmentsBeforePosting) {
    EXPECT_FALSE(submit(2));
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, GatherRequestRejectsOversizedSegmentAndPendingStageBeforePosting) {
    const uint32_t length = put_src.length;
    put_src.length = pto::comm::urma::kUrmaMaxWqeTransferBytes + 1;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);

    put_src.length = length;
    slab.error_code = SIMPLER_ERROR_NONE;
    script.has_pending_stage = true;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.last_validated_peer, gather_peer);
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, RejectsZeroWorkspaceQueueWidthBeforeSelectingAQueue) {
    info.jettiesPerCore = 0;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, RejectsFullSelectedQueueBeforeIsaCanDrain) {
    sq_head[7] = sq[7].depth;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, DescriptorRejectsSessionWithDifferentQueueGroupBase) {
    session_build_result.jetty_base = 0;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, TensorRejectsSessionWithDifferentQueueGroupWidth) {
    info.jettiesPerCore = 1;
    EXPECT_FALSE(submit_tensor(1, 8, &bound_session));
    EXPECT_TRUE(script.submissions.empty());
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, RejectsNoCqeBeforePosting) {
    bound_session.cfg.urma.cqePolicy = pto::comm::urma::UrmaCqePolicy::NoCqe;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, nullptr);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_P(A5UrmaDescriptorSubmission, ReportsFailedIsaPost) {
    script.events[0].postFailed = true;
    script.events[0].handle = 0;
    script.events[0].urmaJettyCount = 0;
    EXPECT_FALSE(submit());
    EXPECT_EQ(script.descriptor_session, &bound_session);
    EXPECT_EQ(slab.count, 0u);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

INSTANTIATE_TEST_SUITE_P(GetAndPut, A5UrmaDescriptorSubmission, testing::Values(UrmaOp::TGET, UrmaOp::TPUT));
