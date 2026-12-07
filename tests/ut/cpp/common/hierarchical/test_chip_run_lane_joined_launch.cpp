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

#include "chip_run_lane_joined_launch_test_support.h"

TEST(ChipRunLaneJoinedLaunchTest, DistinctDispatchesOfOneParentRunShareTheLane) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    const auto args = host_args();
    const CallConfig config{};
    constexpr uint64_t parent = 3;
    ChipRun first = lane.submit(1, args, config, PipelineSlotLease{0, 0, 1}, parent, 5, nullptr, 0, true);
    ASSERT_TRUE(first.launched());
    // Endpoint dispatch IDs remain unique even when the parent run ID differs.
    EXPECT_THROW(
        lane.submit(1, args, config, PipelineSlotLease{1, 0, 1}, parent + 1, 5, nullptr, 0, false),
        RunPreparationRefused
    );
    ChipRun second = lane.submit(1, args, config, PipelineSlotLease{1, 0, 1}, parent, 6, nullptr, 0, false);
    second.activate();
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    g_complete[0] = g_complete[1] = true;
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, PendingCancelRetiresSuccessorBeforeJoinedSubmission) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 30, 0, true, host_args());
    auto second = submit(lane, 31, 1, false, host_args());
    int32_t cancel = 1;
    second.bind_peer_cancel(&cancel);
    second.activate();
    EXPECT_THROW(second.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "finalize1"}));
    first.wait_until(ChipRun::Deadline::max());
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, PeerBindingReportsTheSuccessorsPrepareRefusal) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 30, 0, true, host_args());
    worker.prepare_run_fn_ = [](void *, void *runtime, int32_t, const void *, const CallConfig *,
                                const NativeRunDescriptor *descriptor) {
        publish_released_preparation(runtime, descriptor->run_epoch);
        return -5;
    };
    auto second = submit(lane, 31, 1, false, host_args());
    int32_t cancel = 0;
    EXPECT_THROW(second.bind_peer_cancel(&cancel), RunPreparationRefused);
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(second.owner_recovery_required());
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_THROW(first.bind_peer_cancel(&cancel), std::runtime_error);
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, DeferredBindFailureRetiresThePreparedCarrier) {
    ChipWorker worker;
    prime_worker(worker);
    worker.peer_cancel_fn_ = [](void *, void *, const int32_t *) {
        return -37;
    };
    ChipRunLane lane(worker);
    auto run = submit(lane, 32, 0, false, host_args());
    int32_t cancel = 0;
    run.bind_peer_cancel(&cancel);
    run.activate();
    EXPECT_THROW(run.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_EQ(g_events, (Events{"prepare0", "finalize0"}));
    EXPECT_TRUE(worker.native_runs_.empty());
    auto next = submit(lane, 33, 0, true, host_args());
    next.wait_until(ChipRun::Deadline::max());
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, CallerSubmitQueuesItsExitBeforeReturning) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    ChipRun first = lane.submit(1, host_args(), CallConfig{});
    ChipRun second = lane.submit(1, host_args(), CallConfig{}, nullptr, 0, &caller);
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller}));
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, CallerSubmitWaitsForDepthOnePredecessorBeforeReturning) {
    ChipWorker worker;
    prime_worker(worker, 1);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    ChipRun first = lane.submit(1, host_args(), CallConfig{});
    ChipRun second = lane.submit(1, host_args(), CallConfig{}, nullptr, 0, &caller);
    EXPECT_TRUE(second.launched());
    EXPECT_TRUE(g_complete[0]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "launch1"}));
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller}));
    lane.close();
}

struct CallerSubmitBuffers {
    CallerDeviceBuffers owners;
    int free_calls{0};

    void install(ChipWorker &worker) {
        owners.record(reinterpret_cast<void *>(0x2000), 16);
        owners.record(reinterpret_cast<void *>(0x4000), 16);
        worker.device_ctx_ = this;
        worker.device_free_caller_buffer_ctx_fn_ = [](void *ctx, void *ptr) -> int {
            auto &buffers = *static_cast<CallerSubmitBuffers *>(ctx);
            const bool freed = buffers.owners.forget_if_unborrowed(ptr, [&] {
                ++buffers.free_calls;
                return true;
            });
            return freed ? 0 : static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE);
        };
        worker.device_borrow_caller_buffers_ctx_fn_ = [](void *ctx, const CallerBufferSpan *spans, uint32_t count,
                                                         uint64_t borrow_id) {
            std::vector<CallerDeviceBuffers::Span> views;
            views.reserve(count);
            for (uint32_t i = 0; i < count; ++i)
                views.push_back({spans[i].addr, spans[i].bytes});
            g_borrowed.push_back(borrow_id);
            return static_cast<CallerSubmitBuffers *>(ctx)->owners.borrow(borrow_id, views.data(), views.size()) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_release_caller_buffers_ctx_fn_ = release;
    }

    static void release(void *ctx, uint64_t borrow_id, int keep) {
        static_cast<CallerSubmitBuffers *>(ctx)->owners.release(borrow_id, keep != 0);
    }
};

TEST(ChipRunLaneJoinedLaunchTest, CallerSubmitRollsBackSuccessorWhenPredecessorDrainIsIncomplete) {
    CallerSubmitBuffers buffers;
    ChipWorker worker;
    prime_worker(worker, 1);
    buffers.install(worker);
    worker.device_release_caller_buffers_ctx_fn_ = [](void *ctx, uint64_t borrow_id, int keep) {
        g_released.emplace_back(borrow_id, keep);
        CallerSubmitBuffers::release(ctx, borrow_id, keep);
    };
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    ChipRun first = lane.submit(1, device_args(0x2000), CallConfig{});
    ASSERT_EQ(g_borrowed.size(), 1u);
    g_borrowed.clear();
    g_released.clear();
    g_completion_rc = SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
    EXPECT_THROW((void)lane.submit(1, device_args(0x4000), CallConfig{}, nullptr, 0, &caller), RunPreparationRefused);
    EXPECT_FALSE(lane.poisoned());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "finalize1"}));
    EXPECT_TRUE(g_caller_streams.empty());
    ASSERT_EQ(g_borrowed.size(), 1u);
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{g_borrowed[0], 0}}));
    EXPECT_FALSE(buffers.owners.borrowed(reinterpret_cast<void *>(0x4000)));
    EXPECT_TRUE(buffers.owners.borrowed(reinterpret_cast<void *>(0x2000)));
    EXPECT_NO_THROW(worker.free(0x4000));
    EXPECT_EQ(buffers.free_calls, 1);
    EXPECT_TRUE(buffers.owners.borrowed(reinterpret_cast<void *>(0x2000)));

    g_completion_rc = 0;
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "finalize1", "wait0", "finalize0"}));
    EXPECT_TRUE(g_caller_streams.empty());
    EXPECT_FALSE(buffers.owners.borrowed(reinterpret_cast<void *>(0x2000)));

    ChipRun retried = lane.submit(1, device_args(0x2000), CallConfig{}, nullptr, 0, &caller);
    EXPECT_TRUE(retried.launched());
    EXPECT_EQ(
        g_events, (Events{"prepare0", "launch0", "prepare1", "finalize1", "wait0", "finalize0", "prepare0", "launch0"})
    );
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller}));
    g_complete[0] = true;
    EXPECT_TRUE(retried.wait_until(ChipRun::Deadline::max()));
    EXPECT_FALSE(buffers.owners.borrowed(reinterpret_cast<void *>(0x2000)));
    lane.close();
    worker.device_ctx_ = nullptr;
    worker.initialized_ = false;
}

TEST(ChipRunLaneJoinedLaunchTest, DeclinedCallerJoinKeepsItsStreamForOrdinaryLaunch) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    ChipRun first = lane.submit(1, host_args(), CallConfig{});
    g_joined_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    ChipRun second = lane.submit(1, host_args(), CallConfig{}, nullptr, 0, &caller);
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0", "launch1"}));
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller, &caller}));
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, CallerValidationRefusesBeforeAdmissionOrPredecessorDrain) {
    ChipWorker worker;
    prime_worker(worker, 1);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    ChipRun first = lane.submit(1, host_args(), CallConfig{});
    g_caller_validation_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    EXPECT_THROW(lane.submit(1, host_args(), CallConfig{}, nullptr, 0, &caller), std::runtime_error);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
    EXPECT_TRUE(g_caller_streams.empty());
    EXPECT_FALSE(g_complete[0]);
    g_caller_validation_rc = 0;
    ChipRun second = lane.submit(1, host_args(), CallConfig{}, nullptr, 0, &caller);
    EXPECT_TRUE(second.launched());
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, CleanPrepareRefusalDoesNotReleaseAPredecessorsBorrow) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    ChipRun first = lane.submit(1, device_args(), CallConfig{}, nullptr, 0, &caller);
    worker.prepare_run_fn_ = [](void *, void *runtime, int32_t, const void *, const CallConfig *,
                                const NativeRunDescriptor *descriptor) {
        publish_released_preparation(runtime, descriptor->run_epoch);
        return -77;
    };
    EXPECT_THROW(lane.submit(1, device_args(), CallConfig{}, nullptr, 0, &caller), RunPreparationRefused);
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 0}}));
    EXPECT_FALSE(first.done());
    EXPECT_FALSE(lane.poisoned());
    lane.close();
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 0}, {1, 0}}));
}

TEST(ChipRunLaneJoinedLaunchTest, UnstartedSuccessorReleasesOnlyItsBorrowAndRetriesBesideThePredecessor) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    ChipRun first = lane.submit(1, device_args(), CallConfig{}, nullptr, 0, &caller);
    g_joined_rc = -777;
    worker.finalize_run_fn_ = [](void *ctx, void *runtime, int deliver_outputs) {
        const int rc = finalize_run(ctx, runtime, deliver_outputs);
        if (rc == 0 && slot_of(runtime) == 1) publish_released_preparation(runtime, g_prepare_epochs[1]);
        return rc;
    };
    EXPECT_THROW(lane.submit(1, device_args(), CallConfig{}, nullptr, 0, &caller), RunPreparationRefused);
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 0}}));
    EXPECT_FALSE(first.done());
    EXPECT_FALSE(lane.poisoned());

    worker.finalize_run_fn_ = finalize_run;
    g_joined_rc = 0;
    ChipRun retry = lane.submit(1, device_args(), CallConfig{}, nullptr, 0, &caller);
    EXPECT_TRUE(retry.launched());
    EXPECT_FALSE(first.done());
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 0}}));
    lane.close();
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 0}, {1, 0}, {2, 0}}));
}

TEST(ChipRunLaneJoinedLaunchTest, FailedCallerLaunchThrowsInsteadOfReturningAnUnorderedHandle) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller;
    g_launch_rc[0] = -777;
    EXPECT_THROW(lane.submit(1, host_args(), CallConfig{}, nullptr, 0, &caller), std::runtime_error);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "finalize0"}));
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller}));
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, MissingCallerEntriesLeaveOrdinarySubmissionAvailable) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    int caller;
    EXPECT_THROW(lane.submit(1, host_args(), CallConfig{}, nullptr, 0, &caller), std::runtime_error);
    EXPECT_TRUE(g_events.empty());
    ChipRun run = lane.submit(1, host_args(), CallConfig{});
    EXPECT_TRUE(run.launched());
    lane.close();
}

TEST(ChipRunLaneJoinedLaunchTest, ContextMismatchCloseKeepsTheActiveLaneRetryable) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_streams(worker);
    int context_rc = 0;
    worker.device_ctx_ = &context_rc;
    worker.validate_execution_context_fn_ = [](void *ctx) {
        return *static_cast<int *>(ctx);
    };
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    int caller;
    ChipRun run = worker.submit_chip_run(1, host_args(), CallConfig{}, nullptr, 0, &caller);
    context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_THROW(worker.finalize(), ExecutionContextRefused);
    EXPECT_THROW(worker.close_chip_run_lane(), ExecutionContextRefused);
    EXPECT_THROW(run.done(), ExecutionContextRefused);
    EXPECT_THROW(run.wait_until(ChipRun::Deadline::max()), ExecutionContextRefused);
    EXPECT_FALSE(run.lane_poisoned());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
    EXPECT_TRUE(worker.initialized());
    EXPECT_TRUE(run.launched());
    context_rc = 0;
    worker.close_chip_run_lane();
    EXPECT_TRUE(run.done());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "wait0", "finalize0"}));
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneJoinedLaunchTest, StopAdmissionRemainsEffectiveAcrossAContextMismatch) {
    ChipWorker worker;
    prime_worker(worker);
    int context_rc = 0;
    worker.device_ctx_ = &context_rc;
    worker.validate_execution_context_fn_ = [](void *ctx) {
        return *static_cast<int *>(ctx);
    };
    ChipRunLane lane(worker);
    ChipRun run = lane.submit(1, host_args(), CallConfig{});
    context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    lane.stop_admission();
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
    context_rc = 0;
    EXPECT_THROW(lane.submit(1, host_args(), CallConfig{}), std::runtime_error);
    lane.close();
    EXPECT_TRUE(run.done());
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneJoinedLaunchTest, NativeContextMismatchDoesNotConsumeThePhaseToken) {
    ChipWorker worker;
    prime_worker(worker);
    int context_rc = 0;
    worker.device_ctx_ = &context_rc;
    worker.validate_execution_context_fn_ = [](void *ctx) {
        return *static_cast<int *>(ctx);
    };
    const auto args = host_args();
    const auto run = worker.prepare_native_run(1, &args, CallConfig{}, PipelineSlotLease{0, 0, 1});
    worker.launch_native_run(run);
    context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_THROW(worker.poll_native_run(run), ExecutionContextRefused);
    EXPECT_THROW(worker.wait_native_run(run), ExecutionContextRefused);
    EXPECT_THROW(worker.finalize_native_run(run), ExecutionContextRefused);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
    context_rc = 0;
    worker.finalize_native_run(run);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "wait0", "finalize0"}));
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneJoinedLaunchTest, FailedOwnerDestructionDetachesHandlesWithoutRetiringResources) {
    auto worker = std::make_unique<ChipWorker>();
    prime_worker(*worker);
    int context_rc = 0;
    worker->device_ctx_ = &context_rc;
    worker->validate_execution_context_fn_ = [](void *ctx) {
        return *static_cast<int *>(ctx);
    };
    worker->run_lane_ = std::make_unique<ChipRunLane>(*worker);
    ChipRun run = worker->submit_chip_run(1, host_args(), CallConfig{});
    context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    worker.reset();
    try {
        run.wait_until(ChipRun::Deadline::max());
        FAIL() << "a detached run must report terminal failure";
    } catch (const ExecutionContextRefused &) {
        FAIL() << "a destroyed owner cannot restore the execution context";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("chip run lane is poisoned"), std::string::npos);
    }
    EXPECT_TRUE(run.lane_poisoned());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
}

TEST(ChipRunLaneJoinedLaunchTest, TheSuccessorReachesTheDeviceWhileTheFrontStillExecutes) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);

    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    // Every run launched at a depth above one builds the whole-operator
    // boundary, including the first: it is launched before any successor can be
    // authorized to join it.
    EXPECT_TRUE(g_joinable_boundary_requested[0]);
    EXPECT_TRUE(g_joinable_boundary_requested[1]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1"}));

    // Activation is what the parent's authorization reaches the child as, and
    // the front has not finished.
    second.activate();
    EXPECT_FALSE(g_complete[0]);
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, DepthOneNeitherJoinsNorAsksForAJoinableBoundary) {
    ChipWorker worker;
    prime_worker(worker, /*launch_depth=*/1);
    ChipRunLane lane(worker);

    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    EXPECT_FALSE(g_joinable_boundary_requested[0]);
    EXPECT_FALSE(g_joinable_boundary_requested[1]);

    second.activate();
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "launch1"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, ADeclinedJoinLeavesTheRunToLaunchOrdinarily) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_joined_rc = PTO_RUNTIME_ERR_UNSUPPORTED;

    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    // The backend refused and changed nothing, so the run is still prepared.
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));

    // Asked once, not once per progress round. A backend declines only for
    // reasons that cannot change while the run ahead is still executing, so
    // re-asking would issue a device call per round to get the same answer.
    EXPECT_FALSE(second.done());
    EXPECT_FALSE(second.done());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0", "launch1"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, ADeviceSpaceTensorOnEitherRunFallsBackToTheSerialLaunch) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);

    // A device-space tensor is the caller's own address with the caller's
    // lifetime, where a host one is copied into staging this run retains.
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, device_args());
    second.activate();
    EXPECT_FALSE(second.launched());
    // The backend was never asked, so no refusal was needed.
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1"}));

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, AChannelOnOneSideOnlyIsNotAPair) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    CallConfig diagnostic;
    diagnostic.enable_pmu = true;
    diagnostic.output_prefix[0] = 'x';

    // Preparation is not special-cased — the successor still prepares natively
    // — but an owner that is on for one run and off for the other is one
    // shared device setting with two answers, so the pair is refused by the
    // lane without the backend being asked.
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args(), diagnostic);
    EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    second.activate();
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1"}));
    EXPECT_EQ(g_diagnostic_queries, 0) << "a disagreement the lane can see never reaches the backend";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, AnAgreeingChannelWithoutSwimlaneReachesTheBackend) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    // No swimlane at all: each queue-pair owner publishes its own run's
    // accounting into a bank that run reserved, so swimlane is not a
    // precondition for the others. Whether this pair may actually join is the
    // backend's answer — what this proves is that the lane asks.
    CallConfig pmu_only;
    pmu_only.enable_pmu = true;
    pmu_only.output_prefix[0] = 'x';

    ChipRun first = submit(lane, 109, 0, true, host_args(), pmu_only);
    ChipRun second = submit(lane, 110, 1, false, host_args(), pmu_only);
    second.activate();

    EXPECT_EQ(g_diagnostic_queries, 1) << "the lane ruled out a pair only the backend can judge";
    EXPECT_TRUE(second.launched()) << "the backend agreed and the successor was not launched";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    lane.close();
    worker.finalize();
}

/** Swimlane-only at one level, which is the one diagnostic shape that joins. */
CallConfig swimlane_config(int32_t level) {
    CallConfig config;
    config.enable_chip_swimlane = level;
    config.output_prefix[0] = 'x';
    return config;
}

TEST(ChipRunLaneJoinedLaunchTest, TwoSwimlaneRunsAtOneLevelJoinWhenTheBackendAgrees) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    const CallConfig level_two = swimlane_config(2);

    ChipRun first = submit(lane, 201, 0, true, host_args(), level_two);
    ChipRun second = submit(lane, 202, 1, false, host_args(), level_two);
    second.activate();

    EXPECT_TRUE(second.launched()) << "the successor's submission reaches the device while the front executes";
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    ASSERT_EQ(g_diagnostic_pairs.size(), 1u);
    EXPECT_EQ(g_diagnostic_pairs[0].first, 1u) << "the successor is the run being asked about";
    EXPECT_EQ(g_diagnostic_pairs[0].second, 0u) << "and the predecessor is the one it would follow";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, ALevelTransitionDeclinesWithoutAskingTheBackend) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);

    // One shared level word reaches the device, and the producer latches it
    // when it initializes. A queued predecessor may not have latched yet, so a
    // 1-and-2 pair must never both arm.
    ChipRun first = submit(lane, 203, 0, true, host_args(), swimlane_config(1));
    ChipRun second = submit(lane, 204, 1, false, host_args(), swimlane_config(2));
    second.activate();

    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_diagnostic_queries, 0) << "the lane settles a level transition itself";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched()) << "it launches ordinarily once it reaches the front";
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, ASwimlaneRunBesideADisagreeingChannelDeclines) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    CallConfig mixed = swimlane_config(1);
    mixed.enable_dep_gen = 1;

    // The two agree on the swimlane level and disagree on dep_gen. Agreement
    // is required of every owner, not of the one that happens to be loudest.
    ChipRun first = submit(lane, 205, 0, true, host_args(), swimlane_config(1));
    ChipRun second = submit(lane, 206, 1, false, host_args(), mixed);
    second.activate();

    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_diagnostic_queries, 0);

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, ABackendDeclineIsRetriedRatherThanRemembered) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    const CallConfig level_one = swimlane_config(1);
    // What a full bucket table looks like from the lane: a decline that is
    // about right now, not about this pair.
    g_supports_joined_diagnostic = false;

    ChipRun first = submit(lane, 207, 0, true, host_args(), level_one);
    ChipRun second = submit(lane, 208, 1, false, host_args(), level_one);
    second.activate();
    EXPECT_FALSE(second.launched());
    const int asked_once = g_diagnostic_queries;
    EXPECT_GT(asked_once, 0) << "the lane did ask";

    // Capacity comes back. The next progress round must ask again rather than
    // treat the earlier decline as settled -- that sticky flag belongs to a
    // backend refusal of an actual attempt, whose reasons cannot change while
    // the run ahead executes.
    g_supports_joined_diagnostic = true;
    second.activate();
    EXPECT_TRUE(second.launched());
    EXPECT_GT(g_diagnostic_queries, asked_once);

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

namespace {

// The fixed terminal-bank table, as the runner's own predicate sees it. `can_take_run_terminal_bank`
// is the last thing `DeviceRunnerBase::can_join_diagnostic_run` asks, so for a swimlane pair this
// *is* the backend's answer — which is why a case about it belongs here, where the lane's response
// to that answer is observable.
constexpr size_t kTerminalBanks = 3;
std::map<uint64_t, int> g_bank_of;
std::vector<uint64_t> g_bank_declined;
std::vector<uint64_t> g_bank_permitted;
std::array<uint64_t, 2> g_run_of_slot{};

bool bank_available_for(uint64_t run_epoch) {
    if (g_bank_of.count(run_epoch) != 0) return true;
    return g_bank_of.size() < kTerminalBanks;
}

int supports_joined_diagnostic_banked(void *, void *successor, void *predecessor) {
    g_diagnostic_queries++;
    g_diagnostic_pairs.emplace_back(slot_of(successor), slot_of(predecessor));
    const uint64_t run_epoch = g_run_of_slot[slot_of(successor)];
    const bool permitted = bank_available_for(run_epoch);
    (permitted ? g_bank_permitted : g_bank_declined).push_back(run_epoch);
    return permitted ? 1 : 0;
}

size_t count_event(const std::string &event) {
    size_t seen = 0;
    for (const std::string &recorded : g_events) {
        if (recorded == event) ++seen;
    }
    return seen;
}

}  // namespace

// Contract row 37 at the layer that decides it: a diagnostic successor that could not take a
// terminal bank is **not launched at all**. It stays prepared, its permission is re-asked on a
// later round, and the same run joins once a bank comes back.
//
// This is the lane's half, and it is the half that makes the row's "waits for a bank" true.
// `DeviceRunnerBase::can_join_diagnostic_run` ends with
// `can_take_run_terminal_bank(succ.identity.run_epoch)`, and `launch_ready_prefix` returns on a
// false permission *before* it calls `launch_native_run_joined` — so the successor is left
// `PREPARED` rather than ordered onto the device without somewhere to publish. That is a wait in
// lane state; no thread blocks. The bank table's own behaviour — held by epoch, refused when
// full, handed on at release — is `test_chip_swimlane_run_terminal.cpp`'s, and the two are
// layered rather than repeated.
//
// The invariant this asserts about dropped output is the one the product actually has: a join is
// permitted only in a round where a bank was available for that epoch. It does not claim the
// successor has acquired one — the acquire happens later, at the arm.
TEST(ChipRunLaneJoinedLaunchTest, ADiagnosticSuccessorWithNoTerminalBankStaysPreparedUntilOneIsReleased) {
    ChipWorker worker;
    prime_worker(worker);
    worker.supports_joined_diagnostic_launch_fn_ = supports_joined_diagnostic_banked;
    ChipRunLane lane(worker);
    const CallConfig level_one = swimlane_config(1);

    constexpr uint64_t kFrontRun = 371;
    constexpr uint64_t kSuccessorRun = 372;
    g_run_of_slot = {kFrontRun, kSuccessorRun};
    g_bank_of.clear();
    g_bank_declined.clear();
    g_bank_permitted.clear();
    // Every bank held, and none of them this successor's: the state a run ordered behind the
    // open ones meets.
    g_bank_of = {{9001, 0}, {9002, 1}, {9003, 2}};
    ASSERT_EQ(g_bank_of.size(), kTerminalBanks);

    ChipRun first = submit(lane, kFrontRun, 0, true, host_args(), level_one);
    ChipRun second = submit(lane, kSuccessorRun, 1, false, host_args(), level_one);
    second.activate();

    // Declined, and declined *before* the device: nothing was handed to the joined launch.
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(count_event("joined1behind0"), 0u)
        << "a successor with no terminal bank was ordered onto the device anyway";
    EXPECT_EQ(count_event("launch1"), 0u) << "the successor was launched on its own ahead of the front";
    ASSERT_EQ(g_bank_declined, (std::vector<uint64_t>{kSuccessorRun}))
        << "the run the bank table refused was not this successor";
    EXPECT_TRUE(g_bank_permitted.empty());
    EXPECT_EQ(g_bank_of.count(kSuccessorRun), 0u) << "a declined successor was given a bank anyway";
    const int asked_once = g_diagnostic_queries;
    EXPECT_GT(asked_once, 0) << "the lane never asked, so this case is not about the bank";

    // A run ahead reports and releases its bank. The decline was about this round only, so the
    // same successor — same run, same slot — is asked again.
    g_bank_of.erase(9002);
    // The worker retries through progress, without a second activation.
    EXPECT_FALSE(second.done());
    EXPECT_FALSE(g_complete[0]) << "the predecessor must remain incomplete at the successful join";

    EXPECT_TRUE(second.launched()) << "a freed bank did not resume the successor that was waiting for one";
    EXPECT_GT(g_diagnostic_queries, asked_once) << "the decline was remembered rather than re-asked";
    ASSERT_EQ(g_bank_permitted, (std::vector<uint64_t>{kSuccessorRun}))
        << "the run that joined is not the run that had been waiting";
    EXPECT_EQ(g_bank_declined.size(), 1u) << "the successor was refused again after a bank came free";
    ASSERT_FALSE(g_diagnostic_pairs.empty());
    EXPECT_EQ(g_diagnostic_pairs.back().first, 1u) << "the successor asked about is not the waiting run";
    EXPECT_EQ(g_diagnostic_pairs.back().second, 0u) << "it was not ordered behind the front";
    EXPECT_EQ(count_event("joined1behind0"), 1u) << "the resumed successor was launched twice, or not as a join";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, ARuntimeWithoutTheDiagnosticSymbolKeepsTheOldRefusal) {
    ChipWorker worker;
    prime_worker(worker);
    // An older `libhost_runtime.so` exports no such symbol.
    worker.supports_joined_diagnostic_launch_fn_ = nullptr;
    ChipRunLane lane(worker);
    const CallConfig level_one = swimlane_config(1);

    ChipRun first = submit(lane, 209, 0, true, host_args(), level_one);
    ChipRun second = submit(lane, 210, 1, false, host_args(), level_one);
    second.activate();

    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, DepthThreeKeepsOrdinaryJoinsAndRefusesTheDiagnosticOne) {
    ChipWorker worker;
    prime_worker(worker, /*launch_depth=*/3);
    worker.pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 3, {}};
    worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
    ChipRunLane lane(worker);
    const CallConfig level_one = swimlane_config(1);

    // The approved opening is one successor behind one predecessor. At depth
    // three the real gate must refuse, and it must refuse inside the worker
    // rather than by the backend answering no -- a backend that said yes would
    // still be outside the contract.
    ChipRun first = submit(lane, 301, 0, true, host_args(), level_one);
    ChipRun second = submit(lane, 302, 1, false, host_args(), level_one);
    second.activate();
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_diagnostic_queries, 0) << "the depth refusal precedes the backend question";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched()) << "it launches ordinarily once it reaches the front";
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, DepthThreeStillJoinsNonDiagnosticRuns) {
    ChipWorker worker;
    prime_worker(worker, /*launch_depth=*/3);
    worker.pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 3, {}};
    worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
    ChipRunLane lane(worker);

    // The diagnostic restriction must not narrow the ordinary path it sits
    // beside.
    ChipRun first = submit(lane, 303, 0, true, host_args());
    ChipRun second = submit(lane, 304, 1, false, host_args());
    second.activate();
    EXPECT_TRUE(second.launched());

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, ALiveExportedDeviceRegionWithholdsEveryJoin) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);

    // Exported regions are released before the child's device reset, so a run
    // that could still be naming one must not be queued behind a peer whose
    // failure would end the generation.
    worker.set_exported_device_regions_live(true);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    EXPECT_FALSE(second.launched());

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, HostMappingCacheAndRegistrationDebtWithholdEveryJoin) {
    for (bool closing : {false, true}) {
        ChipWorker worker;
        prime_worker(worker);
        ChipRunLane lane(worker);
        ChipRun first = submit(lane, 101, 0, true, host_args());
        // Task-time registration can precede native submission without any
        // control command publishing the Python resource-store flag.
        worker.host_ddr_mappings_.emplace(0x1000, ChipWorker::HostDdrMapping{64, closing ? 0U : 0x2000U, 1, closing});
        EXPECT_TRUE(worker.holds_live_comm_resources());
        ChipRun second = submit(lane, 102, 1, false, host_args());
        second.activate();
        EXPECT_FALSE(second.launched());
        g_complete[0] = true;
        EXPECT_TRUE(first.done());
        EXPECT_TRUE(second.launched());
        lane.close();
        worker.host_ddr_mappings_.clear();
        EXPECT_FALSE(worker.holds_live_comm_resources());
        worker.finalize();
    }
}

TEST(ChipRunLaneJoinedLaunchTest, AJoinedSuccessorIsNotReportedFinishedAheadOfItsPredecessor) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);

    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    ASSERT_TRUE(second.launched());

    // The device cannot finish the successor first — it waits on the
    // predecessor's whole-operator boundary — so a poll that says otherwise is
    // answering about the wrong run. The lane drives the front first and
    // refuses to finalize out of order, which is what keeps one run's
    // copy-back and errors from being charged to the other.
    g_complete[1] = true;
    EXPECT_FALSE(second.done());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));

    g_complete[0] = true;
    EXPECT_TRUE(second.done());
    // Front first, then the run behind it.
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, AThrowingJoinedLaunchPoisonsUnobservedRunsAndKeepsItsOwnFailure) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_joined_throws = true;

    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();

    // `done` reports progress and never raises; the error surfaces where a
    // caller asks for the outcome. The successor is terminal with its own
    // failure, which is the run that failed.
    EXPECT_TRUE(second.done());
    EXPECT_THROW(second.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);

    // The lane stops admitting runs. A failure at this point may already have
    // reached the device, and what it may hold sits in the stream pair the run
    // ahead is still executing on, so a third run must not be queued behind an
    // uncertain one. This is a failure, not a decline: a decline reports
    // false, having changed nothing, and leaves the lane usable.
    EXPECT_TRUE(lane.poisoned());

    // The predecessor still requires its own drain and last-use proof. Its
    // unobserved result cannot become healthy after the lane observed failure.
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    try {
        (void)first.wait_until(ChipRunLane::Deadline::max());
        FAIL() << "unobserved predecessor lost the known lane failure";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("chip run lane is poisoned"), std::string::npos);
        EXPECT_NE(std::string(error.what()).find("joined launch threw"), std::string::npos);
    }
    EXPECT_EQ(
        g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0", "finalize1", "wait0", "finalize0"})
    );

    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

// ---------------------------------------------------------------------------
// Caller device buffers: what admits a device-space run, and what admission
// does when taking the reference fails.
// ---------------------------------------------------------------------------

struct CalendarQuotaBackend : scheduler_notification_test::Fixture {
    std::unordered_map<void *, SchedulerDoneNotifications> leases;
    std::vector<uint64_t> launches;
    std::unordered_map<void *, uint64_t> run_ids;
    std::vector<int> bind_results;

    void install(ChipWorker &worker, size_t quota) {
        prime_worker(worker);
        counts.capacity_limit = quota;
        worker.device_ctx_ = this;
        worker.destroy_device_context_fn_ = [](void *ctx) {
            EXPECT_EQ(static_cast<CalendarQuotaBackend *>(ctx)->cache.release(), 0);
        };
        worker.supports_concurrent_native_prepare_fn_ = [](void *) -> int {
            return PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY;
        };
        worker.prepare_run_fn_ = [](void *ctx, void *runtime, int32_t id, const void *args, const CallConfig *config,
                                    const NativeRunDescriptor *desc) {
            prepare_run(ctx, runtime, id, args, config, desc);
            auto &backend = *static_cast<CalendarQuotaBackend *>(ctx);
            backend.run_ids[runtime] = desc->run_id;
            int rc = backend.acquire(
                backend.leases[runtime], 1, SchedulerNotificationPurpose::CALENDAR_COUNTER, desc->pipeline_slot
            );
            if (rc != 0) {
                const uint64_t destroyed = 0;
                std::memcpy(runtime, &destroyed, sizeof(destroyed));
            }
            backend.bind_results.push_back(rc);
            return rc;
        };
        worker.launch_run_fn_ = [](void *ctx, void *runtime) {
            auto &backend = *static_cast<CalendarQuotaBackend *>(ctx);
            backend.launches.push_back(backend.run_ids.at(runtime));
            return launch_run(ctx, runtime);
        };
        worker.finalize_run_fn_ = [](void *ctx, void *runtime, int status) {
            static_cast<CalendarQuotaBackend *>(ctx)->leases.erase(runtime);
            return finalize_run(ctx, runtime, status);
        };
    }
};

TEST(ChipRunLaneCallerBuffersTest, AddressOnlySuccessorRetriesCalendarQuotaWaitInLaunchOrder) {
    CalendarQuotaBackend backend;
    ChipWorker worker;
    backend.install(worker, 1);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, device_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    ASSERT_EQ(backend.bind_results, (std::vector<int>{0, SIMPLER_RUNTIME_ERR_RESOURCE_WAIT}));
    second.activate();
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    ASSERT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    ASSERT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(backend.bind_results.back(), 0);
    EXPECT_EQ(backend.launches, (std::vector<uint64_t>{101, 102}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneCallerBuffersTest, AddressOnlySuccessorReclaimsCollectedCalendarPoolAndLaunchesInOrder) {
    CalendarQuotaBackend backend;
    ChipWorker worker;
    backend.install(worker, 2);
    ChipRunLane lane(worker);
    ChipRun warm = submit(lane, 100, 0, true, device_args());
    g_complete[0] = true;
    ASSERT_TRUE(warm.done());
    ChipRun first = submit(lane, 101, 0, true, device_args());
    ASSERT_EQ(backend.counts.allocated, 2u);
    ASSERT_TRUE(warm.wait_until(ChipRun::Deadline::max()));
    ChipRun second = submit(lane, 102, 1, false, host_args());
    EXPECT_EQ(backend.bind_results, (std::vector<int>{0, 0, 0}));
    EXPECT_EQ(backend.counts.released, 1);
    second.activate();
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    ASSERT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    ASSERT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(backend.launches, (std::vector<uint64_t>{100, 101, 102}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneCallerBuffersTest, AddressOnlyBackendPreparesWithoutBorrowButKeepsLaunchOrdered) {
    for (bool successor_uses_device : {true, false}) {
        SCOPED_TRACE(successor_uses_device ? "external DEVICE successor" : "HOST successor");
        ChipWorker worker;
        prime_worker(worker);
        worker.supports_concurrent_native_prepare_fn_ = [](void *) -> int {
            return PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY;
        };
        ChipRunLane lane(worker);

        ChipRun first = submit(lane, 101, 0, true, device_args());
        // The HOST case leaves the predecessor's external DEVICE span as the only join blocker.
        const auto successor_args = successor_uses_device ? device_args() : host_args();
        ChipRun second = submit(lane, 102, 1, false, successor_args);
        EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
        second.activate();
        EXPECT_FALSE(second.launched());
        EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1"}));

        g_complete[0] = true;
        EXPECT_TRUE(first.done());
        EXPECT_TRUE(second.launched());
        EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "launch1"}));

        g_complete[1] = true;
        EXPECT_TRUE(second.done());
        lane.close();
        worker.finalize();
    }
}

TEST(ChipRunLaneCallerBuffersTest, ABorrowedDeviceArgumentReachesTheDeviceEarly) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    ChipRunLane lane(worker);

    // The reference is what makes the caller's address admissible: with it the successor's device
    // arguments no longer keep it off the joined path.
    ChipRun first = submit(lane, 101, 0, true, device_args());
    ChipRun second = submit(lane, 102, 1, false, device_args());
    second.activate();
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    // One per slot, and both held while both runs are live.
    EXPECT_EQ(g_borrowed, (std::vector<uint64_t>{1, 2}));
    EXPECT_TRUE(g_released.empty());

    g_complete[0] = true;
    g_complete[1] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.done());
    // Each reference is given back at its own run's finalize, and given back rather than kept:
    // the finalize succeeded, so the last consumer is proven done.
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{1, 0}, {2, 0}}));
    lane.close();
    worker.finalize();
}

// A predecessor whose device span has no provable owner carries no successor *preparation*
// either, not just no joined launch. The successor's bind runs its own host graph build, which can
// read a device argument's bytes; the only thing that keeps it off bytes the run ahead has not
// produced is that run's declaration; an external span has no tracked write dependency.
TEST(ChipRunLaneCallerBuffersTest, AnUnprovableFrontCarriesNoConcurrentPreparation) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    g_borrow_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    ChipRunLane lane(worker);

    ChipRun first = submit(lane, 101, 0, true, device_args());
    ASSERT_TRUE(first.launched());
    ASSERT_TRUE(g_borrowed.empty()) << "the front proved no owner for its device span";

    // Admitted and activated, and still not prepared: the front is launched and the backend
    // supports concurrent preparation, so the shape is the only thing refusing it.
    ChipRun second = submit(lane, 102, 1, true, host_args());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
    EXPECT_FALSE(second.launched());

    // It prepares at the front instead, once the run ahead has retired.
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "launch1"}));

    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneCallerBuffersTest, AnUnprovableDeviceArgumentStaysOnTheSerialPath) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    g_borrow_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    ChipRunLane lane(worker);

    // A refused borrow is an address whose owner this context cannot prove. The run is admitted
    // and correct, it simply does not overlap — which is the behaviour it had before any of this.
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, device_args());
    second.activate();
    EXPECT_FALSE(second.launched());
    EXPECT_TRUE(g_borrowed.empty());
    EXPECT_TRUE(g_released.empty()) << "no run has retired yet";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    // Every retired run is discharged, borrow or no borrow: the release is also what drops the
    // declaration its bind may have made, and a run whose borrow was refused can still have made
    // one. So a release with nothing to give back is the ordinary case, not a leak.
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{1, 0}}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneCallerBuffersTest, AFailedBorrowLeavesNoQueuedRunBehind) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    ChipRunLane lane(worker);

    ChipRun first = submit(lane, 101, 0, true, device_args());
    ASSERT_TRUE(first.launched());
    ASSERT_EQ(g_borrowed, (std::vector<uint64_t>{1}));

    // Taking the reference allocates, so it can fail. The run must then fail as a run — not leave
    // an entry queued behind the one still executing, which would make the lane's front a run
    // nothing will ever finish.
    g_borrow_throws = true;
    ChipRun second = submit(lane, 102, 1, false, device_args());
    // The handle carries the failure the borrow raised, unwrapped: admission stored this run's own
    // error, so the caller sees what actually went wrong rather than a lane-shaped substitute.
    EXPECT_ANY_THROW(second.activate());
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(second.owner_recovery_required());
    // A throw here acquired nothing and admitted nothing, so this run's identity never became
    // live in the table and there is nothing to discharge for it.
    EXPECT_EQ(g_borrowed, (std::vector<uint64_t>{1}));
    EXPECT_TRUE(g_released.empty());
    // The run ahead is untouched: still launched, still holding its own reference, and still the
    // front — so the slot the failed run had is free for the next admission.
    EXPECT_TRUE(first.launched());
    g_borrow_throws = false;
    ChipRun third = submit(lane, 103, 1, false, device_args());
    EXPECT_EQ(g_borrowed, (std::vector<uint64_t>{1, 2}));

    g_complete[0] = true;
    g_complete[1] = true;
    EXPECT_TRUE(first.done());
    third.activate();
    EXPECT_TRUE(third.done());
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{1, 0}, {2, 0}}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneCallerBuffersTest, AnUnprovenLastConsumerKeepsTheReference) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    ChipRunLane lane(worker);

    ChipRun run = submit(lane, 101, 0, true, device_args());
    ASSERT_TRUE(run.launched());
    // Neither the physical wait nor the explicit observer proves a stopped reader.
    g_completion_rc = -6;
    g_wait_rc = -7;
    g_finalize_rc = -5;
    EXPECT_FALSE(run.done());
    EXPECT_THROW(run.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
    EXPECT_TRUE(run.done());
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{1, 1}}));

    g_finalize_rc = 0;
    EXPECT_THROW(lane.close(), std::runtime_error);
    int teardown_ctx = 0;
    worker.device_ctx_ = &teardown_ctx;
    worker.destroy_device_context_fn_ = [](void *) {};
    worker.finalize();
}

TEST(ChipRunLaneCallerBuffersTest, ARefusedFixedDepthPlanAbortKeepsTheWaitingRunsBorrow) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    ASSERT_FALSE(worker.automatic_admission_);
    unsigned aborts = 0;
    // The callback ABI has no capture, so the context owns the observed count.
    worker.device_ctx_ = &aborts;
    worker.abort_run_plan_fn_ = [](void *ctx, uint32_t slot, uint64_t epoch) -> int {
        ++*static_cast<unsigned *>(ctx);
        EXPECT_EQ(slot, 1u);
        EXPECT_EQ(epoch, 0u);
        return PTO_RUNTIME_ERR_INVALID_STATE;
    };
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, device_args());
    ASSERT_TRUE(first.launched());
    g_prepare_rc[1] = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    ChipRun waiting = submit(lane, 102, 1, true, device_args());
    ASSERT_FALSE(waiting.launched());
    EXPECT_THROW(waiting.abandon(), std::runtime_error);
    EXPECT_EQ(aborts, 1u);
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 1}}));
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 1}, {1, 0}}));
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.device_ctx_ = nullptr;
    worker.finalize();
}

// The lane, borrow table and guarded free are real; only device execution is stubbed.
TEST(ChipRunLaneCallerBuffersTest, MixedExternalOutputCannotDropOwnedInputOnUnprovenCompletion) {
    for (bool external_output : {false, true}) {
        for (bool completion_unproven : {false, true}) {
            SCOPED_TRACE(external_output);
            SCOPED_TRACE(completion_unproven);
            CallerDeviceBuffers buffers;
            buffers.record(reinterpret_cast<void *>(0x2000), 1);
            if (!external_output) buffers.record(reinterpret_cast<void *>(0x8000), 1);
            ChipWorker worker;
            prime_worker(worker);
            worker.device_ctx_ = &buffers;
            worker.device_borrow_caller_buffers_ctx_fn_ = [](void *ctx, const CallerBufferSpan *spans, uint32_t count,
                                                             uint64_t id) {
                std::vector<CallerDeviceBuffers::Span> held;
                for (uint32_t i = 0; i < count; ++i)
                    held.push_back({spans[i].addr, spans[i].bytes});
                return static_cast<CallerDeviceBuffers *>(ctx)->borrow(id, held.data(), held.size()) ?
                           0 :
                           PTO_RUNTIME_ERR_INVALID_STATE;
            };
            worker.device_release_caller_buffers_ctx_fn_ = [](void *ctx, uint64_t id, int keep) {
                static_cast<CallerDeviceBuffers *>(ctx)->release(id, keep != 0);
            };
            worker.device_free_caller_buffer_ctx_fn_ = [](void *ctx, void *ptr) {
                return static_cast<CallerDeviceBuffers *>(ctx)->forget_if_unborrowed(ptr) ?
                           0 :
                           PTO_RUNTIME_ERR_INVALID_STATE;
            };
            ChipRunLane lane(worker);
            auto args = device_args();
            auto output = args.tensor(0);
            output.buffer.addr = 0x8000;
            args.add_tensor(output);
            ChipRun run = submit(lane, 101, 0, true, args);
            ASSERT_TRUE(run.launched());
            ChipRun successor;
            if (external_output) {
                successor = submit(lane, 102, 1, false, host_args());
                successor.activate();
                EXPECT_FALSE(successor.launched());
                EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
            }
            // HBG declares only its output; the owned input is never a write dependency.
            const CallerDeviceBuffers::Span write[] = {{0x8000, 1}};
            ASSERT_TRUE(buffers.declare_writes(1, write, 1));
            EXPECT_THROW(worker.free(0x2000), std::runtime_error);
            g_finalize_rc = completion_unproven ? -5 : 0;
            g_wait_rc = completion_unproven ? -7 : 0;
            g_completion_rc = completion_unproven ? -6 : 0;
            g_complete[0] = !completion_unproven;
            if (completion_unproven) {
                EXPECT_FALSE(run.done());
                EXPECT_THROW(run.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
            }
            EXPECT_TRUE(run.done());
            if (completion_unproven) {
                EXPECT_THROW(worker.free(0x2000), std::runtime_error);
                EXPECT_THROW(lane.close(), std::runtime_error);
            } else {
                EXPECT_NO_THROW(worker.free(0x2000));
                EXPECT_NO_THROW(lane.close());
            }
            g_finalize_rc = 0;
            worker.destroy_device_context_fn_ = [](void *) {};
            worker.finalize();
        }
    }
}

TEST(ChipRunLaneCallerBuffersTest, StreamErrorReleasesCallerBorrowOnlyWithIndependentLastUse) {
    for (bool physical_complete : {false, true}) {
        SCOPED_TRACE(physical_complete);
        EXPECT_EXIT(
            ([&] {
                struct Owner {
                    CallerDeviceBuffers buffers;
                    std::vector<std::pair<uint64_t, int>> releases;
                    size_t successful_frees{0};
                } owner;
                owner.buffers.record(reinterpret_cast<void *>(0x2000), 1);
                ChipWorker worker;
                prime_worker(worker);
                worker.device_ctx_ = &owner;
                worker.device_borrow_caller_buffers_ctx_fn_ = [](void *ctx, const CallerBufferSpan *spans,
                                                                 uint32_t count, uint64_t id) {
                    std::vector<CallerDeviceBuffers::Span> held;
                    for (uint32_t i = 0; i < count; ++i)
                        held.push_back({spans[i].addr, spans[i].bytes});
                    return static_cast<Owner *>(ctx)->buffers.borrow(id, held.data(), held.size()) ?
                               0 :
                               PTO_RUNTIME_ERR_INVALID_STATE;
                };
                worker.device_release_caller_buffers_ctx_fn_ = [](void *ctx, uint64_t id, int keep) {
                    auto &state = *static_cast<Owner *>(ctx);
                    state.releases.emplace_back(id, keep);
                    state.buffers.release(id, keep != 0);
                };
                worker.device_free_caller_buffer_ctx_fn_ = [](void *ctx, void *ptr) -> int {
                    auto &state = *static_cast<Owner *>(ctx);
                    if (!state.buffers.forget_if_unborrowed(ptr)) return PTO_RUNTIME_ERR_INVALID_STATE;
                    ++state.successful_frees;
                    return 0;
                };
                ChipRunLane lane(worker);
                ChipRun run = submit(lane, 101, 0, true, device_args());
                if (!run.launched()) std::_Exit(1);
                try {
                    worker.free(0x2000);
                    std::_Exit(2);
                } catch (const std::runtime_error &error) {
                    if (std::string(error.what()).find("still in use by a submitted run") == std::string::npos)
                        std::_Exit(3);
                }
                if (owner.successful_frees != 0 || !owner.releases.empty()) std::_Exit(4);
                g_wait_rc = 507018;
                g_finalize_rc = 507018;
                g_completion_rc = 507018;
                g_complete[0] = physical_complete;
                if (run.done() != physical_complete) std::_Exit(5);
                if (std::count(g_events.begin(), g_events.end(), "wait0") != 0 ||
                    std::count(g_events.begin(), g_events.end(), "finalize0") != 0)
                    std::_Exit(20);
                if (physical_complete) {
                    worker.free(0x2000);
                    if (owner.successful_frees != 1) std::_Exit(6);
                }
                try {
                    (void)run.wait_until(ChipRunLane::Deadline::max());
                    std::_Exit(7);
                } catch (const std::runtime_error &error) {
                    if (std::string(error.what()).find("507018") == std::string::npos) std::_Exit(8);
                }
                if (!run.done()) std::_Exit(9);
                if (std::count(g_events.begin(), g_events.end(), "finalize0") != 1) std::_Exit(21);
                const size_t observations = std::count(g_events.begin(), g_events.end(), "wait0");
                if (observations != 1) std::_Exit(10);
                g_wait_rc = 0;
                try {
                    (void)run.wait_until(ChipRunLane::Deadline::max());
                    std::_Exit(11);
                } catch (const std::runtime_error &error) {
                    if (std::string(error.what()).find("507018") == std::string::npos) std::_Exit(12);
                }
                if (std::count(g_events.begin(), g_events.end(), "wait0") != observations) std::_Exit(13);
                if (!physical_complete) {
                    try {
                        worker.free(0x2000);
                        std::_Exit(14);
                    } catch (const std::runtime_error &error) {
                        if (std::string(error.what()).find("still in use by a submitted run") == std::string::npos)
                            std::_Exit(15);
                    }
                }
                if (owner.successful_frees != static_cast<size_t>(physical_complete)) std::_Exit(16);
                const std::vector<std::pair<uint64_t, int>> expected{{1, physical_complete ? 0 : 1}};
                if (owner.releases != expected) {
                    std::fprintf(
                        stderr, "proof=%d releases=%zu keep=%d\n", physical_complete, owner.releases.size(),
                        owner.releases.empty() ? -1 : owner.releases.back().second
                    );
                    std::_Exit(17);
                }
                try {
                    lane.close();
                    std::_Exit(18);
                } catch (const std::runtime_error &error) {
                    if (std::string(error.what()).find("507018") == std::string::npos) std::_Exit(19);
                }
                std::_Exit(0);
            }()),
            ::testing::ExitedWithCode(0), ""
        );
    }
}

TEST(ChipRunLaneCallerBuffersTest, CooperativeDrainTimeoutLetsStreamFailureWinAndRetainsBorrow) {
    EXPECT_EXIT(
        ([&] {
            struct Owner {
                CallerDeviceBuffers buffers;
                std::vector<std::pair<uint64_t, int>> releases;
                size_t successful_frees{0};
                int observation_rc{SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING};
            } owner;
            owner.buffers.record(reinterpret_cast<void *>(0x2000), 1);
            ChipWorker worker;
            prime_worker(worker);
            worker.device_ctx_ = &owner;
            worker.progress_run_observation_fn_ = [](void *ctx, void *, int *complete) -> int {
                *complete = 0;
                return static_cast<Owner *>(ctx)->observation_rc;
            };
            worker.device_borrow_caller_buffers_ctx_fn_ = [](void *ctx, const CallerBufferSpan *spans, uint32_t count,
                                                             uint64_t id) {
                std::vector<CallerDeviceBuffers::Span> held;
                for (uint32_t i = 0; i < count; ++i)
                    held.push_back({spans[i].addr, spans[i].bytes});
                return static_cast<Owner *>(ctx)->buffers.borrow(id, held.data(), held.size()) ?
                           0 :
                           PTO_RUNTIME_ERR_INVALID_STATE;
            };
            worker.device_release_caller_buffers_ctx_fn_ = [](void *ctx, uint64_t id, int keep) {
                auto &state = *static_cast<Owner *>(ctx);
                state.releases.emplace_back(id, keep);
                state.buffers.release(id, keep != 0);
            };
            worker.device_free_caller_buffer_ctx_fn_ = [](void *ctx, void *ptr) -> int {
                auto &state = *static_cast<Owner *>(ctx);
                if (!state.buffers.forget_if_unborrowed(ptr)) return PTO_RUNTIME_ERR_INVALID_STATE;
                ++state.successful_frees;
                return 0;
            };
            ChipRunLane lane(worker);
            ChipRun run = submit(lane, 101, 0, true, device_args());
            if (!run.launched()) std::_Exit(1);
            g_complete[0] = true;
            if (run.progress_observation()) std::_Exit(2);
            if (run.done() || run.lane_poisoned()) std::_Exit(12);
            if (std::count(g_events.begin(), g_events.end(), "finalize0") != 0) std::_Exit(13);
            ChipRun second = submit(lane, 102, 1, false, ChipStorageTaskArgs{});
            if (second.done()) std::_Exit(14);
            owner.observation_rc = 507018;
            g_wait_rc = 507018;
            g_finalize_rc = 507018;
            g_completion_rc = 507018;
            if (!run.progress_observation()) std::_Exit(15);
            if (!run.done() || !run.lane_poisoned()) std::_Exit(3);
            if (std::count(g_events.begin(), g_events.end(), "finalize0") != 1) std::_Exit(4);
            try {
                (void)run.wait_until(ChipRunLane::Deadline::max());
                std::_Exit(5);
            } catch (const std::runtime_error &error) {
                if (std::string(error.what()).find("507018") == std::string::npos) std::_Exit(6);
            }
            try {
                worker.free(0x2000);
                std::_Exit(7);
            } catch (const std::runtime_error &error) {
                if (std::string(error.what()).find("still in use by a submitted run") == std::string::npos)
                    std::_Exit(8);
            }
            if (owner.successful_frees != 0 ||
                owner.releases != (std::vector<std::pair<uint64_t, int>>{{1, 1}, {2, 1}}))
                std::_Exit(9);
            try {
                lane.close();
                std::_Exit(10);
            } catch (const std::runtime_error &error) {
                if (std::string(error.what()).find("507018") == std::string::npos) std::_Exit(11);
            }
            std::_Exit(0);
        }()),
        ::testing::ExitedWithCode(0), ""
    );
}

TEST(ChipRunLaneJoinedLaunchTest, MissingOrStalePrepareReleaseKeepsItsBorrow) {
    for (const bool stale : {false, true}) {
        SCOPED_TRACE(stale);
        ChipWorker worker;
        prime_worker(worker);
        prime_caller_buffers(worker);
        prime_caller_streams(worker);
        ChipRunLane lane(worker);
        int caller;
        ChipRun first = lane.submit(1, device_args(), CallConfig{}, nullptr, 0, &caller);
        worker.prepare_run_fn_ =
            stale ?
                +[](void *, void *runtime, int32_t, const void *, const CallConfig *,
                    const NativeRunDescriptor *descriptor) {
                    publish_released_preparation(runtime, descriptor->run_epoch - 1);
                    return -77;
                } :
                +[](void *, void *, int32_t, const void *, const CallConfig *, const NativeRunDescriptor *) {
                    return -77;
                };
        try {
            lane.submit(1, device_args(), CallConfig{}, nullptr, 0, &caller);
            FAIL() << "unproven preparation must fail";
        } catch (const RunPreparationRefused &) {
            FAIL() << "this attempt has no release proof";
        } catch (const std::runtime_error &) {}
        EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 1}}));
        EXPECT_FALSE(first.done());
        EXPECT_TRUE(lane.poisoned());
        EXPECT_THROW(lane.close(), std::runtime_error);
        EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 1}, {1, 0}}));
    }
}

TEST(ChipRunLaneCallerBuffersTest, ANativeBorrowFailureIsNotAnUnknownExternalSpan) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    const ChipWorker::CallerDeviceSpan span{0x2000, 1};
    g_borrow_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_FALSE(worker.borrow_caller_device_spans(1, &span, 1));
    g_borrow_rc = PTO_RUNTIME_ERR_INTERNAL;
    EXPECT_THROW(worker.borrow_caller_device_spans(2, &span, 1), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, FrameworkPredecessorFailureDuringCallerSubmitRefusesWithoutPoisoningRollback) {
    CallerSubmitBuffers buffers;
    ChipWorker worker;
    prime_worker(worker, 1);
    buffers.install(worker);
    prime_caller_streams(worker);
    ChipRunLane lane(worker);
    int caller = 0;
    ChipRun first = lane.submit(
        1, device_args(0x2000), CallConfig{}, nullptr, 0, &caller, nullptr, ChipRunOwner::FrameworkObserver
    );
    ASSERT_TRUE(first.launched());
    g_completion_rc = 507018;
    try {
        (void)lane.submit(1, device_args(0x4000), CallConfig{}, nullptr, 0, &caller);
        ADD_FAILURE() << "expected RunPreparationRefused wrapping predecessor error";
    } catch (const RunPreparationRefused &refused) {
        EXPECT_NE(std::string(refused.what()).find("507018"), std::string::npos);
    }
    EXPECT_FALSE(buffers.owners.borrowed(reinterpret_cast<void *>(0x4000)));
    EXPECT_NO_THROW(worker.free(0x4000));
    EXPECT_EQ(buffers.free_calls, 1);

    g_complete[0] = true;
    EXPECT_THROW((void)first.retire_framework(true), std::runtime_error);
    lane.close(false);
    worker.device_ctx_ = nullptr;
    worker.initialized_ = false;
}

TEST(ChipRunLaneJoinedLaunchTest, FiniteWaitCollectsStoppedFrontVerdictWithJoinedSuccessor) {
    ChipWorker worker;
    prime_worker(worker);
    bool chip_stopped = false;
    worker.device_ctx_ = &chip_stopped;
    worker.progress_run_observation_fn_ = [](void *ctx, void *runtime, int *complete) {
        *complete = 0;
        EXPECT_EQ(slot_of(runtime), 0u);
        return *static_cast<bool *>(ctx) ? static_cast<int>(SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING) : 0;
    };
    worker.collect_run_verdict_fn_ = [](void *, void *runtime, int budget) {
        EXPECT_EQ(slot_of(runtime), 0u);
        EXPECT_GT(budget, 0);
        g_events.push_back("collect0");
        return 507018;
    };
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    ASSERT_TRUE(first.launched());
    ASSERT_TRUE(second.launched());
    ASSERT_FALSE(first.progress_observation_nonblocking());
    chip_stopped = true;
    ASSERT_FALSE(first.progress_observation_nonblocking());
    EXPECT_FALSE(first.verdict_probe_pending());
    try {
        (void)first.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(100));
        ADD_FAILURE() << "finite wait missed the stopped front's stream verdict";
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find("507018"), std::string::npos);
    }
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "collect0"), 1);
    lane.close(false);
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneJoinedLaunchTest, ReleasedPreparationFinalizationDoesNotPoisonLane) {
    ChipWorker worker;
    prime_worker(worker);
    worker.finalize_run_fn_ = [](void *, void *runtime, int) {
        publish_released_preparation(runtime, g_prepare_epochs[slot_of(runtime)]);
        return -899;
    };
    ChipRunLane lane(worker);
    auto run = lane.submit(1, host_args(), CallConfig{});
    g_complete[0] = true;
    EXPECT_THROW((void)run.wait_until(ChipRun::Deadline::max()), RunPreparationRefused);
    EXPECT_FALSE(lane.poisoned());
    lane.close();
    worker.initialized_ = false;
}

TEST(ChipRunLaneJoinedLaunchTest, FinalizeReportsCarrierVerdictAcrossRetentionAndDestruction) {
    for (bool destroyed : {false, true}) {
        for (bool stream_failed : {false, true}) {
            SCOPED_TRACE(::testing::Message() << destroyed << "/" << stream_failed);
            ChipWorker worker;
            prime_worker(worker);
            struct Observation {
                SimplerNativeRunState state;
                bool destroy;
                bool fail_stream;
            } observed{
                {1, 0, SIMPLER_RUN_VERDICT_OFFCHIP_ENGINE, 0, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED},
                destroyed,
                stream_failed
            };
            worker.device_ctx_ = &observed;
            worker.inspect_run_state_fn_ = [](void *ctx, void *runtime, SimplerNativeRunState *out) {
                uint64_t tag{};
                std::memcpy(&tag, runtime, sizeof(tag));
                EXPECT_EQ(tag, kNativeRunContextMagic);
                *out = static_cast<Observation *>(ctx)->state;
                return 0;
            };
            worker.poll_run_fn_ = [](void *, void *) {
                return static_cast<int>(SIMPLER_NATIVE_RUN_POLL_ERROR);
            };
            worker.finalize_run_fn_ = [](void *ctx, void *runtime, int deliver) {
                auto &obs = *static_cast<Observation *>(ctx);
                EXPECT_EQ(deliver, 0);
                if (obs.fail_stream) {
                    obs.state.stream_settled = 1;
                    obs.state.verdict_origin = SIMPLER_RUN_VERDICT_EXECUTION_STREAM;
                    obs.state.verdict_code = 507018;
                }
                if (obs.destroy) {
                    obs.state.last_use_proved = 1;
                    publish_proved_last_use(runtime, g_prepare_epochs[slot_of(runtime)], &obs.state);
                }
                return obs.destroy ? 0 : 107002;
            };
            ChipRunLane lane(worker);
            auto run = lane.submit(1, host_args(), CallConfig{});
            ASSERT_TRUE(run.done_nonblocking());
            try {
                (void)run.wait_until(ChipRun::Deadline::max());
                ADD_FAILURE() << "lost the run verdict";
            } catch (const std::runtime_error &err) {
                const std::string message = err.what();
                EXPECT_NE(
                    message.find(std::to_string(stream_failed ? 507018 : SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED)),
                    std::string::npos
                );
                EXPECT_EQ(message.find("107002"), std::string::npos);
            }
            EXPECT_EQ(worker.native_runs_.empty(), destroyed);
            lane.close(false);
            worker.device_ctx_ = nullptr;
            worker.initialized_ = false;
        }
    }
}

TEST(ChipRunLaneJoinedLaunchTest, FiniteWaitOnlyCollectsVerdictAfterExecutionStops) {
    int polls = 0;
    ChipWorker worker;
    prime_worker(worker, 1);
    worker.device_ctx_ = &polls;
    worker.destroy_device_context_fn_ = [](void *) {};
    worker.poll_run_fn_ = [](void *ctx, void *runtime) -> int {
        g_complete[slot_of(runtime)] = ++*static_cast<int *>(ctx) == 3;
        return poll_run(ctx, runtime);
    };
    worker.collect_run_verdict_fn_ = [](void *, void *runtime, int) -> int {
        EXPECT_TRUE(g_complete[slot_of(runtime)]);
        return g_complete[slot_of(runtime)] ? 0 : SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    };
    ChipRunLane lane(worker);
    ChipRun run = lane.submit(1, host_args(), CallConfig{});
    EXPECT_TRUE(run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2)));
    EXPECT_EQ(polls, 3);
    lane.close();
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneJoinedLaunchTest, RetiredDiagnosticsAwaitTheStrongStreamVerdict) {
    using namespace std::chrono_literals;
    enum class Observer { Finite, Cooperative, AlreadyEnded };
    for (const auto observer : {Observer::Finite, Observer::Cooperative, Observer::AlreadyEnded}) {
        for (const int stream_error : {0, 507018}) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(observer) << "/" << stream_error);
            struct Verdict {
                SimplerNativeRunState state;
                int stream_error;
                bool ready{false};
                int collects{0};
            } verdict{{}, stream_error};
            ChipWorker worker;
            prime_worker(worker, 1);
            worker.device_ctx_ = &verdict;
            worker.inspect_run_state_fn_ = [](void *ctx, void *, SimplerNativeRunState *out) {
                *out = static_cast<Verdict *>(ctx)->state;
                return 0;
            };
            worker.progress_run_observation_fn_ = [](void *, void *, int *complete) {
                *complete = 1;
                return 0;
            };
            worker.collect_run_verdict_fn_ = [](void *ctx, void *, int) {
                auto &verdict = *static_cast<Verdict *>(ctx);
                ++verdict.collects;
                if (!verdict.ready) return static_cast<int>(SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
                verdict.state.stream_settled = 1;
                if (verdict.stream_error) {
                    verdict.state.verdict_origin = SIMPLER_RUN_VERDICT_EXECUTION_STREAM;
                    verdict.state.verdict_code = verdict.stream_error;
                }
                return static_cast<int>(verdict.state.verdict_code);
            };
            ChipRunLane lane(worker);
            auto run = lane.submit(1, host_args(), CallConfig{});
            g_complete[0] = true;
            verdict.state = {1, 1, SIMPLER_RUN_VERDICT_DIAGNOSTICS, 0, -77, 0};
            if (observer == Observer::Cooperative) {
                ASSERT_FALSE(run.progress_observation_nonblocking());
                ASSERT_TRUE(run.verdict_probe_pending());
                ASSERT_FALSE(run.probe_stopped_verdict());
            } else if (observer == Observer::AlreadyEnded) {
                ASSERT_TRUE(run.done());
                EXPECT_THROW(run.observe_ended_error(), NativeRunWaitIncomplete);
            } else {
                ASSERT_FALSE(run.wait_until(ChipRun::Clock::now() + 20ms));
            }
            EXPECT_GT(verdict.collects, 0);
            EXPECT_FALSE(lane.poisoned());
            EXPECT_FALSE(run.error_finish_deferred());
            verdict.ready = true;
            if (observer == Observer::Cooperative) {
                ASSERT_FALSE(run.progress_observation_nonblocking());
                ASSERT_TRUE(run.verdict_probe_pending());
                ASSERT_TRUE(run.probe_stopped_verdict());
            } else if (observer == Observer::AlreadyEnded) {
                ASSERT_TRUE(run.observe_ended_error());
            }
            try {
                (void)run.wait_until(ChipRun::Clock::now() + 1s);
                ADD_FAILURE() << "missing terminal verdict";
            } catch (const std::runtime_error &error) {
                EXPECT_NE(std::string(error.what()).find(stream_error ? "507018" : "-77"), std::string::npos);
            }
            lane.close(false);
            worker.device_ctx_ = nullptr;
        }
    }
}

TEST(ChipRunLaneJoinedLaunchTest, OwnedFinalizeContextRefusalKeepsTheEndedRunRetryable) {
    struct Context {
        SimplerNativeRunState state{1, 1, SIMPLER_RUN_VERDICT_NONE, 1, 0, 0};
        bool refuse{true};
        int destroyed{0};
    } ctx;
    ChipWorker worker;
    prime_worker(worker, 1);
    worker.device_ctx_ = &ctx;
    worker.inspect_run_state_fn_ = [](void *ctx, void *, SimplerNativeRunState *out) {
        *out = static_cast<Context *>(ctx)->state;
        return 0;
    };
    worker.finalize_run_fn_ = [](void *ctx, void *runtime, int deliver) {
        auto &owner = *static_cast<Context *>(ctx);
        owner.state.context_refusal_code = owner.refuse ? 107002 : 0;
        if (owner.refuse) return 107002;
        ++owner.destroyed;
        return finalize_run(ctx, runtime, deliver);
    };
    ChipRunLane lane(worker);
    auto run = lane.submit(1, host_args(), CallConfig{});
    g_complete[0] = true;
    EXPECT_THROW((void)run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(1)), ExecutionContextRefused);
    EXPECT_FALSE(lane.poisoned());
    EXPECT_EQ(worker.native_runs_.size(), 1u);
    EXPECT_EQ(ctx.destroyed, 0);
    ctx.refuse = false;
    EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(ctx.destroyed, 1);
    lane.close();
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneJoinedLaunchTest, OwnedObservationRefusalPreservesTheNativeOperationLease) {
    struct Context {
        SimplerNativeRunState state{};
        int bind_rc{107002};
        int attempts{0};
        int enter() {
            ++attempts;
            state.context_refusal_code = bind_rc;
            return bind_rc;
        }
    } ctx;
    ChipWorker worker;
    prime_worker(worker, 1);
    worker.device_ctx_ = &ctx;
    worker.inspect_run_state_fn_ = [](void *ctx, void *, SimplerNativeRunState *out) {
        *out = static_cast<Context *>(ctx)->state;
        return 0;
    };
    worker.wait_run_fn_ = worker.wait_run_completion_fn_ = [](void *ctx, void *) {
        return static_cast<Context *>(ctx)->enter();
    };
    worker.collect_run_verdict_fn_ = [](void *ctx, void *, int) {
        return static_cast<Context *>(ctx)->enter();
    };
    const auto args = host_args();
    const auto run = worker.prepare_native_run(1, &args, CallConfig{}, PipelineSlotLease{0, 0, 1});
    worker.launch_native_run(run);
    EXPECT_THROW(worker.wait_native_run_completion(run), ExecutionContextRefused);
    EXPECT_THROW(worker.collect_native_run_verdict(run), ExecutionContextRefused);
    EXPECT_THROW(worker.wait_native_run(run), ExecutionContextRefused);
    EXPECT_THROW(worker.finalize_native_run(run), ExecutionContextRefused);
    EXPECT_EQ(ctx.attempts, 4);
    ASSERT_EQ(worker.native_runs_.size(), 1u);
    EXPECT_EQ(worker.native_runs_.at(run.run_epoch)->ops_in_flight, 0u);
    EXPECT_FALSE(worker.native_runs_.at(run.run_epoch)->finalize_reserved);
    ctx.bind_rc = 0;
    EXPECT_NO_THROW(worker.finalize_native_run(run));
    EXPECT_TRUE(worker.native_runs_.empty());
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneJoinedLaunchTest, RefusedVerdictObservationKeepsTheRunRetryable) {
    for (const bool finite_wait : {false, true}) {
        SCOPED_TRACE(finite_wait);
        int context_rc = 0;
        ChipWorker worker;
        prime_worker(worker, 1);
        worker.device_ctx_ = &context_rc;
        worker.destroy_device_context_fn_ = [](void *) {};
        worker.validate_execution_context_fn_ = [](void *ctx) {
            return *static_cast<int *>(ctx);
        };
        worker.progress_run_observation_fn_ = [](void *, void *runtime, int *complete) -> int {
            *complete = g_complete[slot_of(runtime)];
            return *complete ? 0 : SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
        };
        worker.collect_run_verdict_fn_ = [](void *, void *runtime, int) -> int {
            return g_complete[slot_of(runtime)] ? 0 : SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
        };
        ChipRunLane lane(worker);
        ChipRun run = lane.submit(1, host_args(), CallConfig{});
        ASSERT_FALSE(run.progress_observation());
        ASSERT_TRUE(run.verdict_probe_pending());
        lane.set_verdict_probe_hook_for_test([&] {
            context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
        });
        if (finite_wait) {
            EXPECT_THROW(
                (void)run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(2)), ExecutionContextRefused
            );
        } else {
            EXPECT_THROW((void)run.probe_stopped_verdict(), ExecutionContextRefused);
        }
        EXPECT_FALSE(lane.poisoned());
        EXPECT_TRUE(run.verdict_probe_pending());
        context_rc = 0;
        lane.set_verdict_probe_hook_for_test({});
        EXPECT_FALSE(run.probe_stopped_verdict());
        g_complete[0] = true;
        EXPECT_TRUE(run.done());
        context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
        EXPECT_THROW((void)run.observe_ended_error(), ExecutionContextRefused);
        EXPECT_FALSE(lane.poisoned());
        context_rc = 0;
        EXPECT_FALSE(run.observe_ended_error());
        EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
        lane.close();
        worker.device_ctx_ = nullptr;
    }
}

TEST(ChipRunLaneJoinedLaunchTest, UnlockedVerdictProbeJoinsLaneCloseBeforeWorkerDestruction) {
    auto worker = std::make_unique<ChipWorker>();
    prime_worker(*worker, 1);
    worker->progress_run_observation_fn_ = [](DeviceContextHandle, RuntimeHandle, int *complete) -> int {
        *complete = 0;
        return SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
    };
    struct ProbeGate {
        std::promise<void> entered;
        std::shared_future<void> release;
        std::atomic<int> collect_calls{0};
    };
    static ProbeGate *g_gate = nullptr;
    std::promise<void> release_promise;
    ProbeGate gate{std::promise<void>{}, release_promise.get_future().share(), 0};
    g_gate = &gate;
    worker->collect_run_verdict_fn_ = [](DeviceContextHandle, RuntimeHandle, int) -> int {
        ++g_gate->collect_calls;
        return 0;
    };

    std::promise<void> close_waiting;
    auto close_waiting_future = close_waiting.get_future();
    auto lane = std::make_unique<ChipRunLane>(*worker);
    ChipRunLaneTestPeer::set_unlocked_worker_wait_hook(*lane, [&close_waiting] {
        close_waiting.set_value();
    });
    lane->set_verdict_probe_hook_for_test([] {
        g_gate->entered.set_value();
        g_gate->release.wait();
    });

    ChipRun run = lane->submit(1, host_args(), CallConfig{});
    ASSERT_TRUE(run.launched());
    EXPECT_FALSE(run.progress_observation());
    ASSERT_TRUE(run.verdict_probe_pending());

    auto entered_future = gate.entered.get_future();
    std::atomic<bool> probe_result{true};
    std::thread probe_thread([&] {
        probe_result.store(run.probe_stopped_verdict());
    });
    if (entered_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
        release_promise.set_value();
        probe_thread.join();
        FAIL() << "verdict probe did not reach its gate";
    }

    std::atomic<bool> teardown_done{false};
    std::thread teardown_thread([&] {
        lane->close(false);
        lane.reset();
        worker->initialized_ = false;
        worker.reset();
        teardown_done.store(true);
    });
    if (close_waiting_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
        EXPECT_TRUE(run.verdict_probe_pending());
        EXPECT_FALSE(teardown_done.load());
        EXPECT_THROW((void)lane->submit(1, host_args(), CallConfig{}), RunPreparationRefused);
    } else {
        ADD_FAILURE() << "teardown did not wait for the active verdict probe";
    }

    release_promise.set_value();
    probe_thread.join();
    teardown_thread.join();
    EXPECT_TRUE(teardown_done.load());
    EXPECT_FALSE(probe_result.load());
    EXPECT_EQ(gate.collect_calls.load(), 1);
    g_gate = nullptr;
}
