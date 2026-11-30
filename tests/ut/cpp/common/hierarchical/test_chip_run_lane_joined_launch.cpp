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

/**
 * The lane launching a *ready prefix* rather than only its front.
 *
 * The front is the oldest launched run, not the only one: everything behind it
 * that is activated, natively prepared and in scope follows it onto the device
 * while it is still executing. These tests pin the scope the lane enforces —
 * host-space tensors, exclusive diagnostics, no live communication or exported
 * device resource — the silent fallback when a backend declines, and that a
 * second launched run does not let a successor be reported finished ahead of
 * the run it was ordered behind.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "call_config.h"
#include "host/caller_device_buffers.h"
#include "host/device_buffer_owners.h"
#include "run_resource_arena.h"
#include "runtime_c_api.h"
#include "task_args.h"
#include "tensor.h"
#include "types.h"

#define private public
#include "chip_worker.h"
#undef private
#include "chip_run_lane.h"

#include <gtest/gtest.h>

namespace {

std::unordered_map<void *, uint32_t> g_slots;
std::array<bool, 4> g_complete{};
int g_wait_rc{0};
int g_completion_rc{0};
std::array<int, 4> g_launch_rc{};
std::array<int, 4> g_prepare_rc{};
std::array<uint64_t, 4> g_prepare_epochs{};
std::array<bool, 4> g_joinable_boundary_requested{};
int g_joined_rc{0};
bool g_joined_throws{false};
bool g_supports_joined{true};
// The backend's diagnostic answer, and what it was asked about. Recorded so a
// case can tell "the lane never asked" apart from "the backend said no".
bool g_supports_joined_diagnostic{true};
int g_diagnostic_queries{0};
std::vector<std::pair<uint32_t, uint32_t>> g_diagnostic_pairs;
std::vector<std::string> g_events;

uint32_t slot_of(void *runtime) { return g_slots.at(runtime); }

int prepare_run(
    void *, void *runtime, int32_t, const void *, const CallConfig *, const NativeRunDescriptor *descriptor
) {
    g_slots[runtime] = descriptor->pipeline_slot;
    g_complete[descriptor->pipeline_slot] = false;
    g_prepare_epochs[descriptor->pipeline_slot] = descriptor->run_epoch;
    g_joinable_boundary_requested[descriptor->pipeline_slot] = descriptor->joinable_boundary != 0;
    g_events.push_back("prepare" + std::to_string(descriptor->pipeline_slot));
    return g_prepare_rc[descriptor->pipeline_slot];
}

int launch_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("launch" + std::to_string(slot));
    return g_launch_rc[slot];
}

int launch_run_joined(void *, void *runtime, void *predecessor) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("joined" + std::to_string(slot) + "behind" + std::to_string(slot_of(predecessor)));
    if (g_joined_throws) throw std::runtime_error("joined launch threw");
    return g_joined_rc;
}

int poll_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    return g_complete[slot] ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
}

int wait_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("wait" + std::to_string(slot));
    if (g_wait_rc != 0) return g_wait_rc;
    g_complete[slot] = true;
    return 0;
}

int g_finalize_rc{0};

int wait_run_completion(void *, void *runtime) {
    if (g_completion_rc != 0) return g_completion_rc;
    g_complete[slot_of(runtime)] = true;
    return 0;
}

int finalize_run(void *, void *runtime, int) {
    g_events.push_back("finalize" + std::to_string(slot_of(runtime)));
    return g_finalize_rc;
}

int supports_successor(void *) { return 1; }
int supports_joined(void *) { return g_supports_joined ? 1 : 0; }
int supports_joined_diagnostic(void *, void *successor, void *predecessor) {
    g_diagnostic_queries++;
    g_diagnostic_pairs.emplace_back(slot_of(successor), slot_of(predecessor));
    return g_supports_joined_diagnostic ? 1 : 0;
}

void prime_worker(ChipWorker &worker, unsigned launch_depth = 2) {
    g_slots.clear();
    g_complete = {};
    g_wait_rc = 0;
    g_completion_rc = 0;
    g_launch_rc = {};
    g_prepare_rc = {};
    g_prepare_epochs = {};
    g_joinable_boundary_requested = {};
    g_joined_rc = 0;
    g_joined_throws = false;
    g_supports_joined = true;
    g_supports_joined_diagnostic = true;
    g_diagnostic_queries = 0;
    g_diagnostic_pairs.clear();
    g_finalize_rc = 0;
    g_events.clear();
    worker.launch_depth_ = launch_depth;
    worker.initialized_ = true;
    worker.pipeline_contract_ = {PTO_PIPELINE_CONTRACT_ABI_VERSION, 0, 2, {}};
    // One generation per granted set, as `init` sizes it: an unsized filter has no entry for
    // slot 0, and `is_admissible` refuses a lease outside it, so every preparation would be
    // refused as stale before reaching the stubs below.
    worker.pipeline_generations_.resize(2);
    worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
    worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
    worker.prepare_run_fn_ = prepare_run;
    worker.launch_run_fn_ = launch_run;
    worker.launch_run_joined_fn_ = launch_run_joined;
    worker.poll_run_fn_ = poll_run;
    worker.wait_run_fn_ = wait_run;
    worker.wait_run_completion_fn_ = wait_run_completion;
    worker.finalize_run_fn_ = finalize_run;
    worker.supports_concurrent_native_prepare_fn_ = supports_successor;
    worker.supports_joined_native_launch_fn_ = supports_joined;
    worker.supports_joined_diagnostic_launch_fn_ = supports_joined_diagnostic;
}

/** One host-space tensor, which is what keeps a run inside the joined scope. */
ChipStorageTaskArgs host_args() {
    ChipStorageTaskArgs args{};
    ChipTensor t{};
    const uint32_t shape = 1;
    t.init_external(reinterpret_cast<void *>(0x1000), 1, &shape, 1, DataType::UINT8, AddressSpace::HOST);
    args.add_tensor(t);
    return args;
}

/** The same, in the caller's own device address space. */
ChipStorageTaskArgs device_args() {
    ChipStorageTaskArgs args{};
    ChipTensor t{};
    const uint32_t shape = 1;
    t.init_external(reinterpret_cast<void *>(0x2000), 1, &shape, 1, DataType::UINT8, AddressSpace::DEVICE);
    args.add_tensor(t);
    return args;
}

ChipRun submit(
    ChipRunLane &lane, uint64_t run_id, uint32_t slot, bool activate, const ChipStorageTaskArgs &args,
    const CallConfig &config = CallConfig{}
) {
    return lane.submit(1, args, config, PipelineSlotLease{slot, 0, run_id}, run_id, run_id, nullptr, 0, activate);
}

// The caller-device-buffer hooks, for the runs whose arguments name one. A lane only borrows when
// the runtime publishes them, which is why every case above leaves them unset and keeps its
// device-tensor runs off the joined path.
int g_borrow_rc{0};
bool g_borrow_throws{false};
std::vector<uint64_t> g_borrowed;
std::vector<std::pair<uint64_t, int>> g_released;

int borrow_caller_buffers(void *, const CallerBufferSpan *, uint32_t count, uint64_t borrow_id) {
    if (g_borrow_throws) throw std::bad_alloc();
    if (g_borrow_rc != 0) return g_borrow_rc;
    (void)count;
    g_borrowed.push_back(borrow_id);
    return 0;
}

void release_caller_buffers(void *, uint64_t borrow_id, int keep) { g_released.emplace_back(borrow_id, keep); }

void prime_caller_buffers(ChipWorker &worker) {
    g_borrow_rc = 0;
    g_borrow_throws = false;
    g_borrowed.clear();
    g_released.clear();
    worker.device_borrow_caller_buffers_ctx_fn_ = borrow_caller_buffers;
    worker.device_release_caller_buffers_ctx_fn_ = release_caller_buffers;
}

int g_caller_validation_rc{0};
std::vector<void *> g_caller_streams;

int validate_caller_stream(void *, void *) { return g_caller_validation_rc; }
int launch_on_stream(void *ctx, void *runtime, void *stream, void *predecessor) {
    g_caller_streams.push_back(stream);
    return predecessor == nullptr ? launch_run(ctx, runtime) : launch_run_joined(ctx, runtime, predecessor);
}

void prime_caller_streams(ChipWorker &worker) {
    g_caller_validation_rc = 0;
    g_caller_streams.clear();
    worker.validate_caller_stream_fn_ = validate_caller_stream;
    worker.launch_run_on_stream_fn_ = launch_on_stream;
}

using Events = std::vector<std::string>;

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
    worker.finalize();
}

TEST(ChipRunLaneCallerBuffersTest, ARefusedPlanAbortKeepsTheWaitingRunsBorrow) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    worker.automatic_admission_ = true;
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
            worker.device_ctx_ = nullptr;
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

}  // namespace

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

namespace {
int g_domain_release_calls;
int g_domain_destroy_calls;
int g_domain_backend_rc;
class ChipWorkerDomainOwnersTest : public ::testing::Test {
protected:
    DeviceBufferOwners owners;
    ChipWorker worker;
    static constexpr uint64_t session = 7;
    void SetUp() override {
        g_domain_release_calls = g_domain_destroy_calls = g_domain_backend_rc = 0;
        prime_worker(worker);
        worker.device_ctx_ = &owners;
        worker.comm_alloc_domain_windows_fn_ = [](void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t,
                                                  uint32_t, uint64_t *ctx, uint64_t *base, size_t *size,
                                                  const CommWorkspaceConfig *) {
            if (g_domain_backend_rc != 0) return g_domain_backend_rc;
            *ctx = 0x8000;
            *base = 0xA000;
            *size = 4096;
            return 0;
        };
        worker.comm_query_domain_allocation_fn_ = [](CommHandle, uint64_t, CommAllocationSpan *spans, size_t capacity,
                                                     size_t *count) {
            *count = 2;
            if (spans == nullptr && capacity == 0) return 0;
            if (capacity < 2) return -1;
            spans[0] = {0x8000, 128};
            spans[1] = {0xA000, 4096};
            return 0;
        };
        worker.device_register_domain_owner_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a,
                                                         const CallerBufferSpan *spans, uint32_t count) {
            std::vector<DeviceBufferOwners::Span> views;
            for (uint32_t i = 0; i < count; ++i)
                views.push_back({spans[i].addr, spans[i].bytes});
            return static_cast<DeviceBufferOwners *>(ctx)->register_domain_owner(s, a, views.data(), views.size()) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_domain_owner_registered_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return static_cast<DeviceBufferOwners *>(ctx)->has_domain_owner(s, a) ? 1 : 0;
        };
        worker.device_begin_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return static_cast<DeviceBufferOwners *>(ctx)->begin_domain_release(s, a) ? 0 :
                                                                                        PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_finish_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a, int confirmed) {
            auto *owners = static_cast<DeviceBufferOwners *>(ctx);
            return (confirmed ? owners->finish_domain_release(s, a) : owners->mark_domain_release_unconfirmed(s, a)) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s) {
            return static_cast<DeviceBufferOwners *>(ctx)->begin_domain_session_release(s) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s, int confirmed) {
            return static_cast<DeviceBufferOwners *>(ctx)->finish_domain_session_release(s, confirmed != 0) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.comm_release_domain_windows_fn_ = [](void *, uint64_t, size_t, uint32_t) {
            ++g_domain_release_calls;
            return g_domain_backend_rc;
        };
        worker.comm_destroy_fn_ = [](void *) {
            ++g_domain_destroy_calls;
            return g_domain_backend_rc;
        };
    }
    void TearDown() override {
        worker.comm_sessions_.clear();
        worker.comm_session_index_.clear();
        worker.device_ctx_ = nullptr;
        worker.initialized_ = false;
    }
    void enable_run_borrows() {
        worker.device_borrow_caller_buffers_ctx_fn_ = [](void *ctx, const CallerBufferSpan *spans, uint32_t count,
                                                         uint64_t identity) {
            std::vector<DeviceBufferOwners::Span> views;
            for (uint32_t i = 0; i < count; ++i)
                views.push_back({spans[i].addr, spans[i].bytes});
            return static_cast<DeviceBufferOwners *>(ctx)->borrow(identity, views.data(), views.size()) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_release_caller_buffers_ctx_fn_ = [](void *ctx, uint64_t identity, int keep) {
            static_cast<DeviceBufferOwners *>(ctx)->release(identity, keep != 0);
        };
    }
    void allocate() { worker.comm_alloc_domain_windows(session, 11, {0}, 0, 4096, 0); }
    void grant() {
        const DeviceBufferOwners::Span spans[] = {{0x8000, 128}, {0xA000, 4096}};
        ASSERT_TRUE(owners.register_domain_owner(session, 11, spans, 2));
    }
};

TEST_F(ChipWorkerDomainOwnersTest, JoinedRunsBorrowContextEvenWithoutDeviceTensorOperands) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    allocate();
    enable_run_borrows();
    ChipRunLane lane(worker);
    auto args = host_args();
    ChipRun first = submit(lane, 101, 0, true, args);
    ChipRun second = submit(lane, 102, 1, false, args);
    second.activate();
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, LatePredecessorErrorDoesNotReleaseAnUnrelatedJoinedConsumersLoan) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    allocate();
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    ASSERT_TRUE(second.launched());
    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    g_wait_rc = -7;
    EXPECT_THROW(first.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
    EXPECT_FALSE(g_complete[1]);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_EQ(g_domain_destroy_calls, 0);
    EXPECT_FALSE(owners.begin_domain_release(session, 11));
    g_wait_rc = 0;
    g_complete[1] = true;
    EXPECT_THROW(lane.close(), std::runtime_error);
}

TEST_F(ChipWorkerDomainOwnersTest, UnknownDrainRetainsBothJoinedConsumersAndSession) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    allocate();
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    ASSERT_TRUE(second.launched());
    g_completion_rc = -6;
    g_wait_rc = -7;
    g_finalize_rc = -5;
    EXPECT_THROW(first.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_EQ(g_domain_destroy_calls, 0);
    EXPECT_FALSE(owners.begin_domain_release(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, PartialJoinedLaunchKeepsDomainUntilLastUseIsProven) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    allocate();
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    g_joined_throws = true;
    g_wait_rc = -7;
    g_finalize_rc = -5;
    second.activate();
    EXPECT_TRUE(lane.poisoned());
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_FALSE(owners.begin_domain_release(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, RejectedJoinFallsBackWithoutLosingDomainOwnership) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    allocate();
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    g_joined_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    second.activate();
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(lane.poisoned());
    EXPECT_FALSE(owners.begin_domain_release(session, 11));
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    second.wait_until(ChipRunLane::Deadline::max());
    lane.close();
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, AnUnattestedAllocationBlocksJoinsBesideAnOwnedDomain) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    allocate();
    enable_run_borrows();
    worker.comm_query_domain_allocation_fn_ = [](CommHandle, uint64_t, CommAllocationSpan *, size_t, size_t *) {
        return -1;
    };
    EXPECT_THROW(worker.comm_alloc_domain_windows(session, 12, {0}, 0, 4096, 0), std::runtime_error);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    EXPECT_FALSE(second.launched());
    lane.close();
}

TEST_F(ChipWorkerDomainOwnersTest, RejectedAllocationLeavesTheNextDomainEligibleToJoin) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    enable_run_borrows();
    g_domain_backend_rc = COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    EXPECT_THROW(worker.comm_alloc_domain_windows(session, 10, {0}, 0, 4096, 0), std::runtime_error);
    g_domain_backend_rc = 0;
    allocate();
    EXPECT_NE(worker.joined_comm_generation(), 0u);
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
}

TEST_F(ChipWorkerDomainOwnersTest, NewAllocationCannotJoinAnOlderResourceSnapshot) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    allocate();
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    EXPECT_FALSE(second.launched());
    lane.close();
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
}

TEST_F(ChipWorkerDomainOwnersTest, WorkspaceDomainsKeepSerialLaunch) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true);
    worker.comm_alloc_domain_windows(session, 11, {0}, 0, 4096, 1);
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    EXPECT_FALSE(second.launched());
    lane.close();
}

TEST_F(ChipWorkerDomainOwnersTest, AllocationEnrollsBackendAttestedViews) {
    allocate();
    EXPECT_TRUE(owners.has_domain_owner(session, 11));
    EXPECT_TRUE(owners.resolve(0x8000, 128, nullptr));
    EXPECT_TRUE(owners.resolve(0xA000, 4096, nullptr));
    EXPECT_EQ(owners.caller_allocation_count(), 0u);
}

TEST_F(ChipWorkerDomainOwnersTest, LoanWithoutNativeTokenStillBlocksExplicitRelease) {
    grant();
    const DeviceBufferOwners::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, ImplicitSessionCloseRevokesAndForgetsEnrolledViews) {
    grant();
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false);
    const DeviceBufferOwners::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 0);
    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, FailedBackendReleaseCannotBeRetriedOrReminted) {
    grant();
    g_domain_backend_rc = -77;
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
    const DeviceBufferOwners::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
}

TEST_F(ChipWorkerDomainOwnersTest, FailedBackendCloseQuarantinesViews) {
    grant();
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false);
    g_domain_backend_rc = COMM_RECLAMATION_UNCONFIRMED;
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
    const DeviceBufferOwners::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(worker.comm_sessions_.front().handle), session);
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, UnenrolledLegacyDomainKeepsItsOriginalReleasePath) {
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, ThrowingBackendCloseQuarantinesSession) {
    grant();
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false);
    worker.comm_destroy_fn_ = [](void *) -> int {
        ++g_domain_destroy_calls;
        throw std::runtime_error("backend close raised after partial cleanup");
    };
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(worker.comm_sessions_.front().handle), session);
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, InitializationAbortRetiresPublishedOwnerGrants) {
    grant();
    worker.comm_abort_domain_windows_fn_ = [](void *, uint64_t, size_t, uint32_t) {
        ++g_domain_release_calls;
        return 0;
    };
    EXPECT_NO_THROW(worker.comm_abort_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
    const DeviceBufferOwners::Span spans[] = {{0x8000, 128}, {0xA000, 4096}};
    EXPECT_TRUE(owners.register_domain_owner(session, 12, spans, 2));
}

TEST_F(ChipWorkerDomainOwnersTest, ThrowingBackendReleaseQuarantinesDomain) {
    grant();
    worker.comm_release_domain_windows_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ++g_domain_release_calls;
        throw std::runtime_error("backend release raised after partial cleanup");
    };
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
}

// The fake gate deliberately refuses to finalize Pending. This catches a
// cleanup path that tries to drain before publishing CANCEL without a hang.
std::map<uint32_t, uint32_t> g_gate_decisions;
std::vector<std::pair<uint32_t, uint32_t>> g_gate_claims;
int g_gate_enqueue_rc{0};
int g_gate_cancel_result{SIMPLER_NATIVE_RUN_CANCELLED};
int enqueue_held(void *, void *runtime, void *predecessor) {
    const auto slot = slot_of(runtime);
    g_events.push_back("held" + std::to_string(slot));
    if (g_gate_enqueue_rc != 0) return g_gate_enqueue_rc;
    if (predecessor != nullptr) EXPECT_NE(slot, slot_of(predecessor));
    g_gate_claims.emplace_back(slot, predecessor != nullptr ? slot_of(predecessor) : UINT32_MAX);
    g_gate_decisions[slot] = 0;
    return 0;
}
int release_gate(void *, const NativeRunDescriptor *descriptor, uint32_t decision) {
    EXPECT_EQ(descriptor->run_epoch, g_prepare_epochs[descriptor->pipeline_slot]);
    auto &current = g_gate_decisions.at(descriptor->pipeline_slot);
    if (current != 0 && current != decision) return PTO_RUNTIME_ERR_INVALID_STATE;
    current = decision;
    g_events.push_back((decision == 1 ? "go" : "cancel") + std::to_string(descriptor->pipeline_slot));
    return 0;
}
int finalize_gate(void *ctx, void *runtime, int deliver) {
    const auto slot = slot_of(runtime);
    const auto gate = g_gate_decisions.find(slot);
    if (gate == g_gate_decisions.end()) return finalize_run(ctx, runtime, deliver);
    g_events.push_back("drain" + std::to_string(slot));
    if (gate->second == 0) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (gate->second == 2) {
        EXPECT_EQ(deliver, 0);
        return g_gate_cancel_result;
    }
    return 0;
}
void prime_gate(ChipWorker &worker) {
    prime_worker(worker);
    g_gate_decisions.clear();
    g_gate_claims.clear();
    g_gate_enqueue_rc = 0;
    g_gate_cancel_result = SIMPLER_NATIVE_RUN_CANCELLED;
    worker.supports_execution_gate_fn_ = supports_successor;
    worker.enqueue_run_held_fn_ = enqueue_held;
    worker.release_execution_gate_fn_ = release_gate;
    worker.finalize_run_fn_ = finalize_gate;
}

TEST(ChipRunLaneGate, ActivationCannotReleaseGoBeforeExecutionFront) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    EXPECT_FALSE(second.launched());
    second.activate();
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_gate_decisions.at(1), 0u);
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    (void)second.done();
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_gate_decisions.at(1), 1u);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "launch1"), 0);
    lane.close();
}

TEST(ChipRunLaneGate, AbandonCancelsAndDrainsWithoutWaitingForPredecessor) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    EXPECT_NO_THROW(second.abandon());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(second.lane_poisoned());
    EXPECT_LT(
        std::find(g_events.begin(), g_events.end(), "cancel1"), std::find(g_events.begin(), g_events.end(), "drain1")
    );
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "go1"), 0);
    lane.close();
}

TEST(ChipRunLaneGate, InvalidEntryOutcomeIsNotSwallowedAsCancellation) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    g_gate_cancel_result = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_THROW(second.abandon(), std::runtime_error);
    EXPECT_TRUE(second.lane_poisoned());
    EXPECT_THROW(lane.close(), std::runtime_error);
}

TEST(ChipRunLaneGate, UnsupportedEnqueuePreservesOrdinaryPreparedRun) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.authorize_prepare();
    g_gate_enqueue_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    EXPECT_FALSE(second.enqueue_held());
    second.activate();
    EXPECT_TRUE(second.launched());
    EXPECT_TRUE(g_gate_decisions.empty());
    lane.close();
}

TEST(ChipRunLaneGate, LaneCloseCancelsUnactivatedHeldRun) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    EXPECT_NO_THROW(lane.close());
    EXPECT_EQ(g_gate_decisions.at(1), 2u);
    EXPECT_FALSE(second.launched());
}

TEST(ChipRunLaneGate, NewRunResourceSnapshotDoesNotRequirePredecessorToBorrowIt) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    worker.advance_comm_join_generation();
    auto second = submit(lane, 102, 1, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    second.abandon();
    lane.close();
}

TEST(ChipRunLaneGate, PendingIntermediateCannotBeSkippedToAcquireExecutionClaim) {
    ChipWorker worker;
    prime_gate(worker);
    worker.pipeline_contract_.pipeline_depth = 3;
    worker.pipeline_generations_.resize(3);
    worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto intermediate = submit(lane, 102, 1, false, host_args());
    auto successor = submit(lane, 103, 2, false, host_args());
    successor.authorize_prepare();
    EXPECT_FALSE(successor.enqueue_held());
    EXPECT_TRUE(g_gate_decisions.empty());
    successor.activate();
    EXPECT_FALSE(successor.launched());
    successor.abandon();
    intermediate.abandon();
    lane.close();
}

TEST(ChipRunLaneGate, SwimlaneOnlyMayBeHeldButOtherDeviceDiagnosticsStayConservative) {
    for (bool other_diagnostic : {false, true}) {
        ChipWorker worker;
        prime_gate(worker);
        ChipRunLane lane(worker);
        CallConfig config;
        config.enable_chip_swimlane = 1;
        config.enable_pmu = other_diagnostic ? 1 : 0;
        std::strcpy(config.output_prefix, "gate-lane-swimlane");
        auto first = submit(lane, 101, 0, true, host_args(), config);
        auto second = submit(lane, 102, 1, false, host_args(), config);
        second.authorize_prepare();
        EXPECT_EQ(second.enqueue_held(), !other_diagnostic);
        EXPECT_FALSE(second.launched());
        second.abandon();
        lane.close();
    }
}

TEST(ChipRunLaneGate, HeldCapacityRefusalDoesNotResubmitWithoutNewCredit) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.authorize_prepare();
    g_gate_enqueue_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    EXPECT_FALSE(second.enqueue_held());
    const auto attempts = std::count(g_events.begin(), g_events.end(), "held1");
    EXPECT_FALSE(second.enqueue_held());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "held1"), attempts);
    second.abandon();
    lane.close();
}

void grant_gate_slots(ChipWorker &worker, uint32_t slots) {
    worker.pipeline_contract_.pipeline_depth = slots;
    worker.pipeline_generations_.resize(slots);
    while (worker.runtime_bufs_.size() < slots)
        worker.runtime_bufs_.emplace_back(64, alignof(std::max_align_t), nullptr);
}

TEST(ChipRunLaneGate, ThreeHeldSuccessorsUseGrantedSlotsAndGoOnlyAtExecutionFront) {
    ChipWorker worker;
    prime_gate(worker);
    grant_gate_slots(worker, 4);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    auto third = submit(lane, 103, 2, false, host_args());
    auto fourth = submit(lane, 104, 3, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    EXPECT_EQ(third.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    third.authorize_prepare();
    ASSERT_TRUE(third.enqueue_held());
    EXPECT_EQ(fourth.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    fourth.authorize_prepare();
    ASSERT_TRUE(fourth.enqueue_held());
    EXPECT_EQ(g_gate_claims, (std::vector<std::pair<uint32_t, uint32_t>>{{1, 0}, {2, 1}, {3, 2}}));
    third.activate();
    fourth.activate();
    second.activate();
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(third.launched());
    EXPECT_FALSE(fourth.launched());
    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(third.launched());
    g_complete[1] = true;
    ASSERT_TRUE(second.done());
    EXPECT_TRUE(third.launched());
    EXPECT_FALSE(fourth.launched());
    g_complete[2] = true;
    ASSERT_TRUE(third.done());
    EXPECT_TRUE(fourth.launched());
    lane.close();
}

TEST(ChipRunLaneGate, ReverseCancellationDrainsIndependentHeldRunsAndRestoresClaimTail) {
    ChipWorker worker;
    prime_gate(worker);
    grant_gate_slots(worker, 3);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    auto third = submit(lane, 103, 2, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    third.authorize_prepare();
    ASSERT_TRUE(third.enqueue_held());
    EXPECT_THROW(submit(lane, 104, 1, false, host_args()), RunPreparationRefused);
    EXPECT_EQ(g_gate_claims.size(), 2u);
    third.abandon();
    EXPECT_FALSE(g_complete[0]);
    EXPECT_EQ(g_gate_decisions.at(1), 0u);
    second.abandon();
    auto later = submit(lane, 105, 1, false, host_args());
    later.authorize_prepare();
    ASSERT_TRUE(later.enqueue_held());
    EXPECT_EQ(g_gate_claims.back(), (std::pair<uint32_t, uint32_t>{1, 0}));
    later.abandon();
    lane.close();
}

TEST(ChipRunLaneGate, HeldClaimPermissionDoesNotBroadenOrdinaryJoinedOrProbeOperations) {
    using Op = ChipWorker::NativeRunOp;
    using Phase = ChipWorker::NativeRunPhase;
    EXPECT_TRUE(ChipWorker::native_run_op_admits_phase(Op::HeldClaimPredecessor, Phase::ENQUEUED_HELD));
    EXPECT_TRUE(ChipWorker::native_run_op_admits_phase(Op::HeldClaimPredecessor, Phase::LAUNCHED));
    EXPECT_FALSE(ChipWorker::native_run_op_admits_phase(Op::HeldClaimPredecessor, Phase::PREPARED));
    EXPECT_FALSE(ChipWorker::native_run_op_admits_phase(Op::Predecessor, Phase::ENQUEUED_HELD));
    EXPECT_FALSE(ChipWorker::native_run_op_admits_phase(Op::Probe, Phase::ENQUEUED_HELD));
}

TEST(ChipRunLaneGate, CapacityRefusalOfThirdRunLeavesHeldPredecessorAndRetriesOnCredit) {
    uint64_t credit = 1;
    ChipWorker worker;
    prime_gate(worker);
    grant_gate_slots(worker, 3);
    struct ResetContext {
        ChipWorker &worker;
        ~ResetContext() { worker.device_ctx_ = nullptr; }
    } reset_context{worker};
    worker.device_ctx_ = &credit;
    worker.credit_generation_fn_ = [](void *ctx) {
        return *static_cast<uint64_t *>(ctx);
    };
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    auto third = submit(lane, 103, 2, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    third.authorize_prepare();
    g_gate_enqueue_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    EXPECT_FALSE(third.enqueue_held());
    EXPECT_EQ(g_gate_decisions.at(1), 0u);
    EXPECT_EQ(g_gate_claims.size(), 1u);
    g_gate_enqueue_rc = 0;
    EXPECT_FALSE(third.enqueue_held());
    ++credit;
    ASSERT_TRUE(third.enqueue_held());
    EXPECT_EQ(g_gate_claims.back(), (std::pair<uint32_t, uint32_t>{2, 1}));
    third.abandon();
    second.abandon();
    lane.close();
    worker.device_ctx_ = nullptr;
}

TEST(ChipRunLaneGate, LateFailureOfActiveFrontCancelsWholeHeldChain) {
    ChipWorker worker;
    prime_gate(worker);
    grant_gate_slots(worker, 3);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    auto third = submit(lane, 103, 2, false, host_args());
    second.authorize_prepare();
    ASSERT_TRUE(second.enqueue_held());
    third.authorize_prepare();
    ASSERT_TRUE(third.enqueue_held());
    g_wait_rc = -992;
    EXPECT_THROW(first.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_EQ(g_gate_decisions.at(1), 2u);
    EXPECT_EQ(g_gate_decisions.at(2), 2u);
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(third.launched());
}

std::vector<int32_t> g_retained_requests;
int g_retained_error{0};
int grant_retained_capacity(void *, int32_t request) {
    g_retained_requests.push_back(request);
    if (g_retained_error != 0) return g_retained_error;
    return request <= 3 ? 0 : PTO_RUNTIME_ERR_UNSUPPORTED;
}
TEST(ChipRunLaneGate, RetainedCapacityFollowsActualGrantAndBackendCeiling) {
    ChipWorker worker;
    prime_gate(worker);
    worker.set_retained_epoch_limit_fn_ = grant_retained_capacity;
    g_retained_requests.clear();
    g_retained_error = 0;
    worker.negotiate_retained_epoch_capacity(6);
    EXPECT_EQ(g_retained_requests, (std::vector<int32_t>{6, 5, 4, 3}));
    EXPECT_EQ(worker.retained_epoch_limit_granted_, 3u);
    EXPECT_EQ(worker.launch_depth_, 2u);
}
TEST(ChipRunLaneGate, RetainedCapacityErrorIsNotMisreportedAsAResourceLimit) {
    ChipWorker worker;
    prime_gate(worker);
    worker.set_retained_epoch_limit_fn_ = grant_retained_capacity;
    g_retained_requests.clear();
    g_retained_error = PTO_RUNTIME_ERR_INTERNAL;
    const auto before = worker.retained_epoch_limit_granted_;
    EXPECT_THROW(worker.negotiate_retained_epoch_capacity(6), std::runtime_error);
    EXPECT_EQ(g_retained_requests, (std::vector<int32_t>{6}));
    EXPECT_EQ(worker.retained_epoch_limit_granted_, before);
    g_retained_error = 0;
}

}  // namespace
