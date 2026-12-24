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
 * host, borrowed or caller-owned Kernel tensors, matching diagnostics and known domain ownership
 * with no exported device region — how a declined join affects each caller, and that a
 * second launched run does not let a successor be reported finished ahead of
 * the run it was ordered behind.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "../../support/scheduler_notification_cache_fixture.h"
#include "call_config.h"
#include "host/auto_admission.h"
#include "host/caller_device_buffers.h"
#include "platform_comm/comm_context.h"
#include "run_resource_arena.h"
#include "runtime_c_api.h"
#include "task_args.h"
#include "tensor.h"
#include "types.h"

#define private public
#include "chip_worker.h"
#include "comm_teardown_error.h"
#undef private
#include "chip_run_lane.h"

#include <gtest/gtest.h>

extern "C" void fail_chip_run_allocation_after(int count);

namespace {

std::unordered_map<void *, uint32_t> g_slots;
std::array<bool, 4> g_complete{};
int g_wait_rc{0};
int g_completion_rc{0};
std::array<int, 4> g_launch_rc{};
std::array<int, 4> g_prepare_rc{};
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

int finalize_run(void *, void *runtime, char *, size_t) {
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

void prime_worker(ChipWorker &worker, uint32_t granted_sets = 2) {
    g_slots.clear();
    g_complete = {};
    g_wait_rc = 0;
    g_completion_rc = 0;
    g_launch_rc = {};
    g_prepare_rc = {};
    g_joinable_boundary_requested = {};
    g_joined_rc = 0;
    g_joined_throws = false;
    g_supports_joined = true;
    g_supports_joined_diagnostic = true;
    g_diagnostic_queries = 0;
    g_diagnostic_pairs.clear();
    g_finalize_rc = 0;
    g_events.clear();
    worker.initialized_ = true;
    worker.pipeline_contract_ = {0, granted_sets, {}};
    // One generation per granted set, as `init` sizes it: an unsized filter has no entry for
    // slot 0, and `is_admissible` refuses a lease outside it, so every preparation would be
    // refused as stale before reaching the stubs below.
    worker.pipeline_generations_.resize(granted_sets);
    worker.configure_runtime_storage(granted_sets, 64, alignof(std::max_align_t));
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

void prime_caller_buffers(ChipWorker &worker, CallerDeviceBuffers &buffers) {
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
    worker.prepare_run_fn_ = [](void *ctx, void *runtime, int32_t, const void *, const CallConfig *,
                                const NativeRunDescriptor *) {
        publish_released_preparation(runtime, ctx);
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

class BorrowedKernelSubmitTest : public ::testing::Test {
protected:
    CallerDeviceBuffers buffers;
    ChipWorker worker;
    int caller{};

    void prime(uint32_t slots = 2) {
        prime_worker(worker, slots);
        prime_caller_streams(worker);
        worker.execution_environment_ =
            ChipWorker::ExecutionEnvironment{static_cast<uint64_t>(getpid()), 1, 1, 0, true};
        prime_caller_buffers(worker, buffers);
        worker.supports_concurrent_native_prepare_fn_ = [](void *) -> int {
            return PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY;
        };
        worker.device_borrow_kernel_buffers_ctx_fn_ = [](void *ctx, const CallerBufferSpan *spans, uint32_t count,
                                                         uint32_t application_count, uint64_t id) -> int {
            using Status = CallerDeviceBuffers::KernelBorrowStatus;
            const auto status =
                static_cast<CallerDeviceBuffers *>(ctx)->borrow_kernel(id, spans, count, application_count);
            if (status == Status::Accepted) return 0;
            return status == Status::InvalidSpan ? PTO_RUNTIME_ERR_INVALID_ARGUMENT : PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.wait_run_completion_fn_ = [](void *ctx, void *runtime) {
            g_events.push_back("completion_wait" + std::to_string(slot_of(runtime)));
            return wait_run_completion(ctx, runtime);
        };
    }

    ChipRun enqueue(ChipRunLane &lane, const ChipStorageTaskArgs &args) {
        return lane.submit(1, args, CallConfig{}, nullptr, 0, &caller);
    }

    void TearDown() override {
        worker.device_ctx_ = nullptr;
        worker.finalize();
    }
};

TEST_F(BorrowedKernelSubmitTest, JoinsExternalDeviceTensorsWhilePredecessorIsIncomplete) {
    prime();
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    ASSERT_FALSE(first.done());
    auto second = enqueue(lane, device_args());
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller, &caller}));
    lane.close();
}

TEST_F(BorrowedKernelSubmitTest, HostControlWaitsForThePredecessorWithoutRepeatingPreparation) {
    prime();
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    ASSERT_FALSE(first.done());
    auto args = device_args();
    auto control = host_args().tensor(0);
    control.transfer = TensorTransfer::NONE;
    args.add_tensor(control);
    auto second = enqueue(lane, args);
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "completion_wait0", "launch1"}));
    lane.close();
}

TEST_F(BorrowedKernelSubmitTest, ResourceWaitAbortsTheSuccessorsPlanOnceWithoutWaitingForThePredecessor) {
    prime();
    buffers.record(reinterpret_cast<void *>(0x2000), 1);
    worker.abort_run_plan_fn_ = [](void *, uint32_t slot, const void *owner) {
        EXPECT_NE(owner, nullptr);
        g_events.push_back("abort" + std::to_string(slot));
        return 0;
    };
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    worker.prepare_run_fn_ = [](void *ctx, void *storage, int32_t id, const void *args, const CallConfig *config,
                                const NativeRunDescriptor *descriptor) {
        const int rc = prepare_run(ctx, storage, id, args, config, descriptor);
        return g_complete[0] ? rc : SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    };
    EXPECT_THROW(enqueue(lane, device_args()), RunPreparationRefused);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "abort1"}));
    EXPECT_FALSE(first.done());
    EXPECT_EQ(buffers.borrow_count(), 1u);
    lane.close();
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "abort1"), 1);
    EXPECT_EQ(buffers.borrow_count(), 0u);
}

TEST_F(BorrowedKernelSubmitTest, CrossingAKnownAllocationIsRefusedEvenOnAnEmptyLane) {
    prime(1);
    buffers.record(reinterpret_cast<void *>(0x2000), 1);
    ChipRunLane lane(worker);
    // The view touches 0x2000, but counting only nbytes() at the buffer base misses it.
    auto view = device_args().tensor(0);
    view.buffer = {0x1fff, 2};
    view.start_offset = 1;
    ChipStorageTaskArgs crossing{};
    crossing.add_tensor(view);
    EXPECT_THROW(enqueue(lane, crossing), RunPreparationRefused);
    EXPECT_TRUE(g_events.empty());
    EXPECT_EQ(buffers.borrow_count(), 0u);
    auto retry = enqueue(lane, device_args());
    EXPECT_TRUE(retry.launched());
    EXPECT_EQ(buffers.borrow_count(), 1u);
    lane.close();
    EXPECT_EQ(buffers.borrow_count(), 0u);
}

TEST_F(BorrowedKernelSubmitTest, MixedArgumentsRetainTheSuccessorsAllocationAfterAPredecessorError) {
    prime();
    ChipRunLane lane(worker);
    auto args = device_args();
    auto known = args.tensor(0);
    known.buffer.addr = 0x8000;
    args.add_tensor(known);
    void *base = reinterpret_cast<void *>(known.buffer.addr);
    buffers.record(base, 1);
    auto first = enqueue(lane, args);
    auto second = enqueue(lane, args);
    ASSERT_TRUE(second.launched());
    ASSERT_FALSE(g_complete[0]);
    ASSERT_EQ(buffers.borrow_count(), 2u);

    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    g_wait_rc = -7;
    EXPECT_THROW(first.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_FALSE(g_complete[1]);
    EXPECT_EQ(buffers.borrow_count(), 1u);
    EXPECT_FALSE(buffers.forget_if_unborrowed(base));
    g_wait_rc = 0;
    g_complete[1] = true;
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_TRUE(buffers.forget_if_unborrowed(base));
}

TEST_F(BorrowedKernelSubmitTest, FullLaneRefusesBeforePreparingAndAcceptsRetryAfterWait) {
    prime(1);
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    EXPECT_THROW(enqueue(lane, device_args()), RunPreparationRefused);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));
    EXPECT_FALSE(first.done());
    ASSERT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    auto retry = enqueue(lane, device_args());
    EXPECT_TRUE(retry.launched());
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller, &caller}));
    lane.close();
}

TEST_F(BorrowedKernelSubmitTest, CompletedPredecessorAllowsOrdinaryLaunchAfterDeclinedJoin) {
    prime();
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    g_complete[0] = true;
    g_joined_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    auto next = enqueue(lane, device_args());
    EXPECT_TRUE(next.launched());
    EXPECT_TRUE(first.execution_ended());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0", "launch1"}));
    lane.close();
}

TEST_F(BorrowedKernelSubmitTest, DeclinedJoinReleasesOnlyTheSuccessorAndLeavesBothSlotsReusable) {
    prime();
    worker.device_borrow_kernel_buffers_ctx_fn_ = nullptr;
    buffers.record(reinterpret_cast<void *>(0x2000), 1);
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    g_joined_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    EXPECT_THROW(enqueue(lane, device_args()), RunPreparationRefused);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0", "finalize1"}));
    EXPECT_FALSE(first.done());
    EXPECT_FALSE(lane.poisoned());
    EXPECT_EQ(buffers.borrow_count(), 1u);

    ASSERT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(buffers.borrow_count(), 0u);
    g_joined_rc = 0;
    g_events.clear();
    auto retry = enqueue(lane, device_args());
    auto next = enqueue(lane, device_args());
    EXPECT_TRUE(retry.launched() && next.launched());
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    lane.close();
    EXPECT_EQ(buffers.borrow_count(), 0u);
}

TEST_F(BorrowedKernelSubmitTest, LegacyBorrowCannotAdmitAnExternalSuccessor) {
    prime();
    worker.device_borrow_kernel_buffers_ctx_fn_ = nullptr;
    buffers.record(reinterpret_cast<void *>(0x2000), 1);
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    auto mixed = device_args();
    auto external = mixed.tensor(0);
    external.buffer.addr = 0x8000;
    mixed.add_tensor(external);
    EXPECT_THROW(enqueue(lane, mixed), RunPreparationRefused);
    EXPECT_EQ(g_caller_streams, (std::vector<void *>{&caller}));
    EXPECT_FALSE(first.done());
    EXPECT_EQ(buffers.borrow_count(), 1u);
    lane.close();
    EXPECT_EQ(buffers.borrow_count(), 0u);
}

TEST_F(BorrowedKernelSubmitTest, APartialJoinedLaunchCannotBeRetriedAsPressure) {
    prime();
    ChipRunLane lane(worker);
    auto first = enqueue(lane, device_args());
    g_joined_throws = true;
    try {
        enqueue(lane, device_args());
        FAIL() << "joined launch failure must reach the submitter";
    } catch (const RunPreparationRefused &) {
        FAIL() << "the joined launch may already have submitted device work";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("joined launch threw"), std::string::npos);
    }
    EXPECT_TRUE(lane.poisoned());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0", "finalize1"}));
    g_complete[0] = true;
    EXPECT_THROW(first.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_THROW(lane.close(), std::runtime_error);
}

TEST(ChipRunLaneJoinedLaunchTest, CallerSubmitWaitsForUnjoinablePredecessorBeforeReturning) {
    ChipWorker worker;
    prime_worker(worker);
    g_supports_joined = false;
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
    prime_worker(worker);
    g_supports_joined = false;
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
    worker.prepare_run_fn_ = [](void *ctx, void *runtime, int32_t, const void *, const CallConfig *,
                                const NativeRunDescriptor *) {
        publish_released_preparation(runtime, ctx);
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
    worker.finalize_run_fn_ = [](void *ctx, void *runtime, char *detail, size_t capacity) {
        const int rc = finalize_run(ctx, runtime, detail, capacity);
        if (rc == 0 && slot_of(runtime) == 1) publish_released_preparation(runtime, ctx);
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
    const auto run = worker.prepare_native_run(1, args, CallConfig{}, PipelineSlotLease{0, 0, 1});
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

TEST(ChipRunLaneJoinedLaunchTest, DirectPrepareCanReuseAFreeSlotDespiteASparseCapacityReport) {
    for (bool with_caller : {false, true}) {
        SCOPED_TRACE(with_caller);
        AutoAdmissionState admission;
        admission.configure(3);
        ChipWorker worker;
        prime_worker(worker, /*granted_sets=*/3);
        prime_caller_streams(worker);
        prime_caller_buffers(worker);
        worker.device_ctx_ = &admission;
        worker.destroy_device_context_fn_ = [](void *) {};
        worker.automatic_admission_ = true;
        worker.admissible_run_resource_sets_fn_ = [](void *ctx) {
            return static_cast<AutoAdmissionState *>(ctx)->affordable_sets(3);
        };
        worker.prepare_run_fn_ = [](void *ctx, void *runtime, int32_t id, const void *args, const CallConfig *config,
                                    const NativeRunDescriptor *descriptor) {
            int rc = prepare_run(ctx, runtime, id, args, config, descriptor);
            if (rc == 0) static_cast<AutoAdmissionState *>(ctx)->note_proven(descriptor->pipeline_slot);
            return rc;
        };
        ChipRunLane lane(worker);
        int caller;
        auto direct = [&] {
            return lane.submit(1, device_args(), CallConfig{}, nullptr, 0, with_caller ? &caller : nullptr);
        };
        ASSERT_EQ(worker.admissible_run_resource_sets(), 1u);
        auto first = direct();
        ASSERT_TRUE(g_joinable_boundary_requested[0]);
        ASSERT_EQ(worker.admissible_run_resource_sets(), 2u);
        auto second = direct();
        ASSERT_TRUE(second.launched());
        ASSERT_EQ(worker.admissible_run_resource_sets(), 3u);
        auto third = direct();
        ASSERT_TRUE(third.launched());
        EXPECT_FALSE(g_complete[0]);
        EXPECT_FALSE(g_complete[1]);
        EXPECT_EQ(g_borrowed, (std::vector<uint64_t>{1, 2, 3}));
        EXPECT_TRUE(g_released.empty());

        // Slot 0 lost its reusable resources. Once its owner finishes, direct
        // prepare can acquire them again while slots 1 and 2 are still live.
        admission.clear_proven(0);
        ASSERT_EQ(worker.admissible_run_resource_sets(), 1u);
        auto fourth = direct();
        EXPECT_TRUE(fourth.launched());
        EXPECT_FALSE(g_complete[1]);
        EXPECT_FALSE(g_complete[2]);
        EXPECT_EQ(g_borrowed, (std::vector<uint64_t>{1, 2, 3, 1}));
        EXPECT_EQ(g_events.back(), "joined0behind2");
        EXPECT_EQ(worker.admissible_run_resource_sets(), 3u);
        auto fifth = direct();
        EXPECT_TRUE(fifth.launched());
        EXPECT_EQ(g_events.back(), "joined1behind0");
        EXPECT_EQ(g_caller_streams.size(), with_caller ? 5u : 0u);
        lane.close();
        EXPECT_EQ(g_released.size(), g_borrowed.size());
        worker.finalize();
    }
}

TEST(ChipRunLaneJoinedLaunchTest, SingleSlotNeitherJoinsNorAsksForAJoinableBoundary) {
    ChipWorker worker;
    prime_worker(worker, /*granted_sets=*/1);
    ChipRunLane lane(worker);

    ChipRun first = submit(lane, 101, 0, true, host_args());
    EXPECT_FALSE(g_joinable_boundary_requested[0]);
    EXPECT_THROW(submit(lane, 102, 1, false, host_args()), RunPreparationRefused);
    EXPECT_FALSE(g_joinable_boundary_requested[1]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0"}));

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    ChipRun second = submit(lane, 102, 0, true, host_args());
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(g_joinable_boundary_requested[0]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare0", "launch0"}));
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

TEST(ChipRunLaneJoinedLaunchTest, CoreSwimlaneJoinsOnlyWhenBothRunsCaptureAndTheBackendAgrees) {
    for (const bool predecessor_captures : {false, true}) {
        ChipWorker worker;
        prime_worker(worker);
        ChipRunLane lane(worker);
        CallConfig core_swimlane;
        core_swimlane.enable_core_swimlane = 1;
        core_swimlane.output_prefix[0] = 'x';
        ChipRun first = submit(lane, 109, 0, true, host_args(), predecessor_captures ? core_swimlane : CallConfig{});
        ChipRun second = submit(lane, 110, 1, false, host_args(), core_swimlane);
        second.activate();

        EXPECT_EQ(g_diagnostic_queries, predecessor_captures ? 1 : 0);
        EXPECT_EQ(second.launched(), predecessor_captures);
        g_complete[0] = true;
        EXPECT_TRUE(first.done());
        EXPECT_TRUE(second.launched());
        lane.close();
        worker.finalize();
    }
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

TEST(ChipRunLaneJoinedLaunchTest, BoundedWaitKeepsDeclinedSuccessorLiveUntilPredecessorObservationFinishes) {
    ChipWorker worker;
    prime_worker(worker);
    worker.observes_shared_streams_fn_ = [](void *, void *) {
        return 1;
    };
    worker.progress_run_observation_fn_ = [](void *, void *runtime, int *complete) {
        *complete = g_complete[slot_of(runtime)];
        return 0;
    };
    ChipRunLane lane(worker);
    const CallConfig config = swimlane_config(1);
    g_joined_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;

    ChipRun first = submit(lane, 301, 0, true, host_args(), config);
    ChipRun second = submit(lane, 302, 1, false, host_args(), config);
    second.activate();
    ASSERT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0"}));
    ASSERT_FALSE(second.launched());
    ASSERT_FALSE(first.progress_observation());
    g_complete[0] = true;
    ASSERT_FALSE(second.done());
    ASSERT_TRUE(first.execution_ended());
    ASSERT_FALSE(second.launched());

    const auto before_wait = g_events;
    EXPECT_FALSE(second.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(20)));
    EXPECT_EQ(g_events, before_wait);
    EXPECT_TRUE(first.execution_ended());
    EXPECT_EQ(second.credit_deadline_for_test(), ChipRun::Deadline{});
    EXPECT_FALSE(second.launched());
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_TRUE(second.launched());
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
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

// Model the collector's admission check for each submitted recording.
constexpr size_t kTerminalBanks = 3;
std::map<uint64_t, int> g_bank_of;
std::vector<uint64_t> g_bank_declined;
std::vector<uint64_t> g_bank_permitted;
std::array<uint64_t, 2> g_run_of_slot{};

bool bank_available_for(uint64_t recording_key) {
    if (g_bank_of.count(recording_key) != 0) return true;
    return g_bank_of.size() < kTerminalBanks;
}

int supports_joined_diagnostic_banked(void *, void *successor, void *predecessor) {
    g_diagnostic_queries++;
    g_diagnostic_pairs.emplace_back(slot_of(successor), slot_of(predecessor));
    const uint64_t recording_key = g_run_of_slot[slot_of(successor)];
    const bool permitted = bank_available_for(recording_key);
    (permitted ? g_bank_permitted : g_bank_declined).push_back(recording_key);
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

// A full terminal bank leaves the successor prepared. The lane asks again
// before launch and joins only after a bank is available for the recording.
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

TEST(ChipRunLaneJoinedLaunchTest, DiagnosticCapacityStopsOnlyTheExcessJoinUntilRetirement) {
    ChipWorker worker;
    prime_worker(worker, /*granted_sets=*/3);
    worker.retained_epoch_limit_granted_ = 2;
    ChipRunLane lane(worker);
    const CallConfig level_one = swimlane_config(1);

    ChipRun first = submit(lane, 301, 0, true, host_args(), level_one);
    ChipRun second = submit(lane, 302, 1, false, host_args(), level_one);
    second.activate();
    ASSERT_TRUE(second.launched());
    ChipRun third = submit(lane, 303, 2, false, host_args(), level_one);
    third.activate();
    EXPECT_FALSE(third.launched());
    EXPECT_EQ(g_diagnostic_queries, 1) << "the third run cannot ask for a third epoch";

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(third.launched());
    EXPECT_FALSE(g_complete[1]);
    EXPECT_EQ(g_diagnostic_queries, 2);
    EXPECT_EQ(g_events.back(), "joined2behind1");
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneJoinedLaunchTest, OrdinaryRunsUseEveryGrantedSlotImmediately) {
    ChipWorker worker;
    prime_worker(worker, /*granted_sets=*/3);
    ChipRunLane lane(worker);

    // The diagnostic restriction must not narrow the ordinary path it sits
    // beside.
    ChipRun first = lane.submit(1, host_args(), CallConfig{});
    ChipRun second = lane.submit(1, host_args(), CallConfig{});
    ChipRun third = lane.submit(1, host_args(), CallConfig{});
    EXPECT_TRUE(second.launched());
    EXPECT_TRUE(third.launched());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_FALSE(g_complete[1]);
    EXPECT_EQ(g_events, (Events{"prepare0", "launch0", "prepare1", "joined1behind0", "prepare2", "joined2behind1"}));
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    g_complete[2] = true;
    EXPECT_TRUE(third.done());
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
    // refuses to finalize out of order, preserving each run's own result.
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
            backend.bind_results.push_back(rc);
            return rc;
        };
        worker.launch_run_fn_ = [](void *ctx, void *runtime) {
            auto &backend = *static_cast<CalendarQuotaBackend *>(ctx);
            backend.launches.push_back(backend.run_ids.at(runtime));
            return launch_run(ctx, runtime);
        };
        worker.finalize_run_fn_ = [](void *ctx, void *runtime, char *detail, size_t capacity) {
            static_cast<CalendarQuotaBackend *>(ctx)->leases.erase(runtime);
            return finalize_run(ctx, runtime, detail, capacity);
        };
    }
};

TEST(ChipRunLaneJoinedLaunchTest, DirectPrepareWaitsForTheActualResourceOwnerBeforeRetry) {
    CalendarQuotaBackend backend;
    ChipWorker worker;
    backend.install(worker, /*quota=*/1);
    worker.automatic_admission_ = true;
    worker.admissible_run_resource_sets_fn_ = [](void *) {
        return 1u;
    };
    ChipRunLane lane(worker);
    auto first = lane.submit(1, host_args(), CallConfig{});
    auto second = lane.submit(1, host_args(), CallConfig{});
    ASSERT_TRUE(first.launched());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_FALSE(second.launched());
    ASSERT_EQ(backend.bind_results, (std::vector<int>{0, SIMPLER_RUNTIME_ERR_RESOURCE_WAIT}));
    EXPECT_EQ(count_event("launch1"), 0u);
    g_complete[0] = true;
    ASSERT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    ASSERT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(backend.bind_results.back(), 0);
    EXPECT_EQ(count_event("launch0"), 1u);
    EXPECT_EQ(count_event("launch1"), 1u);
    lane.close();
    worker.finalize();
}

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

TEST(ChipRunLaneCallerBuffersTest, AllocationFailureBeforeBorrowLeavesSlotUsable) {
    // Argument storage, ChipRunState and its shared NativeCallArguments
    // are allocated before admission.
    // Only the FIFO insertion can fail after recording the generation.
    constexpr int fifo_allocation = 3;
    for (int fail_after = 0; fail_after <= fifo_allocation; ++fail_after) {
        SCOPED_TRACE(fail_after);
        ChipWorker worker;
        prime_worker(worker);
        prime_caller_buffers(worker);
        ChipRunLane lane(worker);
        const auto args = device_args();
        const CallConfig config{};
        fail_chip_run_allocation_after(fail_after);
        try {
            submit(lane, 102, 0, false, args, config);
            fail_chip_run_allocation_after(-1);
            FAIL() << "expected run admission allocation to fail";
        } catch (const std::bad_alloc &error) {
            fail_chip_run_allocation_after(-1);
            EXPECT_NE(dynamic_cast<const UnadmittedAllocationError *>(&error), nullptr);
        }
        EXPECT_TRUE(g_borrowed.empty());
        if (fail_after == fifo_allocation) {
            EXPECT_THROW(submit(lane, 101, 0, false, args), RunPreparationRefused);
        }
        ChipRun retry = submit(lane, fail_after == fifo_allocation ? 103 : 101, 0, true, args);
        EXPECT_TRUE(retry.launched());
        g_complete[0] = true;
        EXPECT_TRUE(retry.done());
        lane.close();
        worker.finalize();
    }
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

class CoreSwimlaneCaptureFailureTest : public testing::TestWithParam<int> {};

TEST_P(CoreSwimlaneCaptureFailureTest, ReleasesBuffersAndAllowsNextRun) {
    ChipWorker worker;
    prime_worker(worker);
    prime_caller_buffers(worker);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, device_args());
    g_finalize_rc = GetParam();
    EXPECT_THROW(first.wait_until(ChipRun::Deadline::max()), CoreSwimlaneCaptureFailed);
    EXPECT_FALSE(first.lane_poisoned());
    g_finalize_rc = 0;
    ChipRun second = submit(lane, 102, 0, true, device_args());
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{1, 0}, {1, 0}}));
    lane.close();
    worker.finalize();
}

INSTANTIATE_TEST_SUITE_P(
    OrdinaryWorker, CoreSwimlaneCaptureFailureTest,
    testing::Values(SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION, SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION)
);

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

TEST(ChipRunLaneCallerBuffersTest, ARefusedFixedDepthPlanAbortKeepsTheWaitingRunsBorrow) {
    for (bool has_abort : {true, false}) {
        SCOPED_TRACE(has_abort);
        ChipWorker worker;
        prime_worker(worker);
        prime_caller_buffers(worker);
        ASSERT_FALSE(worker.automatic_admission_);
        struct Abort {
            unsigned calls{0};
            unsigned waits{0};
            const void *owner{nullptr};
        } abort;
        worker.device_ctx_ = &abort;
        worker.prepare_run_fn_ = [](void *ctx, void *storage, int32_t id, const void *args, const CallConfig *config,
                                    const NativeRunDescriptor *descriptor) {
            if (descriptor->pipeline_slot == 1) {
                auto &observed = *static_cast<Abort *>(ctx);
                ++observed.waits;
                EXPECT_NE(descriptor->wait_owner, observed.owner);
                observed.owner = descriptor->wait_owner;
            }
            return prepare_run(ctx, storage, id, args, config, descriptor);
        };
        worker.abort_run_plan_fn_ = [](void *ctx, uint32_t slot, const void *owner) -> int {
            auto &observed = *static_cast<Abort *>(ctx);
            ++observed.calls;
            EXPECT_EQ(slot, 1u);
            EXPECT_NE(owner, nullptr);
            EXPECT_EQ(owner, observed.owner);
            return PTO_RUNTIME_ERR_INVALID_STATE;
        };
        if (!has_abort) worker.abort_run_plan_fn_ = nullptr;
        ChipRunLane lane(worker);
        ChipRun first = submit(lane, 101, 0, true, device_args());
        ASSERT_TRUE(first.launched());
        g_prepare_rc[1] = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
        ChipRun waiting = submit(lane, 102, 1, true, device_args());
        ASSERT_FALSE(waiting.launched());
        ASSERT_FALSE(waiting.done());
        EXPECT_THROW(waiting.abandon(), std::runtime_error);
        EXPECT_GE(abort.waits, 2u);
        EXPECT_EQ(abort.calls, has_abort ? 1u : 0u);
        EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 1}}));
        g_complete[0] = true;
        EXPECT_TRUE(first.done());
        EXPECT_EQ(g_released, (std::vector<std::pair<uint64_t, int>>{{2, 1}, {1, 0}}));
        EXPECT_THROW(lane.close(), std::runtime_error);
        worker.device_ctx_ = nullptr;
        worker.finalize();
    }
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
            prime_caller_buffers(worker, buffers);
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
        if (stale) {
            worker.runtime_bufs_[1] = ChipWorker::RuntimeStorage(64, alignof(std::max_align_t), nullptr);
            publish_released_preparation(worker.runtime_bufs_[1].data(), worker.device_ctx_);
        }
        worker.prepare_run_fn_ = [](void *, void *, int32_t, const void *, const CallConfig *,
                                    const NativeRunDescriptor *) {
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
static int test_domain_release_start_rc(CallerDeviceBuffers::DomainReleaseStartStatus status) {
    switch (status) {
    case CallerDeviceBuffers::DomainReleaseStartStatus::Reserved:
        return 0;
    case CallerDeviceBuffers::DomainReleaseStartStatus::Busy:
        return SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    case CallerDeviceBuffers::DomainReleaseStartStatus::InvalidState:
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    return PTO_RUNTIME_ERR_INVALID_STATE;
}

class ChipWorkerDomainOwnersTest : public ::testing::Test {
protected:
    CallerDeviceBuffers owners;
    ChipWorker worker;
    static constexpr uint64_t session = 7;
    void SetUp() override {
        g_domain_release_calls = g_domain_destroy_calls = g_domain_backend_rc = 0;
        prime_worker(worker);
        worker.device_ctx_ = &owners;
        worker.comm_alloc_domain_windows_fn_ = [](void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t,
                                                  uint32_t, uint64_t *ctx, uint64_t *base, size_t *size,
                                                  const CommWorkspaceConfig *) {
            *ctx = 0x8000;
            *base = 0xA000;
            *size = 4096;
            return g_domain_backend_rc;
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
            std::vector<CallerDeviceBuffers::Span> views;
            for (uint32_t i = 0; i < count; ++i)
                views.push_back({spans[i].addr, spans[i].bytes});
            return static_cast<CallerDeviceBuffers *>(ctx)->register_domain_owner(s, a, views.data(), views.size()) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_domain_owner_registered_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return static_cast<CallerDeviceBuffers *>(ctx)->has_domain_owner(s, a) ? 1 : 0;
        };
        worker.device_begin_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return test_domain_release_start_rc(static_cast<CallerDeviceBuffers *>(ctx)->start_domain_release(s, a));
        };
        worker.device_finish_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a, int outcome) {
            auto *owners = static_cast<CallerDeviceBuffers *>(ctx);
            const bool ok =
                outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED ?
                    owners->defer_domain_release(s, a) :
                    (outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED ? owners->finish_domain_release(s, a) :
                                                                   owners->mark_domain_release_unconfirmed(s, a));
            return ok ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s) {
            return test_domain_release_start_rc(
                static_cast<CallerDeviceBuffers *>(ctx)->start_domain_session_release(s)
            );
        };
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s, int outcome) {
            auto *owners = static_cast<CallerDeviceBuffers *>(ctx);
            const bool ok = outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED ?
                                owners->defer_domain_session_release(s) :
                                owners->finish_domain_session_release(s, outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED);
            return ok ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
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
        worker.global_domains_.clear();
        worker.device_ctx_ = nullptr;
        worker.initialized_ = false;
    }
    std::shared_ptr<ChipWorker::NativeRunEntry> launched_run(uint64_t run_id) {
        auto entry = std::make_shared<ChipWorker::NativeRunEntry>(worker, 0, 1, run_id);
        entry->storage = ChipWorker::RuntimeStorage(64, 64, nullptr);
        std::memcpy(entry->storage.data(), &kNativeRunContextMagic, sizeof(kNativeRunContextMagic));
        entry->phase = ChipWorker::NativeRunPhase::LAUNCHED;
        worker.native_runs_.insert(entry);
        return entry;
    }
    void enable_run_borrows() {
        worker.device_borrow_caller_buffers_ctx_fn_ = [](void *ctx, const CallerBufferSpan *spans, uint32_t count,
                                                         uint64_t identity) {
            std::vector<CallerDeviceBuffers::Span> views;
            for (uint32_t i = 0; i < count; ++i)
                views.push_back({spans[i].addr, spans[i].bytes});
            return static_cast<CallerDeviceBuffers *>(ctx)->borrow(identity, views.data(), views.size()) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_release_caller_buffers_ctx_fn_ = [](void *ctx, uint64_t identity, int keep) {
            static_cast<CallerDeviceBuffers *>(ctx)->release(identity, keep != 0);
        };
    }
    void prepare_global() {
        enable_run_borrows();
        worker.comm_global_domain_prepare_fn_ = [](uint64_t, uint32_t, uint32_t ranks, size_t, uint32_t profile,
                                                   CommGlobalDomainDescriptor *out, uint64_t *base) {
            out->profile = profile;
            out->rank_count = ranks;
            out->mapping_size = 4096;
            *base = 0x12000;
            return 0;
        };
        worker.comm_global_domain_import_fn_ = [](uint64_t, const CommGlobalDomainDescriptor *, size_t, uint64_t *ctx) {
            *ctx = 0x10000;
            return 0;
        };
        worker.comm_query_global_domain_allocation_fn_ = [](uint64_t, CommAllocationSpan *views, size_t capacity,
                                                            size_t *count) {
            *count = 3;
            if (capacity < 3) return -1;
            views[0] = {0x10000, sizeof(CommContext)};
            views[1] = {0x12000, 4096};
            views[2] = {0x2000, 4096};
            return 0;
        };
        worker.comm_global_domain_unmap_fn_ = [](uint64_t) {
            ++g_domain_release_calls;
            return g_domain_backend_rc;
        };
        worker.comm_global_domain_release_fn_ = [](uint64_t) {
            ++g_domain_destroy_calls;
            return g_domain_backend_rc;
        };
        worker.comm_global_domain_prepare(11, 0, 2, 4096, COMM_GLOBAL_DOMAIN_PROFILE_A3_FABRIC);
    }
    void import_global() {
        worker.comm_global_domain_import(11, std::vector<uint8_t>(2 * sizeof(CommGlobalDomainDescriptor)));
    }
    void allocate() { worker.comm_alloc_domain_windows(session, 11, {0}, 0, 4096, 0); }
    void allocate_host(bool retained, uint32_t workspace = 0, const std::vector<uint32_t> &ranks = {0, 1}) {
        worker.comm_alloc_host_domain_windows_fn_ = [](void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t,
                                                       uint32_t, const char *, uint64_t *ctx, uint64_t *base,
                                                       size_t *size, const CommWorkspaceConfig *, const uint64_t *) {
            *ctx = 0x10000;
            *base = 0x12000;
            *size = 4096;
            return 0;
        };
        worker.comm_query_domain_allocation_fn_ = [](CommHandle, uint64_t, CommAllocationSpan *spans, size_t capacity,
                                                     size_t *count) {
            *count = 3;
            if (spans == nullptr && capacity == 0) return 0;
            if (capacity < 3) return -1;
            spans[0] = {0x10000, sizeof(CommContext)};
            spans[1] = {0x12000, 4096};
            spans[2] = {0x2000, 4096};  // The only tensor in device_args() points into the peer window.
            return 0;
        };
        worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
            return COMM_DOMAIN_ADMISSION_STOPPED;
        };
        worker.comm_alloc_domain_windows(session, 12, ranks, 0, 4096, workspace, nullptr, "host", nullptr, retained);
    }
    void expect_serial_host_runs(size_t ranks = 2) {
        enable_run_borrows();
        ChipRunLane lane(worker);
        ChipRun first = submit(lane, 101, 0, true, host_args());
        ChipRun second = submit(lane, 102, 1, false, host_args());
        second.activate();
        EXPECT_FALSE(second.launched());
        g_complete[0] = true;
        EXPECT_TRUE(first.done());
        EXPECT_TRUE(second.launched());
        lane.close();
        EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 12, ranks, 0));
    }
    void grant() {
        const CallerDeviceBuffers::Span spans[] = {{0x8000, 128}, {0xA000, 4096}};
        ASSERT_TRUE(owners.register_domain_owner(session, 11, spans, 2));
    }
};

TEST_F(ChipWorkerDomainOwnersTest, CancellingGlobalSuccessorKeepsScalarContextAndBothWindowsAlive) {
    prepare_global();
    import_global();
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};
    args.add_scalar(uint64_t{0x10000});
    ChipRun first = submit(lane, 101, 0, true, args);
    ChipRun second = submit(lane, 102, 1, false, args);
    ASSERT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    int32_t cancel = 1;
    second.bind_peer_cancel(&cancel);
    second.activate();
    EXPECT_THROW(second.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_FALSE(second.launched());
    ASSERT_FALSE(first.done());
    for (auto base : {0x10000, 0x12000, 0x2000})
        EXPECT_TRUE(owners.borrowed(reinterpret_cast<void *>(base)));
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    lane.close();
    for (auto base : {0x10000, 0x12000, 0x2000})
        EXPECT_FALSE(owners.borrowed(reinterpret_cast<void *>(base)));
    worker.comm_global_domain_unmap(11);
    worker.comm_global_domain_release(11);
}

TEST_F(ChipWorkerDomainOwnersTest, GlobalUnmapRevokesBeforeDrainAndReservesThroughRelease) {
    prepare_global();
    import_global();
    const auto generation = worker.joined_comm_generation();
    ASSERT_NE(generation, 0u);
    const auto key = worker.global_domain_session();
    const CallerDeviceBuffers::Span peer{0x2000, 1};
    const CallerDeviceBuffers::Span local{0x12000, 1};
    ASSERT_TRUE(owners.borrow(23, &peer, 1));
    EXPECT_THROW(worker.comm_global_domain_unmap(11), CommTeardownDeferred);
    EXPECT_EQ(worker.joined_comm_generation(), 0u);
    EXPECT_THROW(owners.borrow(24, &local, 1), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    owners.release(23, false);
    worker.comm_global_domain_unmap(11);
    worker.comm_global_domain_unmap(11);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_TRUE(owners.has_domain_owner(key, 11));
    EXPECT_THROW(owners.borrow(25, &local, 1), std::runtime_error);
    EXPECT_THROW(import_global(), std::runtime_error);
    worker.comm_global_domain_release(11);
    EXPECT_FALSE(owners.has_domain_owner(key, 11));
    prepare_global();
    import_global();
    EXPECT_NE(worker.joined_comm_generation(), generation);
    worker.comm_global_domain_unmap(11);
    worker.comm_global_domain_release(11);
}

TEST_F(ChipWorkerDomainOwnersTest, GlobalPartialImportCannotJoinAndSupportsRollback) {
    prepare_global();
    worker.comm_query_global_domain_allocation_fn_ = [](uint64_t, CommAllocationSpan *, size_t, size_t *count) {
        *count = 2;
        return 0;
    };
    EXPECT_THROW(import_global(), std::runtime_error);
    EXPECT_EQ(worker.joined_comm_generation(), 0u);
    EXPECT_FALSE(owners.has_domain_owner(worker.global_domain_session(), 11));
    worker.comm_global_domain_unmap(11);
    worker.comm_global_domain_release(11);
    EXPECT_NE(worker.joined_comm_generation(), 0u);
}

TEST_F(ChipWorkerDomainOwnersTest, GlobalBackendWithoutAllocationEvidenceRetainsSerialLaunch) {
    prepare_global();
    worker.comm_query_global_domain_allocation_fn_ = nullptr;
    import_global();
    EXPECT_EQ(worker.joined_comm_generation(), 0u);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    second.activate();
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.comm_global_domain_unmap(11);
    worker.comm_global_domain_release(11);
}

TEST_F(ChipWorkerDomainOwnersTest, GlobalUnconfirmedUnmapCannotReplay) {
    prepare_global();
    import_global();
    g_domain_backend_rc = -1;
    EXPECT_THROW(worker.comm_global_domain_unmap(11), std::runtime_error);
    EXPECT_TRUE(worker.has_irrecoverable_comm_failure());
    EXPECT_EQ(worker.joined_comm_generation(), 0u);
    EXPECT_TRUE(owners.has_domain_owner(worker.global_domain_session(), 11));
    EXPECT_THROW(worker.comm_global_domain_unmap(11), std::runtime_error);
    EXPECT_THROW(worker.comm_global_domain_release(11), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_EQ(g_domain_destroy_calls, 0);
}

TEST_F(ChipWorkerDomainOwnersTest, GlobalUnconfirmedReleaseCannotReplay) {
    prepare_global();
    import_global();
    worker.comm_global_domain_unmap(11);
    g_domain_backend_rc = -1;
    EXPECT_THROW(worker.comm_global_domain_release(11), std::runtime_error);
    EXPECT_TRUE(worker.has_irrecoverable_comm_failure());
    EXPECT_TRUE(owners.has_domain_owner(worker.global_domain_session(), 11));
    EXPECT_THROW(worker.comm_global_domain_release(11), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, GlobalDomainJoinedRunsHoldAllMappingsUntilBothRetire) {
    prepare_global();
    EXPECT_EQ(worker.joined_comm_generation(), 0u);
    import_global();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, device_args());
    second.activate();
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_THROW(worker.comm_global_domain_unmap(11), std::runtime_error);
    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    EXPECT_THROW(worker.comm_global_domain_unmap(11), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    EXPECT_THROW(worker.comm_global_domain_release(11), std::runtime_error);
    worker.comm_global_domain_unmap(11);
    EXPECT_EQ(worker.joined_comm_generation(), 0u);
    worker.comm_global_domain_release(11);
    EXPECT_NE(worker.joined_comm_generation(), 0u);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_EQ(g_domain_destroy_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, JoinedRunsBorrowContextEvenWithoutDeviceTensorOperands) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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

TEST_F(ChipWorkerDomainOwnersTest, JoinedRunsHoldBothHostAndDeviceDomainsPassedAsScalars) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 2);
    allocate();
    allocate_host(true);
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};
    args.add_scalar(uint64_t{0x8000});
    args.add_scalar(uint64_t{0x10000});
    ChipRun first = submit(lane, 101, 0, true, args);
    ChipRun second = submit(lane, 102, 1, false, args);
    ASSERT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    second.activate();
    ASSERT_TRUE(second.launched());
    EXPECT_FALSE(g_complete[0]);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 12, 2, 0), CommTeardownDeferred);
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_THROW(worker.comm_release_domain_windows(session, 12, 2, 0), CommTeardownDeferred);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), CommTeardownDeferred);
    EXPECT_EQ(g_domain_release_calls, 0);
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 12, 2, 0));
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 2);
}

TEST_F(ChipWorkerDomainOwnersTest, HostReleaseAfterPreparationInvalidatesTheJoinedGeneration) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 2);
    allocate_host(true);
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    EXPECT_THROW(worker.comm_release_domain_windows(session, 12, 2, 0), CommTeardownDeferred);
    second.activate();
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    lane.close();
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 12, 2, 0));
}

TEST_F(ChipWorkerDomainOwnersTest, CancelledSuccessorLeavesThePredecessorsHostLoanIntact) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 2);
    allocate_host(true);
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, true, host_args());
    ChipRun second = submit(lane, 102, 1, false, host_args());
    int32_t cancel = 1;
    second.bind_peer_cancel(&cancel);
    second.activate();
    EXPECT_THROW(second.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(first.done());
    EXPECT_THROW(worker.comm_release_domain_windows(session, 12, 2, 0), CommTeardownDeferred);
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    lane.close();
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 12, 2, 0));
}

TEST_F(ChipWorkerDomainOwnersTest, TemporaryHostDomainKeepsSerialLaunch) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 2);
    allocate_host(false);
    expect_serial_host_runs();
}

TEST_F(ChipWorkerDomainOwnersTest, HostWorkspaceKeepsSerialLaunch) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 2);
    allocate_host(true, comm_workspace_bit(CommWorkspaceKind::URMA));
    expect_serial_host_runs();
}

TEST_F(ChipWorkerDomainOwnersTest, MissingHostPeerMappingKeepsSerialLaunch) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 3);
    allocate_host(true, 0, {0, 1, 2});
    expect_serial_host_runs(3);
}

TEST_F(ChipWorkerDomainOwnersTest, LatePredecessorErrorDoesNotReleaseAnUnrelatedJoinedConsumersLoan) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
    enable_run_borrows();
    g_domain_backend_rc = COMM_DOMAIN_WORKSPACE_UNSUPPORTED;
    EXPECT_THROW(worker.comm_alloc_domain_windows(session, 10, {0}, 0, 4096, 0), std::runtime_error);
    g_domain_backend_rc = 0;
    allocate();
    EXPECT_NE(worker.joined_comm_generation(), 0u);
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
}

TEST_F(ChipWorkerDomainOwnersTest, NewAllocationCannotJoinAnOlderResourceSnapshot) {
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, true, 1);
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

TEST_F(ChipWorkerDomainOwnersTest, PeerOnlyRunHoldsHostDomainUntilCompletion) {
    allocate_host(false);
    enable_run_borrows();
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0, true, device_args());
    ASSERT_TRUE(run.launched());
    ASSERT_FALSE(run.done());
    EXPECT_FALSE(owners.begin_domain_release(session, 12));
    EXPECT_THROW(worker.comm_release_domain_windows(session, 12, 2, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    g_complete[0] = true;
    ASSERT_TRUE(run.wait_until(ChipRun::Deadline::max()));
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 12, 2, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
    lane.close();
}

TEST_F(ChipWorkerDomainOwnersTest, LoanWithoutNativeTokenStillBlocksExplicitRelease) {
    grant();
    const CallerDeviceBuffers::Span span{0xA000, 1};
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
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false, 1);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 0);
    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, ImplicitMultiRankSessionCloseWithVoteDefersAndRetries) {
    grant();
    static int destroy_votes = 0;
    destroy_votes = 0;
    worker.comm_defer_destroy_vote_fn_ = [](void *) -> int {
        ++destroy_votes;
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false, 2);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_destroy(session), CommTeardownDeferred);
    EXPECT_EQ(destroy_votes, 1);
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
    const CallerDeviceBuffers::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
}

TEST_F(ChipWorkerDomainOwnersTest, FailedBackendCloseQuarantinesViews) {
    grant();
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false);
    g_domain_backend_rc = -77;
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    EXPECT_TRUE(worker.comm_sessions_.empty());
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, UnenrolledLegacyDomainKeepsItsOriginalReleasePath) {
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, ActiveNativeRunWithoutTensorBorrowKeepsDomainDeferred) {
    grant();
    worker.native_runs_.insert(std::make_shared<ChipWorker::NativeRunEntry>(worker, 0, 1, 23));
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), CommTeardownDeferred);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));

    worker.native_runs_.clear();
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, ReleaseRefusalAllowsInitializationAbort) {
    grant();
    worker.comm_abort_domain_windows_fn_ = worker.comm_release_domain_windows_fn_;
    g_domain_backend_rc = COMM_INITIALIZATION_ABORT_REQUIRED;
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));

    g_domain_backend_rc = 0;
    EXPECT_NO_THROW(worker.comm_abort_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 2);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, FailedDeferralVoteQuarantinesWorkerAndDomain) {
    grant();
    worker.terminal_reclamation_fenced_ = true;
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) {
        return -77;
    };
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));
    EXPECT_EQ(g_domain_release_calls, 0);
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
    const CallerDeviceBuffers::Span spans[] = {{0x8000, 128}, {0xA000, 4096}};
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

TEST_F(ChipWorkerDomainOwnersTest, DeferredBackendReleaseKeepsRevokedViewsAndRetrySucceeds) {
    grant();
    g_domain_backend_rc = COMM_DOMAIN_ADMISSION_STOPPED;
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), CommTeardownDeferred);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));
    const CallerDeviceBuffers::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);

    g_domain_backend_rc = 0;
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 2);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, DeferredBackendSessionCloseKeepsSessionAndStreamIntactForRetry) {
    grant();
    int stream_marker = 0;
    worker.create_comm_session(reinterpret_cast<void *>(session), &stream_marker, false);
    g_domain_backend_rc = COMM_DOMAIN_ADMISSION_STOPPED;
    EXPECT_THROW(worker.comm_destroy(session), CommTeardownDeferred);
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(worker.comm_sessions_.front().handle), session);
    EXPECT_EQ(worker.comm_sessions_.front().stream, &stream_marker);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));

    g_domain_backend_rc = 0;
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 2);
    EXPECT_TRUE(worker.comm_sessions_.empty());
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, ActiveBorrowParticipatesInCollectiveDeferralVoteBeforeThrowing) {
    grant();
    int stream_marker = 0;
    worker.create_comm_session(reinterpret_cast<void *>(session), &stream_marker, false);
    static int release_votes = 0;
    static int destroy_votes = 0;
    release_votes = 0;
    destroy_votes = 0;
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ++release_votes;
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };
    worker.comm_defer_destroy_vote_fn_ = [](void *) -> int {
        ++destroy_votes;
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };

    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), CommTeardownDeferred);
    EXPECT_EQ(release_votes, 1);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);

    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);

    const CallerDeviceBuffers::Span span2{0xB000, 1};
    const CallerDeviceBuffers::Span views2[] = {{0xB000, 128}};
    ASSERT_TRUE(owners.register_domain_owner(session, 12, views2, 1));
    ASSERT_TRUE(owners.borrow(24, &span2, 1));
    EXPECT_THROW(worker.comm_destroy(session), CommTeardownDeferred);
    EXPECT_EQ(destroy_votes, 1);
    EXPECT_EQ(g_domain_destroy_calls, 0);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);

    owners.release(24, false);
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 12));
}

TEST_F(ChipWorkerDomainOwnersTest, BeginRefusalWithoutDeferralVotePublishesCleanupFailure) {
    grant();
    static int published_failures = 0;
    published_failures = 0;
    worker.comm_notify_cleanup_failed_fn_ = [](void *) {
        ++published_failures;
    };
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 2, 0), std::runtime_error);
    EXPECT_EQ(published_failures, 1);
    EXPECT_FALSE(worker.communication_cleanup_confirmed());
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    owners.release(23, false);
}

TEST_F(ChipWorkerDomainOwnersTest, LocalInitializationAbortCanRetryWithoutPublishingCollectiveFailure) {
    grant();
    static int published_failures = 0;
    published_failures = 0;
    worker.comm_notify_cleanup_failed_fn_ = [](void *) {
        ++published_failures;
    };
    worker.comm_abort_domain_windows_fn_ = worker.comm_release_domain_windows_fn_;
    worker.terminal_reclamation_fenced_ = true;
    EXPECT_THROW(worker.comm_abort_domain_windows(session, 11, 1, 0), std::runtime_error);
    worker.terminal_reclamation_fenced_ = false;

    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_abort_domain_windows(session, 11, 1, 0), CommTeardownDeferred);
    EXPECT_EQ(published_failures, 0);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_TRUE(worker.communication_cleanup_confirmed());

    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_abort_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, QuarantinedOwnerFailsTerminallyInsteadOfDeferring) {
    grant();
    static int published_failures = 0;
    published_failures = 0;
    worker.comm_notify_cleanup_failed_fn_ = [](void *) {
        ++published_failures;
    };
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ADD_FAILURE() << "quarantined owner must not enter deferral vote";
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    owners.release(23, true);
    try {
        worker.comm_release_domain_windows(session, 11, 1, 0);
        FAIL() << "expected terminal release failure";
    } catch (const CommTeardownDeferred &) {
        FAIL() << "quarantined owner must not throw CommTeardownDeferred";
    } catch (const std::runtime_error &) {}
    EXPECT_EQ(published_failures, 1);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.has_irrecoverable_comm_failure());
}

TEST_F(ChipWorkerDomainOwnersTest, ReleasingOwnerConcurrentEntryFailsWithoutRetryDeferral) {
    grant();
    ASSERT_TRUE(owners.begin_domain_release(session, 11));
    EXPECT_EQ(owners.start_domain_release(session, 11), CallerDeviceBuffers::DomainReleaseStartStatus::InvalidState);
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ADD_FAILURE() << "concurrent RELEASING state must not enter deferral vote";
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };
    try {
        worker.comm_release_domain_windows(session, 11, 1, 0);
        FAIL() << "expected invalid state failure";
    } catch (const CommTeardownDeferred &) {
        FAIL() << "RELEASING owner must not throw CommTeardownDeferred";
    } catch (const std::runtime_error &) {}
    ASSERT_TRUE(owners.finish_domain_release(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, DirectRunRetainedAfterUrmaDrainFailureIsIrrecoverable) {
    grant();
    worker.device_ctx_ = &owners;
    worker.wait_run_fn_ = [](void *, void *) -> int {
        return SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED;
    };
    worker.finalize_run_fn_ = [](void *, void *, char *, size_t) -> int {
        return SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED;
    };
    const auto entry = launched_run(404);

    const auto outcome = worker.finalize_native_run_entry(entry, ChipWorker::FinalizeMode::Caller);
    EXPECT_EQ(outcome.fault, ChipWorker::FinalizeFault::Failed);
    EXPECT_EQ(outcome.result.code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_TRUE(worker.has_irrecoverable_comm_failure());
    EXPECT_FALSE(worker.has_retryable_comm_deferral());
}

TEST_F(ChipWorkerDomainOwnersTest, DirectRunRetainedWithSdkFirstErrorBlocksDomainDeferralVote) {
    grant();
    static int published_failures = 0;
    published_failures = 0;
    worker.device_ctx_ = &owners;
    worker.comm_notify_cleanup_failed_fn_ = [](void *) {
        ++published_failures;
    };
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ADD_FAILURE() << "retained run with failed reclamation must not enter deferral vote";
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };
    worker.wait_run_fn_ = [](void *, void *) -> int {
        return -4371;
    };
    worker.finalize_run_fn_ = [](void *, void *storage, char *, size_t) -> int {
        std::memcpy(storage, &kNativeRunContextRetainedMagic, sizeof(kNativeRunContextRetainedMagic));
        return -4371;
    };
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    const auto entry = launched_run(405);

    const auto outcome = worker.finalize_native_run_entry(entry, ChipWorker::FinalizeMode::Caller);
    EXPECT_EQ(outcome.fault, ChipWorker::FinalizeFault::Failed);
    EXPECT_EQ(outcome.result.code, -4371);
    EXPECT_EQ(worker.native_runs_.count(entry), 1u);
    EXPECT_TRUE(worker.has_irrecoverable_comm_failure());
    EXPECT_FALSE(worker.has_retryable_comm_deferral());

    try {
        worker.comm_release_domain_windows(session, 11, 1, 0);
        FAIL() << "expected terminal release failure";
    } catch (const CommTeardownDeferred &) {
        FAIL() << "retained failed-drain run must not throw CommTeardownDeferred";
    } catch (const std::runtime_error &) {}
    EXPECT_EQ(published_failures, 1);
    owners.release(23, false);
}

TEST_F(ChipWorkerDomainOwnersTest, DeviceCodeMatchingUrmaControlDoesNotIsolateAnIntactRun) {
    grant();
    worker.device_ctx_ = &owners;
    worker.wait_run_fn_ = [](void *, void *) {
        return 507018;
    };
    worker.finalize_with_origin_fn_ = [](void *, void *, char *, size_t) {
        return SimplerFinalizeResult{SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED, 1, 0};
    };
    const auto entry = launched_run(407);
    const auto outcome = worker.finalize_native_run_entry(entry, ChipWorker::FinalizeMode::Caller);
    EXPECT_EQ(outcome.result.code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_TRUE(outcome.result.device_failure);
    EXPECT_FALSE(outcome.context_destroyed);
    EXPECT_FALSE(worker.has_irrecoverable_comm_failure());
    EXPECT_TRUE(worker.has_retryable_comm_deferral());

    worker.wait_run_fn_ = [](void *, void *) {
        ADD_FAILURE() << "retry must reuse the observed wait";
        return 0;
    };
    worker.finalize_with_origin_fn_ = [](void *, void *storage, char *, size_t) {
        std::memset(storage, 0, sizeof(kNativeRunContextMagic));
        return SimplerFinalizeResult{SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED, 1, 0};
    };
    const auto retry = worker.finalize_native_run_entry(entry, ChipWorker::FinalizeMode::Caller);
    EXPECT_EQ(retry.result.code, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    EXPECT_TRUE(retry.result.device_failure);
    EXPECT_TRUE(retry.context_destroyed);
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_FALSE(worker.has_retryable_comm_deferral());
    EXPECT_FALSE(worker.has_irrecoverable_comm_failure());
}

TEST_F(ChipWorkerDomainOwnersTest, DirectRunContextRefusalRemainsRetryable) {
    grant();
    worker.device_ctx_ = &owners;
    static int attempt = 0;
    attempt = 0;
    worker.wait_run_fn_ = [](void *, void *) -> int {
        return 0;
    };
    worker.finalize_run_fn_ = [](void *, void *storage, char *, size_t) -> int {
        if (attempt++ == 0) return PTO_RUNTIME_ERR_INVALID_STATE;
        std::memset(storage, 0, sizeof(kNativeRunContextMagic));
        return 0;
    };
    const auto entry = launched_run(406);

    const auto first = worker.finalize_native_run_entry(entry, ChipWorker::FinalizeMode::Caller);
    EXPECT_EQ(first.fault, ChipWorker::FinalizeFault::Failed);
    EXPECT_EQ(first.result.code, PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(worker.has_irrecoverable_comm_failure());
    EXPECT_TRUE(worker.has_retryable_comm_deferral());

    const auto second = worker.finalize_native_run_entry(entry, ChipWorker::FinalizeMode::Caller);
    EXPECT_EQ(second.fault, ChipWorker::FinalizeFault::None);
    EXPECT_EQ(second.result.code, 0);
    EXPECT_TRUE(second.context_destroyed);
    EXPECT_EQ(worker.native_runs_.count(entry), 0u);
    EXPECT_FALSE(worker.has_irrecoverable_comm_failure());
}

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
int release_gate(void *, void *runtime, uint32_t decision) {
    const auto slot = slot_of(runtime);
    auto &current = g_gate_decisions.at(slot);
    if (current != 0 && current != decision) return PTO_RUNTIME_ERR_INVALID_STATE;
    current = decision;
    g_events.push_back((decision == 1 ? "go" : "cancel") + std::to_string(slot));
    return 0;
}
int finalize_gate(void *ctx, void *runtime, char *detail, size_t capacity) {
    const auto slot = slot_of(runtime);
    const auto gate = g_gate_decisions.find(slot);
    if (gate == g_gate_decisions.end()) return finalize_run(ctx, runtime, detail, capacity);
    if (gate->second == 0) release_gate(ctx, runtime, 2);
    g_events.push_back("drain" + std::to_string(slot));
    if (gate->second == 0) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (gate->second == 2) return g_gate_cancel_result;
    return 0;
}
void prime_gate(ChipWorker &worker, uint32_t granted_sets = 2) {
    prime_worker(worker, granted_sets);
    g_gate_decisions.clear();
    g_gate_claims.clear();
    g_gate_enqueue_rc = 0;
    g_gate_cancel_result = SIMPLER_NATIVE_RUN_CANCELLED;
    worker.supports_execution_gate_fn_ = supports_successor;
    worker.enqueue_run_held_fn_ = enqueue_held;
    worker.release_execution_gate_fn_ = release_gate;
    worker.finalize_run_fn_ = finalize_gate;
}

TEST(ChipRunLaneGate, DirectStagingRequiresExplicitActivationAndNeverUsesMailboxGrants) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = lane.submit(1, host_args(), CallConfig{});
    auto second = lane.submit(
        1, host_args(), CallConfig{}, nullptr, 0, nullptr, nullptr, ChipRunOwner::Lane, nullptr, /*defer_launch=*/true
    );
    ASSERT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_FALSE(second.enqueue_held());
    EXPECT_TRUE(g_gate_claims.empty());
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    EXPECT_FALSE(second.launched());
    second.activate();
    ASSERT_TRUE(second.launched());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "launch1"), 1);
    lane.close();
}

TEST(ChipRunLaneGate, LateDispatchCannotInterposeBeforeAHeldHeadOrSuccessor) {
    ChipWorker worker;
    prime_gate(worker, 3);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 103, 1, false, host_args());
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    EXPECT_THROW(submit(lane, 102, 2, false, host_args()), RunPreparationRefused);
    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    EXPECT_THROW(submit(lane, 102, 2, false, host_args()), RunPreparationRefused);
    second.abandon();
    EXPECT_FALSE(second.enqueue_held());
    EXPECT_EQ(g_gate_decisions.at(1), 2u);
    lane.close();
}

TEST(ChipRunLaneGate, ActivationCannotReleaseGoBeforeExecutionFront) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.prepare_front();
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
    second.prepare_front();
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
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    g_gate_cancel_result = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_THROW(second.abandon(), std::runtime_error);
    EXPECT_TRUE(second.lane_poisoned());
    EXPECT_THROW(submit(lane, 103, 1, false, host_args()), std::runtime_error);
    EXPECT_THROW(lane.close(), std::runtime_error);
}

TEST(ChipRunLaneGate, UnsupportedEnqueuePreservesOrdinaryPreparedRun) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.prepare_front();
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
    second.prepare_front();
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
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    second.abandon();
    lane.close();
}

TEST(ChipRunLaneGate, PendingIntermediateCannotBeSkippedToAcquireExecutionClaim) {
    ChipWorker worker;
    prime_gate(worker, 3);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto intermediate = submit(lane, 102, 1, false, host_args());
    auto successor = submit(lane, 103, 2, false, host_args());
    successor.prepare_front();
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
        second.prepare_front();
        EXPECT_EQ(second.enqueue_held(), !other_diagnostic);
        EXPECT_FALSE(second.launched());
        second.abandon();
        lane.close();
    }
}

TEST(ChipRunLaneGate, UnsupportedGateSkipsHeldBackendAndLaunchesAfterPredecessor) {
    ChipWorker worker;
    prime_gate(worker);
    worker.supports_execution_gate_fn_ = nullptr;
    g_gate_enqueue_rc = PTO_RUNTIME_ERR_UNSUPPORTED;
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.prepare_front();
    EXPECT_FALSE(second.enqueue_held());
    EXPECT_FALSE(second.enqueue_held());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "held1"), 0);
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    second.activate();
    (void)second.done();
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "launch1"), 1);
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
}

TEST(ChipRunLaneGate, HeldCapacityRefusalDoesNotResubmitWithoutNewCredit) {
    ChipWorker worker;
    prime_gate(worker);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    second.prepare_front();
    g_gate_enqueue_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    EXPECT_FALSE(second.enqueue_held());
    const auto attempts = std::count(g_events.begin(), g_events.end(), "held1");
    EXPECT_FALSE(second.enqueue_held());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "held1"), attempts);
    second.abandon();
    lane.close();
}

TEST(ChipRunLaneGate, DiagnosticCapacityCountsGatesUntilRetirement) {
    ChipWorker worker;
    prime_gate(worker, 4);
    worker.retained_epoch_limit_granted_ = 2;
    ChipRunLane lane(worker);
    CallConfig cfg;
    cfg.enable_chip_swimlane = 1;
    std::strcpy(cfg.output_prefix, "gate-lane-swimlane");
    auto first = submit(lane, 101, 0, true, host_args(), cfg);
    auto second = submit(lane, 102, 1, false, host_args(), cfg);
    auto third = submit(lane, 103, 2, false, host_args(), cfg);
    auto fourth = submit(lane, 104, 3, false, host_args(), cfg);
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    third.prepare_front();
    ASSERT_EQ(third.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_FALSE(third.enqueue_held());
    EXPECT_EQ(g_gate_claims.size(), 1u);

    g_complete[0] = true;
    ASSERT_TRUE(first.done());
    ASSERT_TRUE(third.enqueue_held());
    fourth.prepare_front();
    ASSERT_EQ(fourth.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_FALSE(fourth.enqueue_held());
    second.activate();
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(fourth.enqueue_held());
    EXPECT_EQ(g_gate_claims.size(), 2u);

    third.abandon();
    EXPECT_EQ(g_gate_decisions.at(2), 2u);
    ASSERT_TRUE(fourth.enqueue_held());
    EXPECT_LT(
        std::find(g_events.begin(), g_events.end(), "drain2"), std::find(g_events.begin(), g_events.end(), "held3")
    );
    EXPECT_EQ(g_gate_claims, (std::vector<std::pair<uint32_t, uint32_t>>{{1, 0}, {2, 1}, {3, 1}}));
    fourth.abandon();
    lane.close();
}

TEST(ChipRunLaneGate, SingleGrantAllowsHeldFrontAndRejectsSecondLeaseUntilRetirement) {
    ChipWorker worker;
    prime_gate(worker, 1);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, false, host_args());
    first.prepare_front();
    ASSERT_TRUE(first.enqueue_held());
    EXPECT_THROW(submit(lane, 102, 0, false, host_args()), RunPreparationRefused);
    EXPECT_FALSE(first.launched());
    first.activate();
    ASSERT_TRUE(first.launched());
    ASSERT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    auto next = submit(lane, 103, 0, false, host_args());
    next.prepare_front();
    ASSERT_TRUE(next.enqueue_held());
    next.abandon();
    EXPECT_EQ(g_gate_decisions.at(0), 2u);
    lane.close();
}

TEST(ChipRunLaneGate, ThreeHeldSuccessorsUseGrantedSlotsAndGoOnlyAtExecutionFront) {
    ChipWorker worker;
    prime_gate(worker, 4);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    auto third = submit(lane, 103, 2, false, host_args());
    auto fourth = submit(lane, 104, 3, false, host_args());
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    EXPECT_EQ(third.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    third.prepare_front();
    ASSERT_TRUE(third.enqueue_held());
    EXPECT_EQ(fourth.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    fourth.prepare_front();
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
    prime_gate(worker, 3);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    auto third = submit(lane, 103, 2, false, host_args());
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    third.prepare_front();
    ASSERT_TRUE(third.enqueue_held());
    EXPECT_THROW(submit(lane, 104, 1, false, host_args()), RunPreparationRefused);
    EXPECT_EQ(g_gate_claims.size(), 2u);
    third.abandon();
    EXPECT_FALSE(g_complete[0]);
    EXPECT_EQ(g_gate_decisions.at(1), 0u);
    second.abandon();
    auto later = submit(lane, 105, 1, false, host_args());
    later.prepare_front();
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
    prime_gate(worker, 3);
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
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    third.prepare_front();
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
    prime_gate(worker, 3);
    ChipRunLane lane(worker);
    auto first = submit(lane, 101, 0, true, host_args());
    auto second = submit(lane, 102, 1, false, host_args());
    auto third = submit(lane, 103, 2, false, host_args());
    second.prepare_front();
    ASSERT_TRUE(second.enqueue_held());
    third.prepare_front();
    ASSERT_TRUE(third.enqueue_held());
    g_wait_rc = -992;
    EXPECT_THROW(first.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_EQ(g_gate_decisions.at(1), 2u);
    EXPECT_EQ(g_gate_decisions.at(2), 2u);
    EXPECT_FALSE(second.launched());
    EXPECT_FALSE(third.launched());
}

}  // namespace
