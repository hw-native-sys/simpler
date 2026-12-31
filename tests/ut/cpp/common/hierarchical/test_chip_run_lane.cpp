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

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <pthread.h>
#include <cerrno>
#include <csignal>
#include <functional>
#include <future>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "call_config.h"
#include "run_resource_arena.h"
#include "runtime_c_api.h"
#include "task_args.h"
#include "call_argument_snapshot.h"
#include "types.h"

#define private public
#include "chip_worker.h"
#include "chip_run_lane.h"
#include "queued_submission.h"
#include "native_submission_state.h"
#undef private

#include <gtest/gtest.h>

#if defined(__linux__) && defined(__GLIBCXX__)
namespace {
thread_local bool observe_resource_wait = false;
std::mutex resource_wait_entry_mu;
std::condition_variable resource_wait_entry_changed;
bool resource_wait_entered = false;
std::atomic<int> resource_wait_return{-1};
std::atomic<pthread_cond_t *> resource_wait_condition{nullptr};
std::atomic<size_t> resource_notifications{0};
template <typename Wait>
int observe_resource_wait_call(pthread_cond_t *condition, Wait wait) {
    if (!observe_resource_wait) return wait();
    resource_wait_condition.store(condition, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(resource_wait_entry_mu);
        resource_wait_entered = true;
    }
    resource_wait_entry_changed.notify_all();
    const int rc = wait();
    resource_wait_return.store(rc, std::memory_order_release);
    return rc;
}
}  // namespace

extern "C" void __real__ZNSt18condition_variable10notify_allEv(std::condition_variable *);
extern "C" void __wrap__ZNSt18condition_variable10notify_allEv(std::condition_variable *condition) {
    if (condition->native_handle() == resource_wait_condition.load(std::memory_order_acquire))
        resource_notifications.fetch_add(1, std::memory_order_release);
    __real__ZNSt18condition_variable10notify_allEv(condition);
}
extern "C" int __real_pthread_cond_wait(pthread_cond_t *, pthread_mutex_t *);
extern "C" int __wrap_pthread_cond_wait(pthread_cond_t *condition, pthread_mutex_t *mutex) {
    return observe_resource_wait_call(condition, [&] {
        return __real_pthread_cond_wait(condition, mutex);
    });
}
extern "C" int __real_pthread_cond_timedwait(pthread_cond_t *, pthread_mutex_t *, const timespec *);
extern "C" int
__wrap_pthread_cond_timedwait(pthread_cond_t *condition, pthread_mutex_t *mutex, const timespec *deadline) {
    return observe_resource_wait_call(condition, [&] {
        return __real_pthread_cond_timedwait(condition, mutex, deadline);
    });
}
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 30)
extern "C" int __real_pthread_cond_clockwait(pthread_cond_t *, pthread_mutex_t *, clockid_t, const timespec *);
extern "C" int __wrap_pthread_cond_clockwait(
    pthread_cond_t *condition, pthread_mutex_t *mutex, clockid_t clock, const timespec *deadline
) {
    return observe_resource_wait_call(condition, [&] {
        return __real_pthread_cond_clockwait(condition, mutex, clock, deadline);
    });
}
#endif
#endif
#endif

namespace {

std::unordered_map<void *, uint32_t> g_slots;
std::vector<bool> g_complete;
std::vector<int> g_prepare_rc;
bool g_prepare_release_proven{true};
std::vector<int> g_launch_rc;
std::vector<int> g_poll_rc;
std::vector<int> g_wait_rc;
std::vector<int> g_finalize_rc;
std::vector<bool> g_finalize_no_submission;
std::vector<size_t> g_prepare_count;
std::vector<std::array<int32_t, 2>> g_host_controls;
std::vector<uint64_t> g_control_scalars;
std::multiset<uint64_t> g_span_borrows;
std::unordered_set<void *> g_caller_owned_loans;
std::vector<bool> g_reject_first_prepare;
size_t g_poll_count{0};
size_t g_completion_wait_count{0};
std::vector<uint32_t> g_observation_slots;
int g_observation_rc{0};
int g_completion_wait_rc{0};
std::vector<uint32_t> g_polled_slots;
std::vector<uint32_t> g_completion_waited_slots;
// When nonzero, the poll stub completes the run after this many polls. Only
// UnboundedWaitBlocksInsteadOfPolling sets it, so that a regression there fails
// on the poll count instead of looping forever.
size_t g_poll_completes_after{0};
bool g_supports_successor{true};
int g_context_rc{0};
size_t g_context_checks{0};
std::mutex g_wait_mu;
std::condition_variable g_wait_cv;
bool g_wait_entered{false};
bool g_release_wait{true};
std::vector<std::string> g_events;

uint32_t slot_of(void *runtime) { return g_slots.at(runtime); }

int prepare_run(
    void *ctx, void *runtime, int32_t, const void *arguments, const CallConfig *, const NativeRunDescriptor *descriptor
) {
    g_slots[runtime] = descriptor->pipeline_slot;
    g_complete[descriptor->pipeline_slot] = false;
    g_events.push_back("prepare" + std::to_string(descriptor->pipeline_slot));
    ++g_prepare_count[descriptor->pipeline_slot];
    const auto &args = *static_cast<const ChipStorageTaskArgs *>(arguments);
    if (args.tensor_count() != 0 && args.tensor(0).address_space == AddressSpace::HOST) {
        const auto &tensor = args.tensor(0);
        const auto *data = tensor.data_as<int32_t>();
        g_host_controls[descriptor->pipeline_slot] = {
            data[tensor.start_offset], data[tensor.start_offset + tensor.strides[0]]
        };
        g_control_scalars[descriptor->pipeline_slot] = args.scalar(0);
    }
    if (g_reject_first_prepare[descriptor->pipeline_slot] && g_prepare_count[descriptor->pipeline_slot] == 1) {
        return PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE;
    }
    if (g_prepare_rc[descriptor->pipeline_slot] != 0 && g_prepare_release_proven) {
        publish_released_preparation(runtime, ctx);
    }
    return g_prepare_rc[descriptor->pipeline_slot];
}

int launch_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("launch" + std::to_string(slot));
    return g_launch_rc[slot];
}

int poll_run(void *, void *runtime) {
    ++g_poll_count;
    const uint32_t slot = slot_of(runtime);
    g_polled_slots.push_back(slot);
    if (g_poll_rc[slot] != 0) return g_poll_rc[slot];
    if (g_poll_completes_after != 0 && g_poll_count >= g_poll_completes_after) g_complete[slot] = true;
    return g_complete[slot] ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
}

int wait_run(void *, void *runtime) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("wait" + std::to_string(slot));
    {
        std::unique_lock<std::mutex> lk(g_wait_mu);
        g_wait_entered = true;
        g_wait_cv.notify_all();
        g_wait_cv.wait(lk, [] {
            return g_release_wait;
        });
    }
    g_complete[slot] = true;
    return g_wait_rc[slot];
}

int wait_run_completion(void *, void *runtime) {
    ++g_completion_wait_count;
    g_completion_waited_slots.push_back(slot_of(runtime));
    std::unique_lock<std::mutex> lk(g_wait_mu);
    g_wait_entered = true;
    g_wait_cv.notify_all();
    g_wait_cv.wait(lk, [] {
        return g_release_wait;
    });
    if (g_completion_wait_rc != 0) return g_completion_wait_rc;
    g_complete[slot_of(runtime)] = true;
    return 0;
}

int finalize_run(void *ctx, void *runtime, char *, size_t) {
    const uint32_t slot = slot_of(runtime);
    g_events.push_back("finalize" + std::to_string(slot));
    if (g_finalize_no_submission[slot] && g_finalize_rc[slot] == 0) {
        publish_released_preparation(runtime, ctx);
    }
    if (g_finalize_rc[slot] == 0) g_caller_owned_loans.erase(runtime);
    return g_finalize_rc[slot];
}

int finalize_with_transient_failure(void *ctx, void *storage, char *detail, size_t capacity) {
    const int rc = finalize_run(ctx, storage, detail, capacity);
    const uint64_t tag = rc ? kNativeRunContextMagic : 0;
    std::memcpy(storage, &tag, sizeof(tag));
    g_finalize_rc[slot_of(storage)] = 0;
    return rc;
}

int supports_successor(void *) { return g_supports_successor ? 1 : 0; }

int validate_context(void *) {
    ++g_context_checks;
    return g_context_rc;
}

void prime_worker(ChipWorker &worker, size_t depth = 2) {
    g_slots.clear();
    g_complete.assign(depth, {});
    g_prepare_rc.assign(depth, {});
    g_prepare_release_proven = true;
    g_launch_rc.assign(depth, {});
    g_poll_rc.assign(depth, {});
    g_wait_rc.assign(depth, {});
    g_finalize_rc.assign(depth, {});
    g_finalize_no_submission.assign(depth, {});
    g_prepare_count.assign(depth, {});
    g_host_controls.assign(depth, {});
    g_control_scalars.assign(depth, {});
    g_span_borrows.clear();
    g_caller_owned_loans.clear();
    g_reject_first_prepare.assign(depth, {});
    g_poll_count = 0;
    g_completion_wait_count = 0;
    g_observation_slots.clear();
    g_observation_rc = 0;
    g_completion_wait_rc = 0;
    g_polled_slots.clear();
    g_completion_waited_slots.clear();
    g_poll_completes_after = 0;
    g_supports_successor = true;
    g_context_rc = 0;
    g_context_checks = 0;
    {
        std::lock_guard<std::mutex> lk(g_wait_mu);
        g_wait_entered = false;
        g_release_wait = true;
    }
    g_events.clear();
    worker.initialized_ = true;
    worker.pipeline_contract_ = {0, static_cast<uint32_t>(depth), {}};
    // One generation per granted set, as `init` sizes it: an unsized filter has no entry for
    // slot 0, and `is_admissible` refuses a lease outside it, so every preparation would be
    // refused as stale before reaching the stubs below.
    worker.pipeline_generations_.resize(depth);
    worker.configure_runtime_storage(worker.pipeline_contract_.pipeline_depth, 64, alignof(std::max_align_t));
    worker.prepare_run_fn_ = prepare_run;
    worker.prepare_caller_run_fn_ = prepare_run;
    worker.launch_run_fn_ = launch_run;
    worker.poll_run_fn_ = poll_run;
    worker.wait_run_fn_ = wait_run;
    worker.wait_run_completion_fn_ = wait_run_completion;
    worker.progress_run_observation_fn_ = [](void *, void *runtime, int *complete) {
        const uint32_t slot = slot_of(runtime);
        g_observation_slots.push_back(slot);
        *complete = g_complete[slot];
        return g_observation_rc;
    };
    worker.finalize_run_fn_ = finalize_run;
    worker.supports_concurrent_native_prepare_fn_ = supports_successor;
    worker.supports_joined_native_launch_fn_ = [](void *) {
        return 0;
    };
}

void prime_capture_worker(ChipWorker &worker, size_t depth = 2) {
    prime_worker(worker, depth);
    worker.execution_environment_ = ChipWorker::ExecutionEnvironment{static_cast<uint64_t>(getpid()), 1, 1, 0, true};
    worker.validate_caller_stream_fn_ = [](void *, void *) {
        return 0;
    };
    worker.launch_run_on_stream_fn_ = [](void *, void *runtime, void *, void *) {
        g_events.push_back("stream_launch" + std::to_string(slot_of(runtime)));
        return g_launch_rc[slot_of(runtime)];
    };
    worker.submit_run_on_stream_fn_ = [](void *, void *runtime, void *) {
        const uint32_t slot = slot_of(runtime);
        g_events.push_back("stream_launch" + std::to_string(slot));
        const auto loan = g_span_borrows.find(static_cast<uint64_t>(slot) + 1);
        if (g_launch_rc[slot] == 0 && loan != g_span_borrows.end()) {
            g_caller_owned_loans.emplace(runtime);
            g_span_borrows.erase(loan);
        }
        return g_launch_rc[slot];
    };
    worker.device_borrow_caller_buffers_ctx_fn_ = [](void *, const CallerBufferSpan *, uint32_t, uint64_t identity) {
        g_span_borrows.insert(identity);
        return 0;
    };
    worker.device_release_caller_buffers_ctx_fn_ = [](void *, uint64_t identity, int keep) {
        if (!keep) {
            const auto loan = g_span_borrows.find(identity);
            if (loan != g_span_borrows.end()) g_span_borrows.erase(loan);
        }
    };
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
}

ChipStorageTaskArgs device_args() {
    ChipStorageTaskArgs args{};
    ChipTensor device{};
    device.buffer.addr = 0x5000;
    device.buffer.size = 16;
    device.shapes[0] = 4;
    device.strides[0] = 1;
    device.ndims = 1;
    device.dtype = DataType::INT32;
    device.address_space = AddressSpace::DEVICE;
    device.transfer = TensorTransfer::NONE;
    args.add_tensor(device);
    return args;
}

template <typename Finish>
void expect_last_use_notification(ChipRun &run, Finish finish, const char *failure = nullptr) {
#if defined(__linux__) && defined(__GLIBCXX__)
    {
        std::lock_guard<std::mutex> lock(resource_wait_entry_mu);
        resource_wait_entered = false;
    }
    resource_wait_return.store(-1, std::memory_order_release);
    resource_wait_condition.store(nullptr, std::memory_order_release);
    resource_notifications.store(0, std::memory_order_release);
    bool completed = false;
    std::exception_ptr wait_error;
    std::thread waiter([&] {
        observe_resource_wait = true;
        try {
            completed = run.wait_until(ChipRun::Clock::now() + std::chrono::seconds(5));
        } catch (...) {
            wait_error = std::current_exception();
        }
        observe_resource_wait = false;
    });
    struct JoinWaiter {
        std::thread &thread;
        ~JoinWaiter() {
            if (!thread.joinable()) return;
            if (auto *condition = resource_wait_condition.load(std::memory_order_acquire))
                (void)::pthread_cond_broadcast(condition);
            thread.join();
        }
    } join_waiter{waiter};
    bool entered;
    {
        std::unique_lock<std::mutex> lock(resource_wait_entry_mu);
        entered = resource_wait_entry_changed.wait_for(lock, std::chrono::seconds(5), [] {
            return resource_wait_entered;
        });
    }
    finish();
    const size_t notifications = resource_notifications.load(std::memory_order_acquire);
    // A missing production notification fails directly; cleanup still wakes
    // the actual waiter, so a negative control never relies on timing out.
    if (notifications == 0) {
        if (auto *condition = resource_wait_condition.load(std::memory_order_acquire))
            (void)::pthread_cond_broadcast(condition);
    }
    waiter.join();
    EXPECT_EQ(notifications, 1);
    resource_wait_condition.store(nullptr, std::memory_order_release);
    EXPECT_TRUE(entered);
    if (failure) {
        EXPECT_FALSE(completed);
        ASSERT_NE(wait_error, nullptr);
        try {
            std::rethrow_exception(wait_error);
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find(failure), std::string::npos) << error.what();
        }
    } else {
        EXPECT_TRUE(completed);
        EXPECT_EQ(wait_error, nullptr);
    }
    // Real wait rc0 is a notification/spurious wake, never deadline expiry.
    // The predicate loop remains responsible for accepting only checked release.
    EXPECT_EQ(resource_wait_return.load(std::memory_order_acquire), 0);
#else
    finish();
    if (failure) EXPECT_THROW(run.wait_until(ChipRun::Clock::now()), std::runtime_error);
    else EXPECT_TRUE(run.wait_until(ChipRun::Clock::now()));
#endif
}

ChipRun submit(ChipRunLane &lane, uint64_t run_id, uint32_t slot, bool activate = true) {
    ChipStorageTaskArgs args{};
    return lane.submit(1, args, CallConfig{}, PipelineSlotLease{slot, 0, run_id}, run_id, run_id, nullptr, 0, activate);
}

TEST(ChipRunLaneTest, ProducerConfirmationRetainsLaneCarrierUntilReclamation) {
    ChipWorker worker;
    prime_worker(worker);
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    auto active = submit(*worker.run_lane_, 1, 0);
    auto prepared = submit(*worker.run_lane_, 2, 1, false);
    ASSERT_NE(std::find(g_events.begin(), g_events.end(), "prepare1"), g_events.end());
    g_complete[0] = true;
    ASSERT_TRUE(active.wait_until(ChipRun::Clock::now()));
    const auto retained_events = g_events;
    worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    EXPECT_TRUE(active.wait_until(ChipRun::Clock::now()));
    EXPECT_EQ(g_events, retained_events);
    EXPECT_FALSE(prepared.launched());
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    EXPECT_EQ(g_events, retained_events);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 1);
    const auto discarded_events = g_events;
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(g_events, discarded_events);
}

TEST(ChipRunLaneTest, TerminalFenceRetainsAuthorizedSuccessorWhileProducerFinishes) {
    ChipWorker worker;
    prime_worker(worker);
    worker.query_run_completion_fn_ = [](void *, void *runtime) -> int {
        return g_complete[slot_of(runtime)] ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    };
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    auto active = submit(*worker.run_lane_, 1, 0);
    auto authorized = submit(*worker.run_lane_, 2, 1);
    ASSERT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped), std::runtime_error);
    const auto retained_events = g_events;
    EXPECT_THROW(authorized.activate(), std::runtime_error);
    EXPECT_FALSE(authorized.done());
    EXPECT_THROW(authorized.wait_until(ChipRun::Clock::now()), std::runtime_error);
    EXPECT_THROW(authorized.abandon(), std::runtime_error);
    worker.stop_chip_run_lane_admission();
    EXPECT_THROW(worker.close_chip_run_lane(), std::runtime_error);
    EXPECT_EQ(g_events, retained_events);
    EXPECT_EQ(g_poll_count, 0u);
    g_complete[0] = true;
    worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    EXPECT_EQ(g_events, retained_events);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "launch1"), 0);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 1);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
    EXPECT_TRUE(active.done());
    const auto discarded_events = g_events;
    worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(g_events, discarded_events);
    EXPECT_NO_THROW(worker.finalize());
}

}  // namespace

namespace {
int framework_transfer_rc = 0;
bool framework_destroy = true;
int transfer_completed_run(void *, void *runtime) {
    g_events.push_back("transfer" + std::to_string(slot_of(runtime)));
    const uint64_t tag = framework_destroy ? 0 : kNativeRunContextMagic;
    std::memcpy(runtime, &tag, sizeof(tag));
    return framework_transfer_rc;
}
ChipRun submit_framework(ChipRunLane &lane) {
    ChipStorageTaskArgs args{};
    return lane.submit(1, args, CallConfig{}, nullptr, 0, nullptr, nullptr, ChipRunOwner::FrameworkObserver);
}
void enable_framework_transfer(ChipWorker &worker) {
    framework_transfer_rc = 0;
    framework_destroy = true;
    worker.transfer_completed_run_fn_ = transfer_completed_run;
    worker.validate_kernel_operator_fn_ = [](void *, void *) {
        return 0;
    };
}
}  // namespace

TEST(ChipRunLaneTest, FrameworkOwnRetirementUsesTransferInsteadOfStrongWaitOrFinalize) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto run = submit_framework(lane);
    EXPECT_FALSE(run.retire_framework(false));
    g_complete[0] = true;
    ASSERT_TRUE(run.retire_framework(false));
    EXPECT_TRUE(run.framework_transferred());
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0"}));
    EXPECT_EQ(g_completion_wait_count, 0u);
    EXPECT_TRUE(run.retire_framework(false));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, FrameworkRequiredOwnWaitNeverBecomesAWholeStreamObserver) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto run = submit_framework(lane);
    ASSERT_TRUE(run.retire_framework(true));
    EXPECT_EQ(g_completion_wait_count, 1u);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, DrainAndCloseRetirePendingFrameworkWorkWithoutStrongObservation) {
    for (bool drain : {false, true}) {
        SCOPED_TRACE(drain);
        ChipWorker worker;
        prime_worker(worker);
        enable_framework_transfer(worker);
        ChipRunLane lane(worker);
        auto run = submit_framework(lane);
        if (drain) lane.drain();
        lane.close();
        EXPECT_TRUE(run.framework_transferred());
        EXPECT_FALSE(run.owner_recovery_required());
        EXPECT_TRUE(worker.native_runs_.empty());
        EXPECT_EQ(g_completion_wait_count, 1u);
        EXPECT_TRUE(g_observation_slots.empty());
        EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0"}));
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, CloseRetriesOnlyIntactFrameworkTransfersWithoutObservingStreams) {
    for (bool destroyed : {false, true}) {
        SCOPED_TRACE(destroyed);
        ChipWorker worker;
        prime_worker(worker);
        enable_framework_transfer(worker);
        ChipRunLane lane(worker);
        auto run = submit_framework(lane);
        framework_transfer_rc = -909;
        framework_destroy = destroyed;
        EXPECT_THROW(lane.close(), std::runtime_error);
        EXPECT_EQ(run.framework_transferred(), destroyed);
        EXPECT_EQ(run.owner_recovery_required(), !destroyed);
        EXPECT_EQ(worker.native_runs_.size(), destroyed ? 0u : 1u);
        framework_transfer_rc = 0;
        framework_destroy = true;
        try {
            lane.close();
            ADD_FAILURE() << "close lost the first transfer error";
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find("-909"), std::string::npos);
        }
        EXPECT_TRUE(run.framework_transferred());
        EXPECT_FALSE(run.owner_recovery_required());
        EXPECT_TRUE(worker.native_runs_.empty());
        EXPECT_EQ(g_completion_wait_count, 1u);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "transfer0"), destroyed ? 1 : 2);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 0);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 0);
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, WorkerTeardownLeavesFailedFrameworkRecoveryWithTheLaneUntilRetry) {
    for (bool transfer_failure : {false, true}) {
        SCOPED_TRACE(transfer_failure);
        ChipWorker worker;
        prime_capture_worker(worker, 1);
        enable_framework_transfer(worker);
        auto run = submit_framework(*worker.run_lane_);
        if (transfer_failure) {
            framework_transfer_rc = -909;
            framework_destroy = false;
        } else {
            g_completion_wait_rc = -912;
        }
        EXPECT_THROW(worker.finalize(), std::runtime_error);
        EXPECT_TRUE(run.owner_recovery_required());
        EXPECT_EQ(worker.native_runs_.size(), 1u);
        EXPECT_FALSE(worker.finalized_);

        framework_transfer_rc = g_completion_wait_rc = 0;
        framework_destroy = true;
        worker.finalize();
        EXPECT_TRUE(run.framework_transferred());
        EXPECT_FALSE(run.owner_recovery_required());
        EXPECT_TRUE(worker.native_runs_.empty());
        EXPECT_EQ(g_completion_wait_count, transfer_failure ? 1u : 2u);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "transfer0"), transfer_failure ? 2 : 1);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 0);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 0);
    }
}

TEST(ChipRunLaneTest, WorkerSweepKeepsTheFrameworkVerdictWithAnOrphanedRun) {
    ChipWorker worker;
    prime_worker(worker, 1);
    enable_framework_transfer(worker);
    int context = 0;
    worker.device_ctx_ = &context;
    worker.destroy_device_context_fn_ = [](void *) {};
    {
        ChipRunLane lane(worker);
        auto run = submit_framework(lane);
        framework_transfer_rc = -909;
        framework_destroy = false;
    }
    ASSERT_EQ(worker.native_runs_.size(), 1u);
    worker.finalize_run_fn_ = finalize_with_transient_failure;
    worker.finalize();
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(g_completion_wait_count, 1u);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0", "finalize0"}));
}

TEST(ChipRunLaneTest, FrameworkTransferWithUnknownDestructionStaysIsolatedForOwnerTeardown) {
    ChipWorker worker;
    prime_capture_worker(worker, 1);
    enable_framework_transfer(worker);
    auto run = submit_framework(*worker.run_lane_);
    framework_destroy = false;  // A successful return with a live tag is noncanonical.
    EXPECT_NO_THROW(worker.run_lane_->close(false));
    EXPECT_THROW(worker.run_lane_->close(), std::runtime_error);
    EXPECT_TRUE(worker.has_isolated_native_run());
    EXPECT_TRUE(run.owner_recovery_required());
    EXPECT_FALSE(run.framework_transferred());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0"}));
    // The fake runtime has no device generation to abandon.
    worker.native_runs_.clear();
    worker.finalize();
}

TEST(ChipRunLaneTest, FrameworkPhysicalCompletionDeadlineRetainsTheUnfinishedCarrier) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto run = submit_framework(lane);
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_release_wait = false;
    }
    const auto deadline = ChipRun::Clock::now() + std::chrono::milliseconds(20);
    auto retirement = std::async(std::launch::async, [&] {
        return run.retire_framework(true, deadline);
    });
    const auto status = retirement.wait_for(std::chrono::seconds(1));
    // Release the blocking native leaf before any assertion or future destruction.
    // A regression can enter it, but must not hang the test process.
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_release_wait = true;
    }
    g_wait_cv.notify_all();
    const bool retired = retirement.get();
    EXPECT_EQ(status, std::future_status::ready);
    EXPECT_FALSE(retired);
    EXPECT_EQ(g_completion_wait_count, 0u);
    EXPECT_FALSE(run.framework_transferred());
    EXPECT_EQ(worker.native_runs_.size(), 1u);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0"}));
    g_complete[0] = true;
    EXPECT_TRUE(run.retire_framework(false));
    EXPECT_TRUE(worker.native_runs_.empty());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, FrameworkDestroyedFactPrecedesReturnedCleanupError) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto run = submit_framework(lane);
    g_complete[0] = true;
    framework_transfer_rc = -907;
    EXPECT_THROW(run.retire_framework(false), std::runtime_error);
    EXPECT_TRUE(run.framework_transferred());
    EXPECT_FALSE(run.owner_recovery_required());
    EXPECT_TRUE(worker.native_runs_.empty());
    const auto events = g_events;
    EXPECT_TRUE(run.retire_framework(false));  // cleanup fact; lane/facade retain the first error
    EXPECT_EQ(g_events, events);               // no stale storage wait or finalization

    int context = 0;
    worker.device_ctx_ = &context;
    worker.validate_execution_context_fn_ = validate_context;
    g_context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_THROW(lane.close(false), ExecutionContextRefused);
    g_context_rc = 0;
    EXPECT_NO_THROW(lane.close(false));
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.device_ctx_ = nullptr;
    worker.finalize();
}

TEST(ChipRunLaneTest, FrameworkKnownIntactCleanupRetryNeverRelaunchesOrStrongWaits) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto run = submit_framework(lane);
    g_complete[0] = true;
    framework_transfer_rc = -909;
    framework_destroy = false;
    EXPECT_THROW(run.retire_framework(false), std::runtime_error);
    EXPECT_FALSE(run.framework_transferred());
    EXPECT_FALSE(worker.native_runs_.empty());
    framework_transfer_rc = 0;
    framework_destroy = true;
    EXPECT_THROW(run.retire_framework(false), std::runtime_error);  // original -909 remains the verdict
    EXPECT_TRUE(run.framework_transferred());
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0", "transfer0"}));
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, FrameworkWaitRetriesIntactFinalizeAndPreservesFirstError) {
    ChipWorker worker;
    prime_capture_worker(worker);
    worker.finalize_run_fn_ = [](void *ctx, void *runtime, char *detail, size_t capacity) {
        const int rc = finalize_run(ctx, runtime, detail, capacity);
        const uint64_t tag = rc == 0 ? 0 : kNativeRunContextMagic;
        std::memcpy(runtime, &tag, sizeof(tag));
        return rc;
    };
    auto &lane = *worker.run_lane_;
    auto run =
        lane.submit(1, device_args(), CallConfig{}, nullptr, 0, nullptr, nullptr, ChipRunOwner::FrameworkObserver);
    ASSERT_EQ(g_span_borrows.size(), 1u);
    g_complete[0] = true;
    const auto expect_original_error = [&] {
        try {
            (void)run.wait_until(ChipRun::Deadline::max());
            ADD_FAILURE() << "wait did not report the original finalize error";
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find("-909"), std::string::npos) << error.what();
        }
    };
    g_finalize_rc[0] = -909;
    expect_original_error();
    EXPECT_TRUE(run.owner_recovery_required());
    EXPECT_EQ(worker.native_runs_.size(), 1u);

    g_finalize_rc[0] = 0;
    expect_original_error();
    EXPECT_FALSE(run.owner_recovery_required());
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_TRUE(g_span_borrows.empty());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "wait0", "finalize0", "finalize0"}));
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, FrameworkPollFailureCannotImplicitlyStrongFinalize) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto run = submit_framework(lane);
    g_poll_rc[0] = -908;
    EXPECT_THROW(run.retire_framework(false), std::runtime_error);
    EXPECT_FALSE(run.framework_transferred());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0"}));
    EXPECT_FALSE(worker.native_runs_.empty());
    g_poll_rc[0] = 0;
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_TRUE(run.framework_transferred());
    EXPECT_EQ(g_completion_wait_count, 1u);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0"}));
    EXPECT_TRUE(worker.native_runs_.empty());
    worker.finalize();
}

TEST(ChipRunLaneTest, FrameworkPollFailureRecoversThroughBoundedPhysicalRetirement) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto run = submit_framework(lane);
    g_poll_rc[0] = -908;
    EXPECT_THROW(run.retire_framework(false), std::runtime_error);
    ASSERT_TRUE(run.owner_recovery_required());
    ASSERT_FALSE(run.framework_transferred());

    g_poll_rc[0] = 0;
    g_complete[0] = true;
    const auto deadline = ChipRun::Clock::now() + std::chrono::seconds(1);
    try {
        (void)run.retire_framework(true, deadline);
        ADD_FAILURE() << "retirement did not report the original completion error";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("-908"), std::string::npos);
    }
    EXPECT_TRUE(run.framework_transferred());
    EXPECT_FALSE(run.owner_recovery_required());
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(g_completion_wait_count, 0u);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "transfer0"}));
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, BlockingSuccessorCannotObserveFrameworkPredecessorAfterCompletionWaitFailure) {
    ChipWorker worker;
    prime_worker(worker);
    enable_framework_transfer(worker);
    ChipRunLane lane(worker);
    auto framework = submit_framework(lane);
    ASSERT_EQ(worker.native_runs_.size(), 1u);
    const auto predecessor = *worker.native_runs_.begin();
    auto ordinary = submit(lane, 102, 1, false);
    g_completion_wait_rc = -912;
    try {
        (void)ordinary.wait_until(ChipRun::Deadline::max());
        ADD_FAILURE() << "successor wait did not report its predecessor's error";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("-912"), std::string::npos);
    }
    EXPECT_EQ(g_completion_wait_count, 1u);
    EXPECT_FALSE(framework.framework_transferred());
    EXPECT_TRUE(framework.owner_recovery_required());
    EXPECT_EQ(worker.native_runs_.count(predecessor), 1u);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 0);

    g_completion_wait_rc = 0;
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_TRUE(framework.framework_transferred());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 0);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "transfer0"), 1);
    EXPECT_TRUE(worker.native_runs_.empty());
    worker.finalize();
}

TEST(ChipRunLaneTest, OwnsFifoPreparationAndLaunch) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);

    ChipRun first = submit(lane, 101, 0);
    ChipRun second = submit(lane, 102, 1, false);
    EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    second.activate();
    EXPECT_FALSE(second.done());
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_FALSE(second.done());
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1", "launch1"}));

    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, UnactivatedSuccessorObservationDoesNotStartThePredecessorsWait) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    ChipRun second = submit(lane, 102, 1, false);
    EXPECT_FALSE(second.progress_observation());
    EXPECT_TRUE(g_observation_slots.empty());
    EXPECT_FALSE(second.launched());
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    second.activate();
    EXPECT_FALSE(second.progress_observation());
    EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{1}));
    g_complete[1] = true;
    EXPECT_TRUE(second.progress_observation());
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, MailboxPollsEachExecutingHeadOncePerPass) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    ChipRun second = submit(lane, 102, 1);
    std::vector<ChipRun::MailboxItem> batch{{first, true, false}, {second, true, false}};
    ChipRun::progress_mailbox(batch);
    EXPECT_TRUE(g_observation_slots.empty());
    batch[0].launch_published = true;
    ChipRun::progress_mailbox(batch);
    EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{0}));
    EXPECT_TRUE(batch[0].launched);
    EXPECT_FALSE(batch[0].ended);
    EXPECT_TRUE(batch[1].native_prepared);
    EXPECT_FALSE(batch[1].launched);
    g_complete[0] = true;
    ChipRun::progress_mailbox(batch);
    EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{0, 0}));
    EXPECT_TRUE(batch[0].ended);
    EXPECT_FALSE(batch[0].terminal);
    EXPECT_TRUE(batch[1].launched);
    EXPECT_FALSE(batch[1].ended);
    batch[1].launch_published = true;
    g_complete[1] = true;
    ChipRun::progress_mailbox(batch);
    EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{0, 0, 1}));
    EXPECT_TRUE(batch[1].ended);
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, CooperativeObservationOnlyAdvancesTheExecutingHead) {
    ChipWorker worker;
    prime_worker(worker);
    worker.observes_shared_streams_fn_ = [](void *, void *) {
        return 1;
    };
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    EXPECT_FALSE(first.progress_observation());
    EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{0}));
    ChipRun second = submit(lane, 102, 1);
    for (int i = 0; i < 3; ++i) {
        EXPECT_FALSE(first.progress_observation());
        EXPECT_FALSE(second.progress_observation());
    }
    ASSERT_FALSE(g_observation_slots.empty());
    EXPECT_TRUE(std::all_of(g_observation_slots.begin(), g_observation_slots.end(), [](uint32_t slot) {
        return slot == 0;
    }));
    EXPECT_EQ(g_completion_wait_count, 0U);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    g_complete[0] = true;
    EXPECT_FALSE(second.done());
    EXPECT_TRUE(first.execution_ended());
    EXPECT_FALSE(second.progress_observation());
    EXPECT_FALSE(second.launched());
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_FALSE(second.progress_observation());
    EXPECT_EQ(g_observation_slots.back(), 1U);
    EXPECT_EQ(g_completion_wait_count, 0U);

    g_complete[1] = true;
    EXPECT_TRUE(second.progress_observation());
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, ObservationRetiresAndFinishesBeforeLaunchingPreparedSuccessor) {
    ChipWorker worker;
    prime_worker(worker);
    worker.observes_shared_streams_fn_ = [](void *, void *) {
        return 1;
    };
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    ChipRun second = submit(lane, 102, 1);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    g_complete[0] = true;
    EXPECT_TRUE(first.progress_observation());
    EXPECT_TRUE(first.execution_ended());
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1", "wait0", "finalize0", "launch1"}));

    g_complete[1] = true;
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, WaitUntilFinishesFrontBeforeLaunchingPreparedSuccessor) {
    ChipWorker worker;
    prime_worker(worker);
    worker.observes_shared_streams_fn_ = [](void *, void *) {
        return 1;
    };
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    ChipRun second = submit(lane, 102, 1);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    g_complete[0] = true;
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1", "wait0", "finalize0", "launch1"}));

    g_complete[1] = true;
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, OnlyAnUnboundedSuccessorWaitFinishesItsObservedPredecessor) {
    ChipWorker worker;
    prime_worker(worker);
    worker.observes_shared_streams_fn_ = [](void *, void *) {
        return 1;
    };
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    ChipRun second = submit(lane, 102, 1);
    EXPECT_FALSE(first.progress_observation());
    g_complete[0] = true;
    EXPECT_FALSE(second.done());
    EXPECT_FALSE(second.launched());
    g_complete[1] = true;
    const auto deadline = ChipRun::Clock::now() + std::chrono::milliseconds(20);
    EXPECT_FALSE(second.wait_until(deadline));
    EXPECT_GE(ChipRun::Clock::now(), deadline);
    EXPECT_FALSE(second.launched());
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(
        g_events, (std::vector<std::string>{
                      "prepare0", "launch0", "prepare1", "wait0", "finalize0", "launch1", "wait1", "finalize1"
                  })
    );
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, BoundedSuccessorDefersFailedPredecessorCleanup) {
    for (bool observe : {false, true}) {
        for (int terminal_rc : {0, 507015, static_cast<int>(SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION)}) {
            ChipWorker worker;
            prime_worker(worker);
            ChipRunLane lane(worker);
            ChipRun first = submit(lane, 101, 0);
            ChipRun second = submit(lane, 102, 1);
            if (observe) {
                ASSERT_FALSE(first.progress_observation());
                g_observation_rc = 507047;
            } else {
                g_poll_rc[0] = terminal_rc ? SIMPLER_NATIVE_RUN_POLL_ERROR : -908;
            }

            g_wait_rc[0] = terminal_rc;

            // Neither kind of poll failure proves last use. Only the predecessor's
            // observer may enter the unbounded native wait during a timed retry.
            const auto deadline = ChipRun::Clock::now() + std::chrono::milliseconds(20);
            EXPECT_FALSE(second.wait_until(deadline));
            EXPECT_GE(ChipRun::Clock::now(), deadline);
            EXPECT_TRUE(first.lane_poisoned());
            // Neither status query may turn a deferred poll error into a device wait.
            EXPECT_FALSE(first.done());
            EXPECT_FALSE(second.done());
            EXPECT_FALSE(second.launched());
            EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));
            try {
                (void)first.wait_until(ChipRun::Deadline::max());
                ADD_FAILURE() << "expected the original predecessor error";
            } catch (const std::runtime_error &error) {
                const char *terminal = terminal_rc == SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION ?
                                           "Core Swimlane capture publication failed" :
                                           (terminal_rc ? "507015" : "-908");
                EXPECT_NE(std::string(error.what()).find(observe ? "507047" : terminal), std::string::npos);
            }
            EXPECT_TRUE(first.done());
            EXPECT_THROW(second.wait_until(ChipRun::Deadline::max()), std::runtime_error);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 1);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
            EXPECT_THROW(lane.close(), std::runtime_error);
            worker.finalize();
        }
    }
}

TEST(ChipRunLaneTest, FinalizeWithoutOriginReturnsNoReplacementPermission) {
    ChipWorker worker;
    prime_worker(worker);
    worker.finalize_with_origin_fn_ = nullptr;
    ChipStorageTaskArgs args{};
    auto run = worker.prepare_native_run(1, args, CallConfig{}, PipelineSlotLease{0, 0, 1}, 1, 1);
    worker.launch_native_run(run);
    g_wait_rc[0] = 507018;
    g_finalize_rc[0] = -200302;
    SimplerFinalizeResult result{0, 1, 1};
    EXPECT_THROW(
        worker.finalize_native_run_impl(run, nullptr, nullptr, ChipWorker::FinalizeMode::Caller, &result),
        std::runtime_error
    );
    EXPECT_EQ(result.code, -200302);
    EXPECT_FALSE(result.device_failure);
    EXPECT_FALSE(result.replace_wait_error);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
    worker.finalize();
}

TEST(ChipRunLaneTest, DeviceCodeMatchingHostControlIsStillAProgramFailure) {
    for (int code :
         {SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_INITIALIZATION, SIMPLER_RUNTIME_ERR_CORE_SWIMLANE_PUBLICATION,
          SIMPLER_NATIVE_RUN_CANCELLED}) {
        SCOPED_TRACE(code);
        ChipWorker worker;
        prime_worker(worker);
        ChipStorageTaskArgs args{};
        auto run = worker.prepare_native_run(1, args, CallConfig{}, PipelineSlotLease{0, 0, 1}, 1, 1);
        worker.launch_native_run(run);
        if (code == SIMPLER_NATIVE_RUN_CANCELLED) run.entry_->phase = ChipWorker::NativeRunPhase::ENQUEUED_HELD;
        g_finalize_rc[0] = code;
        worker.finalize_with_origin_fn_ = [](void *ctx, void *storage, char *detail, size_t capacity) {
            const int rc = finalize_run(ctx, storage, detail, capacity);
            std::memset(storage, 0, sizeof(kNativeRunContextMagic));
            return SimplerFinalizeResult{rc, 1, 0};
        };
        try {
            worker.finalize_native_run(run);
            FAIL() << "device failure was suppressed";
        } catch (const CoreSwimlaneCaptureFailed &) {
            FAIL() << "device failure was classified as a diagnostic";
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find("failed with code " + std::to_string(code)), std::string::npos);
        }
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, OnlyTheAuthorizedWaitErrorChangesAcrossObservers) {
    enum class Path { Wait, Close, Observe, Deferred };
    for (Path path : {Path::Wait, Path::Close, Path::Observe, Path::Deferred}) {
        for (bool with_origin : {false, true}) {
            SCOPED_TRACE(static_cast<int>(path));
            SCOPED_TRACE(with_origin);
            ChipWorker worker;
            prime_worker(worker);
            if (with_origin) {
                worker.finalize_with_origin_fn_ = [](void *ctx, void *storage, char *detail, size_t capacity) {
                    const int rc = finalize_run(ctx, storage, detail, capacity);
                    return SimplerFinalizeResult{rc, rc != 0, slot_of(storage) == 0};
                };
            }
            ChipRunLane lane(worker);
            ChipRun first = submit(lane, 101, 0);
            g_completion_wait_rc = 507018;
            g_wait_rc[0] = 507018;
            g_finalize_rc[0] = -200302;
            auto check = [&](auto observe) {
                try {
                    observe();
                    ADD_FAILURE() << "expected a run failure";
                } catch (const std::runtime_error &error) {
                    const std::string message = error.what();
                    EXPECT_NE(message.find(with_origin ? "-200302" : "507018"), std::string::npos) << message;
                    EXPECT_EQ(message.find(with_origin ? "507018" : "-200302"), std::string::npos) << message;
                }
            };
            if (path == Path::Deferred) {
                ChipRun second = submit(lane, 102, 1);
                ASSERT_FALSE(first.progress_observation());
                g_observation_slots.clear();
                g_observation_rc = 507018;
                EXPECT_FALSE(second.wait_until(ChipRun::Clock::now() + std::chrono::milliseconds(10)));
                EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{0}));
                EXPECT_FALSE(first.done());
                EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 0);
            } else if (path == Path::Observe) {
                g_observation_rc = 507018;
                EXPECT_TRUE(first.progress_observation());
            } else if (path == Path::Close) {
                check([&] {
                    lane.close(true);
                });
            }
            for (int i = 0; i < 2; ++i)
                check([&] {
                    (void)first.wait_until(ChipRun::Deadline::max());
                });
            if (path != Path::Close) {
                check([&] {
                    lane.drain();
                });
                check([&] {
                    lane.close(true);
                });
            }
            EXPECT_NO_THROW(lane.close(false));
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
            worker.finalize();
        }
    }
}

TEST(ChipRunLaneTest, CooperativeObservationExpiryPoisonsWithoutClaimingPhysicalEnd) {
    ChipWorker worker;
    prime_worker(worker);
    g_observation_rc = 507047;
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0);
    EXPECT_TRUE(run.progress_observation());
    EXPECT_FALSE(run.execution_ended());
    EXPECT_TRUE(run.lane_poisoned());
    EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{0}));
    EXPECT_EQ(g_completion_wait_count, 0U);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "wait0", "finalize0"}));
    try {
        (void)run.wait_until(ChipRun::Deadline::max());
        FAIL() << "expected the observation failure";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("507047"), std::string::npos);
    }
    EXPECT_EQ(g_observation_slots, (std::vector<uint32_t>{0}));
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, DoneDoesNotObserveOrDeliverTheRun) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0);
    g_complete[0] = true;
    ASSERT_TRUE(run.done());
    EXPECT_TRUE(run.done());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0"}));

    ASSERT_TRUE(run.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "wait0", "finalize0"}));
    ASSERT_TRUE(run.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "wait0", "finalize0"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, CompletedRunContextRefusalPreservesLateObservationForRetry) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0);
    g_complete[0] = true;
    ASSERT_TRUE(run.done());
    ASSERT_EQ(worker.native_runs_.size(), 1u);
    const auto entry = *worker.native_runs_.begin();
    void *const storage = entry->storage.data();
    int context = 0;
    worker.device_ctx_ = &context;
    const auto clear_context = [&worker](int *) {
        worker.device_ctx_ = nullptr;
    };
    const std::unique_ptr<int, decltype(clear_context)> context_guard(&context, clear_context);
    worker.validate_execution_context_fn_ = validate_context;
    g_context_rc = PTO_RUNTIME_ERR_INVALID_STATE;

    const auto events_before = g_events;
    EXPECT_TRUE(run.done());
    EXPECT_EQ(g_context_checks, 0U);
    EXPECT_THROW(run.wait_until(ChipRun::Deadline::max()), ExecutionContextRefused);
    EXPECT_FALSE(run.lane_poisoned());
    EXPECT_EQ(g_events, events_before);
    ASSERT_EQ(worker.native_runs_.count(entry), 1u);
    EXPECT_EQ(entry->storage.data(), storage);
    EXPECT_FALSE(entry->finalize_reserved);
    EXPECT_FALSE(entry->result_observed);
    EXPECT_NE(entry->phase, ChipWorker::NativeRunPhase::ISOLATED);

    g_context_rc = 0;
    EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "wait0", "finalize0"}));
    const size_t checks_after_observation = g_context_checks;
    g_context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_TRUE(run.done());
    EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(g_context_checks, checks_after_observation);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "wait0", "finalize0"}));

    g_context_rc = 0;
    ChipRun successor = submit(lane, 102, 0);
    g_complete[0] = true;
    EXPECT_TRUE(successor.wait_until(ChipRun::Deadline::max()));
    lane.close();
    worker.device_ctx_ = nullptr;
    worker.finalize();
}

// A diagnostics config is not special-cased by the lane: its collector pools and
// per-run state are built and reset under the execution claim, so its
// preparation touches nothing the predecessor is using. The lane declines to
// stage silently rather than raising, so a reinstated special case would only
// show up as lost pipeline depth.
TEST(ChipRunLaneTest, DiagnosticSuccessorPreparesLikeAnyOther) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};
    CallConfig diagnostic;
    diagnostic.enable_pmu = true;
    diagnostic.output_prefix[0] = 'x';

    ChipRun first = submit(lane, 101, 0);
    ChipRun second = lane.submit(1, args, diagnostic, PipelineSlotLease{1, 0, 102}, 102, 102, nullptr, 0, false);
    EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    second.activate();
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_FALSE(second.done());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1", "launch1"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, IncompatibleSuccessorRetriesAfterPredecessorFence) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_reject_first_prepare[1] = true;

    ChipRun first = submit(lane, 101, 0);
    ChipRun second = submit(lane, 102, 1, false);
    EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::VALIDATED_ONLY);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    second.activate();
    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1", "prepare1", "launch1"}));

    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, EarlierActiveDispatchOrdersBeforeAnAlreadyStagedSuccessor) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);

    ChipRun successor = submit(lane, 102, 1, false);
    EXPECT_EQ(successor.preparation_disposition(), ChipRunPreparationDisposition::VALIDATED_ONLY);
    ChipRun active = submit(lane, 101, 0, true);
    EXPECT_TRUE(active.launched());
    EXPECT_EQ(successor.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    successor.activate();
    g_complete[0] = true;
    EXPECT_TRUE(active.done());
    EXPECT_TRUE(successor.launched());
    g_complete[1] = true;
    EXPECT_TRUE(successor.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, PreparationRefusalIdentifiesTheConflictingPreparedDispatch) {
    ChipWorker worker;
    prime_worker(worker, 3);
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};
    ChipRun active = submit(lane, 13, 0);
    ASSERT_TRUE(active.launched());
    ChipRun later = lane.submit(1, args, CallConfig{}, PipelineSlotLease{2, 0, 1}, 15, 103, nullptr, 0, false);
    ASSERT_EQ(later.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);

    ChipRun earlier = lane.submit(1, args, CallConfig{}, PipelineSlotLease{1, 0, 2}, 14, 102, nullptr, 0, false);
    int32_t cancel = 0;
    try {
        earlier.bind_peer_cancel(&cancel);
        ADD_FAILURE() << "expected native preparation to reject the out-of-order dispatch";
    } catch (const RunPreparationRefused &error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("prepare run_id=14 dispatch_id=102 phase=PREPARING"), std::string::npos) << message;
        EXPECT_NE(message.find("blocked by run_id=15 dispatch_id=103 phase=PREPARED"), std::string::npos) << message;
    }

    later.activate();
    g_complete[0] = true;
    EXPECT_TRUE(active.done());
    g_complete[2] = true;
    EXPECT_TRUE(later.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, AcceptsCurrentLeaseGenerationAndRejectsOlderOne) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    g_complete[0] = true;
    ASSERT_TRUE(first.done());

    ChipStorageTaskArgs args{};
    ChipRun repeated = lane.submit(1, args, CallConfig{}, PipelineSlotLease{0, 0, 101}, 102, 102, nullptr, 0, true);
    g_complete[0] = true;
    ASSERT_TRUE(repeated.done());
    EXPECT_THROW(
        lane.submit(1, args, CallConfig{}, PipelineSlotLease{0, 0, 100}, 103, 103, nullptr, 0, true), std::runtime_error
    );
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, ActivateStopsAtTheLaunchFenceBeforePolling) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0, false);

    run.activate();
    EXPECT_TRUE(run.launched());
    EXPECT_EQ(g_poll_count, 0);
    g_complete[0] = true;
    EXPECT_TRUE(run.done());
    EXPECT_EQ(g_poll_count, 1);
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, DirectGenerationDoesNotConsumeTheFirstPipelineLease) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};

    ChipRun direct = lane.submit(1, args, CallConfig{});
    g_complete[0] = true;
    ASSERT_TRUE(direct.done());

    ChipRun leased = submit(lane, 1, 0);
    EXPECT_TRUE(leased.launched());
    g_complete[0] = true;
    EXPECT_TRUE(leased.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, PollAndBoundedWaitReturnWhileAnotherObserverHoldsTheLane) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = lane.submit(1, ChipStorageTaskArgs{}, CallConfig{});
    ChipRun successor = lane.submit(2, ChipStorageTaskArgs{}, CallConfig{});
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_release_wait = false;
    }
    g_complete[1] = true;  // The successor can progress once the owner unlocks.
    auto waiter = std::async(std::launch::async, [&] {
        return run.wait_until(ChipRun::Deadline::max());
    });
    bool entered;
    {
        std::unique_lock<std::mutex> lock(g_wait_mu);
        entered = g_wait_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return g_wait_entered;
        });
    }
    auto poller = std::async(std::launch::async, [&] {
        EXPECT_EQ(run.runtime_buffer_addr(), 0u);
        return run.done();
    });
    auto bounded = std::async(std::launch::async, [&] {
        const auto deadline = ChipRun::Clock::now() + std::chrono::milliseconds(20);
        const bool done = successor.wait_until(deadline);
        EXPECT_GE(ChipRun::Clock::now(), deadline);
        return done;
    });
    const auto polled = poller.wait_for(std::chrono::seconds(5));
    const auto waited = bounded.wait_for(std::chrono::seconds(5));
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_release_wait = true;
    }
    g_wait_cv.notify_all();

    EXPECT_TRUE(entered);
    EXPECT_EQ(polled, std::future_status::ready);
    EXPECT_FALSE(poller.get());
    EXPECT_EQ(waited, std::future_status::ready);
    EXPECT_FALSE(bounded.get());
    EXPECT_TRUE(waiter.get());
    // Retry with a fresh finite budget once the first observer has released the lane.
    EXPECT_TRUE(successor.wait_until(ChipRun::Clock::now() + std::chrono::seconds(3)));
    EXPECT_TRUE(run.done());
    EXPECT_TRUE(successor.wait_until(ChipRun::Deadline::max()));
}

TEST(ChipRunLaneTest, DirectCapacityTwoPreparesSuccessorAndBackpressuresThird) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};

    ChipRun first = lane.submit(1, args, CallConfig{});
    ChipRun second = lane.submit(1, args, CallConfig{});
    EXPECT_TRUE(first.launched());
    EXPECT_FALSE(second.launched());
    EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "launch0", "prepare1"}));

    {
        std::lock_guard<std::mutex> lk(g_wait_mu);
        g_release_wait = false;
    }
    std::optional<ChipRun> third;
    std::exception_ptr submit_error;
    std::thread submitter([&] {
        try {
            third.emplace(lane.submit(1, args, CallConfig{}));
        } catch (...) {
            submit_error = std::current_exception();
        }
    });

    bool entered_wait = false;
    {
        std::unique_lock<std::mutex> lk(g_wait_mu);
        entered_wait = g_wait_cv.wait_for(lk, std::chrono::seconds(1), [] {
            return g_wait_entered;
        });
    }
    EXPECT_TRUE(entered_wait);
    EXPECT_EQ(g_prepare_count[0], 1u) << "third submit prepared before capacity released";
    EXPECT_EQ(g_prepare_count[1], 1u);
    {
        std::lock_guard<std::mutex> lk(g_wait_mu);
        g_release_wait = true;
    }
    g_wait_cv.notify_all();
    submitter.join();

    ASSERT_EQ(submit_error, nullptr);
    ASSERT_TRUE(third.has_value());
    EXPECT_TRUE(second.launched());
    EXPECT_FALSE(third->launched());
    EXPECT_EQ(third->preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_EQ(g_prepare_count[0], 2u);

    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    EXPECT_TRUE(third->launched());
    g_complete[0] = true;
    EXPECT_TRUE(third->done());
    EXPECT_TRUE(first.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, DirectIncompatibleSuccessorRetriesAfterPredecessorFence) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};

    ChipRun first = lane.submit(1, args, CallConfig{});
    g_reject_first_prepare[1] = true;
    ChipRun second = lane.submit(1, args, CallConfig{});
    EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::VALIDATED_ONLY);
    EXPECT_EQ(g_prepare_count[1], 1u);

    g_complete[0] = true;
    EXPECT_FALSE(second.done());
    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_prepare_count[1], 2u);
    g_complete[1] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

// SIMPLER_ERROR_FLOW_CONTROL_DEADLOCK (3) negated — the status a device latches for
// a flow-control deadlock. Spelled out rather than included: the SIMPLER_ERROR_*
// macros live in each runtime's private runtime_status.h, which this
// worker-level test does not compile against.
constexpr int kLatchedFlowControlDeadlock = -3;

// A latched deadlock is terminal. PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE once held
// this same value, so the lane read the deadlock as "prepare at depth one instead"
// and retried it — reporting a successful run over a device that had wedged.
TEST(ChipRunLaneTest, LatchedFlowControlDeadlockIsTerminalRatherThanRetried) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};

    // A live predecessor is what puts the successor's prepare on the overlapping
    // path, where the incompatible-prepare retry lives.
    ChipRun first = lane.submit(1, args, CallConfig{});
    g_prepare_rc[1] = kLatchedFlowControlDeadlock;
    ChipRun second = lane.submit(1, args, CallConfig{});

    EXPECT_TRUE(second.done());
    EXPECT_THROW(second.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
    EXPECT_EQ(g_prepare_count[1], 1u) << "latched deadlock was retried as an incompatible prepare";
    EXPECT_FALSE(lane.poisoned());

    g_complete[0] = true;
    EXPECT_TRUE(first.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, DirectRuntimeWithoutConcurrentPrepareRetainsDepthOne) {
    ChipWorker worker;
    prime_worker(worker);
    g_supports_successor = false;
    ChipRunLane lane(worker);
    ChipStorageTaskArgs args{};

    ChipRun first = lane.submit(1, args, CallConfig{});
    ChipRun second = lane.submit(1, args, CallConfig{});

    EXPECT_TRUE(first.done());
    EXPECT_TRUE(second.launched());
    EXPECT_EQ(g_prepare_count[0], 2u);
    EXPECT_EQ(g_prepare_count[1], 0u);
    g_complete[0] = true;
    EXPECT_TRUE(second.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, PrepareFailureIsTerminalWithoutPoisoningTheLane) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_prepare_rc[0] = -5;

    ChipRun failed = submit(lane, 101, 0);
    EXPECT_TRUE(failed.done());
    EXPECT_THROW(failed.wait_until(ChipRunLane::Deadline::max()), RunPreparationRefused);
    EXPECT_FALSE(lane.poisoned());

    ChipRun successor = submit(lane, 102, 1);
    EXPECT_TRUE(successor.launched());
    g_complete[1] = true;
    EXPECT_TRUE(successor.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, TerminalAbandonPreservesPreparationCleanupProof) {
    for (const bool released : {false, true}) {
        SCOPED_TRACE(released);
        ChipWorker worker;
        prime_worker(worker);
        ChipRunLane lane(worker);
        g_prepare_rc[0] = -5;
        g_prepare_release_proven = released;
        ChipRun failed = submit(lane, 101, 0);
        ASSERT_EQ(g_prepare_count[0], 1u);
        ASSERT_TRUE(failed.done());
        EXPECT_EQ(failed.owner_recovery_required(), !released);
        const auto events = g_events;
        EXPECT_NO_THROW(failed.abandon());
        EXPECT_EQ(g_events, events);
        EXPECT_EQ(failed.owner_recovery_required(), !released);
        if (released) {
            EXPECT_NO_THROW(lane.close());
        } else {
            EXPECT_THROW(lane.close(), std::runtime_error);
        }
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, CleanAbandonPublishesContextAndLastUseProof) {
    for (const bool prepared : {false, true}) {
        SCOPED_TRACE(prepared);
        ChipWorker worker;
        prime_worker(worker);
        g_supports_successor = prepared;
        ChipRunLane lane(worker);
        ChipRun first = submit(lane, 101, 0);
        ChipRun pending = submit(lane, 102, 1, false);
        ASSERT_FALSE(pending.launched());
        ASSERT_EQ(g_prepare_count[1], prepared ? 1u : 0u);
        EXPECT_TRUE(pending.owner_recovery_required());
        pending.abandon();
        EXPECT_TRUE(pending.done());
        EXPECT_FALSE(pending.owner_recovery_required());
        const auto events = g_events;
        pending.abandon();
        EXPECT_EQ(g_events, events);
        EXPECT_FALSE(pending.owner_recovery_required());
        g_complete[0] = true;
        EXPECT_TRUE(first.done());
        lane.close();
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, ReclaimedLaunchFailureDoesNotPoisonTheLane) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_launch_rc[0] = -6;

    ChipRun failed = submit(lane, 101, 0);
    EXPECT_TRUE(failed.done());
    EXPECT_THROW(failed.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
    EXPECT_FALSE(lane.poisoned());

    ChipRun successor = submit(lane, 102, 1);
    EXPECT_TRUE(successor.launched());
    g_complete[1] = true;
    EXPECT_TRUE(successor.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, UnstartedLaunchReleasePreservesTheOriginalErrorAndAllowsRetry) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_launch_rc[0] = -6;
    g_poll_rc[0] = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    g_finalize_no_submission[0] = true;

    ChipRun failed = submit(lane, 101, 0);
    EXPECT_TRUE(failed.done());
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            failed.wait_until(ChipRunLane::Deadline::max());
            FAIL() << "launch failure was discarded";
        } catch (const RunPreparationRefused &error) {
            EXPECT_NE(std::string(error.what()).find("launch_native_run failed with code -6"), std::string::npos);
        }
    }
    EXPECT_FALSE(lane.poisoned());
    ChipRun successor = submit(lane, 102, 1);
    EXPECT_TRUE(successor.launched());
    g_complete[1] = true;
    EXPECT_TRUE(successor.done());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, MissingUnstartedReleaseProofKeepsTheFailurePoisoned) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_launch_rc[0] = -6;
    g_poll_rc[0] = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    ChipRun failed = submit(lane, 101, 0);
    try {
        failed.wait_until(ChipRunLane::Deadline::max());
        FAIL() << "expected a terminal launch error";
    } catch (const RunPreparationRefused &) {
        FAIL() << "missing cleanup proof permitted input release";
    } catch (const std::runtime_error &) {}
    EXPECT_TRUE(lane.poisoned());
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, FinalizeMustPublishItsOwnNoSubmissionProof) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    worker.launch_run_fn_ = [](void *context, void *storage) {
        publish_released_preparation(storage, context);
        return -6;
    };
    g_poll_rc[0] = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    g_finalize_rc[0] = -7;
    ChipRun failed = submit(lane, 101, 0);
    try {
        failed.wait_until(ChipRunLane::Deadline::max());
        FAIL() << "the launch failed";
    } catch (const RunPreparationRefused &) {
        FAIL() << "a marker preceding finalize certified failed cleanup";
    } catch (const std::runtime_error &) {}
    EXPECT_TRUE(lane.poisoned());
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_TRUE(worker.has_isolated_native_run());
    // This fake runtime has no live resources or owner-reset entry.
    worker.native_runs_.clear();
    worker.finalize();
}

TEST(ChipRunLaneTest, ExpiredWaitLeavesTheRunLive) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0);

    EXPECT_FALSE(run.wait_until(ChipRunLane::Clock::now()));
    EXPECT_FALSE(run.done());
    g_complete[0] = true;
    EXPECT_TRUE(run.wait_until(ChipRunLane::Deadline::max()));
    lane.close();
    worker.finalize();
}

// An unbounded wait has no deadline to end its loop, so it must reach the
// device's blocking wait rather than re-polling until the run completes. The
// poll bound is what makes that observable: a re-polling implementation calls
// poll_run without limit, and no assertion on the run's result can see it.
TEST(ChipRunLaneTest, UnboundedWaitBlocksInsteadOfPolling) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0);

    // Nothing completes this run except wait_run, so a re-polling implementation
    // would loop forever. The escape hatch keeps that a fast failure with a
    // readable message rather than a wedged suite: past the bound the stub
    // completes the run itself, and the assertions below report the poll count.
    ASSERT_FALSE(g_complete[0]);
    g_poll_count = 0;
    g_poll_completes_after = 64;
    EXPECT_TRUE(run.wait_until(ChipRunLane::Deadline::max()));
    g_poll_completes_after = 0;

    EXPECT_NE(std::find(g_events.begin(), g_events.end(), "wait0"), g_events.end())
        << "unbounded wait never reached the device's blocking wait";
    EXPECT_EQ(g_completion_wait_count, 1u);
    EXPECT_LE(g_poll_count, 2u) << "unbounded wait polled " << g_poll_count << " times instead of blocking";
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, FinalizeFailurePoisonsAdmissionAndCloseReportsIt) {
    ChipWorker worker;
    prime_worker(worker);
    g_supports_successor = false;
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    ChipRun queued = submit(lane, 102, 1, false);
    ASSERT_EQ(queued.preparation_disposition(), ChipRunPreparationDisposition::VALIDATED_ONLY);
    g_complete[0] = true;
    g_finalize_rc[0] = -7;
    EXPECT_TRUE(first.done());
    try {
        (void)first.wait_until(ChipRunLane::Clock::time_point::max());
        FAIL() << "expected the poisoned-lane error";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("chip run lane is poisoned"), std::string::npos);
        EXPECT_NE(std::string(e.what()).find("finalize_native_run failed with code -7"), std::string::npos);
    }
    EXPECT_TRUE(lane.poisoned());

    ChipStorageTaskArgs args{};
    EXPECT_THROW(
        lane.submit(1, args, CallConfig{}, PipelineSlotLease{1, 0, 103}, 103, 103, nullptr, 0, true),
        RunPreparationRefused
    );
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_FALSE(queued.owner_recovery_required());
    worker.finalize();
}

TEST(ChipRunLaneTest, LaunchFailureWhoseFinalizeFailsReportsThePoisonedLane) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_launch_rc[0] = -6;
    g_finalize_rc[0] = -7;

    ChipRun failed = submit(lane, 101, 0);
    EXPECT_TRUE(failed.done());
    try {
        (void)failed.wait_until(ChipRunLane::Deadline::max());
        FAIL() << "expected the poisoned-lane error";
    } catch (const std::runtime_error &e) {
        // Two independent facts, and the message carries both. Reporting only
        // the poison would lose why this run did not run, and reporting only
        // the launch failure would hide that the lane admits nothing further.
        EXPECT_NE(std::string(e.what()).find("launch_native_run failed with code -6"), std::string::npos)
            << "the run's own cause was replaced by the cleanup that failed after it";
        EXPECT_NE(std::string(e.what()).find("chip run lane is poisoned"), std::string::npos);
        EXPECT_NE(std::string(e.what()).find("finalize_native_run failed with code -7"), std::string::npos);
    }
    EXPECT_TRUE(lane.poisoned());
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, EarlierFailedRunRetainsItsErrorAfterLaterRunPoisonsLane) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_prepare_rc[0] = -5;

    ChipRun earlier = submit(lane, 101, 0);
    EXPECT_TRUE(earlier.done());
    EXPECT_FALSE(lane.poisoned());

    ChipRun poisoner = submit(lane, 102, 1);
    g_complete[1] = true;
    g_finalize_rc[1] = -7;
    EXPECT_TRUE(poisoner.done());
    EXPECT_FALSE(lane.poisoned());
    EXPECT_THROW(poisoner.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
    EXPECT_TRUE(lane.poisoned());

    try {
        (void)earlier.wait_until(ChipRunLane::Deadline::max());
        FAIL() << "expected the earlier run's prepare error";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("prepare_native_run failed with code -5"), std::string::npos);
        EXPECT_EQ(std::string(e.what()).find("chip run lane is poisoned"), std::string::npos);
        EXPECT_EQ(std::string(e.what()).find("finalize_native_run failed with code -7"), std::string::npos);
    }

    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, PollFailureReportsTheTerminalNativeError) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0);
    g_poll_rc[0] = SIMPLER_NATIVE_RUN_POLL_ERROR;
    g_wait_rc[0] = 507015;

    EXPECT_TRUE(run.done());
    EXPECT_THROW(run.wait_until(ChipRunLane::Deadline::max()), std::runtime_error);
    try {
        run.wait_until(ChipRunLane::Deadline::max());
        FAIL() << "expected the terminal native error";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("chip run lane is poisoned"), std::string::npos);
        EXPECT_NE(std::string(e.what()).find("finalize_native_run failed with code 507015"), std::string::npos);
    }
    EXPECT_TRUE(lane.poisoned());
    EXPECT_THROW(lane.close(), std::runtime_error);
    worker.finalize();
}

TEST(ChipRunLaneTest, CloseDrainsAndRejectsNewSubmissions) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0);
    lane.close();
    EXPECT_TRUE(first.done());

    ChipStorageTaskArgs args{};
    EXPECT_THROW(
        lane.submit(1, args, CallConfig{}, PipelineSlotLease{1, 0, 102}, 102, 102, nullptr, 0, true), std::runtime_error
    );
    worker.finalize();
}

TEST(ChipRunLaneTest, UnknownPreparationCleanupPoisonsAndKeepsTheReleaseUnproven) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_prepare_rc[0] = -5;
    g_prepare_release_proven = false;
    ChipRun failed = submit(lane, 101, 0);
    EXPECT_TRUE(failed.done());
    try {
        failed.wait_until(ChipRunLane::Deadline::max());
        FAIL() << "unknown cleanup must fail";
    } catch (const RunPreparationRefused &) {
        FAIL() << "missing release receipt must not supply an input lifetime proof";
    } catch (const std::runtime_error &) {}
    EXPECT_TRUE(lane.poisoned());
    EXPECT_THROW(submit(lane, 102, 1), std::runtime_error);
    EXPECT_THROW(lane.close(), std::runtime_error);
    EXPECT_NO_THROW(worker.finalize());
}

TEST(ChipRunLaneTest, TerminalHostRecoveryDrainsBeforeUnregisterAndRetriesUnknownPreparation) {
    ChipWorker worker;
    prime_worker(worker);
    int drain_rc = -7;
    worker.device_ctx_ = &drain_rc;
    worker.quiesce_host_uses_fn_ = [](void *ctx) {
        g_events.push_back("host-drain");
        return *static_cast<int *>(ctx);
    };
    worker.prepare_run_fn_ = [](void *ctx, void *storage, int32_t cid, const void *args, const CallConfig *cfg,
                                const NativeRunDescriptor *descriptor) {
        const int rc = prepare_run(ctx, storage, cid, args, cfg, descriptor);
        const uint64_t tag = kNativeRunContextMagic;
        std::memcpy(storage, &tag, sizeof(tag));
        return rc;
    };
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    g_prepare_rc[0] = -5;
    g_prepare_release_proven = false;
    ChipRun failed = submit(*worker.run_lane_, 101, 0);
    ASSERT_TRUE(failed.owner_recovery_required());
    ASSERT_EQ(worker.unproven_native_run_count(), 1u);
    const auto entry = *worker.native_runs_.begin();
    worker.host_ddr_mappings_.emplace(0x1000, ChipWorker::HostDdrMapping{64, 0x2000, 1});
    EXPECT_THROW(worker.quiesce_host_uses(), std::runtime_error);
    EXPECT_FALSE(worker.host_uses_quiesced_);
    EXPECT_NE(entry->storage.data(), nullptr);
    EXPECT_EQ(worker.host_ddr_mappings_.size(), 1u);
    drain_rc = 0;
    EXPECT_TRUE(worker.quiesce_host_uses());
    EXPECT_TRUE(worker.host_uses_quiesced_);
    EXPECT_EQ(worker.native_runs_.count(entry), 1u);
    EXPECT_EQ(entry->storage.data(), nullptr);
    EXPECT_EQ(worker.host_ddr_mappings_.size(), 1u);
    const auto events = g_events;
    EXPECT_TRUE(worker.quiesce_host_uses());
    EXPECT_EQ(g_events, events);
    EXPECT_EQ(std::count(events.begin(), events.end(), "host-drain"), 2);
    EXPECT_EQ(std::count(events.begin(), events.end(), "finalize0"), 0);
    // The fake runtime has no owner-reset entry. Dispose only its test ledger;
    // production keeps it until explicit unmap and successful owner teardown.
    worker.native_runs_.clear();
    worker.host_ddr_mappings_.clear();
    worker.device_ctx_ = nullptr;
    worker.finalize();
}

TEST(ChipRunLaneTest, TerminalHostRecoveryDrainsAnUnobservedRunWithoutResettingMappings) {
    ChipWorker worker;
    prime_worker(worker);
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    ChipRun run = submit(*worker.run_lane_, 101, 0);
    worker.host_ddr_mappings_.emplace(0x1000, ChipWorker::HostDdrMapping{64, 0x2000, 1});
    EXPECT_FALSE(worker.quiesce_host_uses());
    EXPECT_TRUE(run.done());
    EXPECT_TRUE(worker.native_runs_.empty());
    EXPECT_EQ(worker.host_ddr_mappings_.size(), 1u);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    worker.host_ddr_mappings_.clear();
    worker.finalize();
}

TEST(ChipRunLaneTest, TerminalHostRecoveryRefusesBorrowedContexts) {
    ChipWorker worker;
    prime_worker(worker);
    worker.execution_environment_ = ChipWorker::ExecutionEnvironment{static_cast<uint64_t>(getpid()), 1, 1, 0, true};
    EXPECT_THROW(worker.quiesce_host_uses(), std::runtime_error);
    EXPECT_FALSE(worker.native_runs_closing_);
    worker.execution_environment_.reset();
    worker.finalize();
}

TEST(ChipRunLaneTest, TerminalHostRecoveryRetainsUnstoppedCcuResources) {
    ChipWorker worker;
    prime_worker(worker);
    worker.unstopped_ccu_runs_.emplace(1, 2, 3);
    EXPECT_THROW(worker.quiesce_host_uses(), std::runtime_error);
    // Pending stops block cleanup without permanently poisoning later teardown.
    EXPECT_FALSE(worker.ccu_cleanup_unconfirmed_);
    EXPECT_FALSE(worker.host_uses_quiesced_);
    EXPECT_FALSE(worker.native_runs_closing_);
    EXPECT_EQ(worker.unstopped_ccu_runs_.size(), 1u);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(worker.unstopped_ccu_runs_.size(), 1u);
    // The fake has no live CCU backend; clear only its retained test ledger.
    worker.unstopped_ccu_runs_.clear();
    worker.finalize();
}

TEST(ChipRunLaneTest, ReleaseProofBelongsToOneContextAndStorageAndIsConsumedOnce) {
    std::array<unsigned char, kNativeRunPrepareReleaseBytes> storage{};
    int owner, other;
    EXPECT_FALSE(reset_native_run_storage(storage.data(), storage.size() - 1));
    EXPECT_FALSE(consume_released_preparation(storage.data(), storage.size(), &owner));
    publish_released_preparation(storage.data(), &owner);
    auto copy = storage;
    EXPECT_FALSE(consume_released_preparation(copy.data(), copy.size(), &owner));
    EXPECT_FALSE(consume_released_preparation(storage.data(), storage.size(), &other));
    EXPECT_FALSE(consume_released_preparation(storage.data(), storage.size() - 1, &owner));
    EXPECT_TRUE(consume_released_preparation(storage.data(), storage.size(), &owner));
    EXPECT_FALSE(consume_released_preparation(storage.data(), storage.size(), &owner));
    EXPECT_EQ(storage, decltype(storage){});
    EXPECT_FALSE(consume_released_preparation(nullptr, storage.size(), &owner));
}

TEST(ChipRunLaneTest, PreparingStoragePreservesLiveAndUnknownTags) {
    for (const uint64_t tag : {kNativeRunContextMagic, kNativeRunContextRetainedMagic, UINT64_C(23)}) {
        NativeRunRelease storage{tag, nullptr, nullptr};
        EXPECT_FALSE(reset_native_run_storage(&storage, sizeof(storage)));
        EXPECT_EQ(storage.magic, tag);
    }
}

namespace {

// The parent's waiter owns the lane mutex until after the child exits.
int fork_with_lane_locked(ChipRun &run, const std::function<void()> &child_operation) {
    {
        std::lock_guard<std::mutex> lk(g_wait_mu);
        g_release_wait = false;
    }
    std::exception_ptr wait_error;
    std::thread waiter([&] {
        try {
            (void)run.wait_until(ChipRun::Deadline::max());
        } catch (...) {
            wait_error = std::current_exception();
        }
    });
    bool entered = false;
    {
        std::unique_lock<std::mutex> lk(g_wait_mu);
        entered = g_wait_cv.wait_for(lk, std::chrono::seconds(5), [] {
            return g_wait_entered;
        });
    }
    pid_t child = -1;
    int status = -1;
    if (entered) {
        child = fork();
        if (child == 0) {
            alarm(2);
            try {
                child_operation();
                _exit(0);
            } catch (...) {
                _exit(1);
            }
        }
        if (child > 0) {
            pid_t waited;
            do {
                waited = waitpid(child, &status, 0);
            } while (waited == -1 && errno == EINTR);
            EXPECT_EQ(waited, child);
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_wait_mu);
        g_release_wait = true;
    }
    g_wait_cv.notify_all();
    waiter.join();
    EXPECT_TRUE(entered);
    EXPECT_GT(child, 0);
    EXPECT_EQ(wait_error, nullptr);
    return status;
}

void require_process_refusal(const std::function<void()> &operation) {
    try {
        operation();
    } catch (const ExecutionContextRefused &) {
        return;
    }
    throw std::runtime_error("inherited lane operation did not refuse its process");
}

}  // namespace

TEST(ChipRunLaneTest, TerminalDetachKeepsBothCompletedAndExecutingHandlesHostOnly) {
    EXPECT_EXIT(
        {
            ChipWorker worker;
            prime_worker(worker);
            ChipRunLane lane(worker);
            ChipRun completed = submit(lane, 1, 0);
            g_complete[0] = true;
            if (!completed.done()) _exit(2);
            ChipRun executing = submit(lane, 2, 1);
            const auto failure = std::make_exception_ptr(std::runtime_error("owned generation ended"));
            lane.detach_after_failed_teardown(failure);
            const auto events = g_events;
            for (ChipRun *run : {&completed, &executing}) {
                if (!run->done() || !run->lane_poisoned()) _exit(3);
                for (int retry = 0; retry != 2; ++retry) {
                    try {
                        (void)run->wait_until(ChipRun::Clock::now());
                        _exit(4);
                    } catch (const std::runtime_error &error) {
                        if (std::string(error.what()).find("owned generation ended") == std::string::npos) _exit(5);
                    }
                }
                run->abandon();
            }
            if (events != g_events) _exit(6);
            _exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

TEST(ChipRunLaneTest, ForkedHandlesRefuseBeforeTakingAnInheritedMutex) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun completed = submit(lane, 1, 0);
    g_complete[0] = true;
    ASSERT_TRUE(completed.done());
    ChipRun run = submit(lane, 2, 0);
    const int status = fork_with_lane_locked(run, [&] {
        const auto events = g_events;
        for (ChipRun *handle : {&run, &completed}) {
            require_process_refusal([&] {
                (void)handle->done();
            });
            require_process_refusal([&] {
                (void)handle->wait_until(ChipRun::Clock::now());
            });
            require_process_refusal([&] {
                handle->activate();
            });
            require_process_refusal([&] {
                handle->abandon();
            });
            require_process_refusal([&] {
                (void)handle->launched();
            });
            require_process_refusal([&] {
                (void)handle->lane_poisoned();
            });
            require_process_refusal([&] {
                (void)handle->preparation_disposition();
            });
        }
        if (events != g_events) throw std::runtime_error("child entered the runtime");
    });
    ASSERT_TRUE(WIFEXITED(status)) << "child status=" << status;
    EXPECT_EQ(WEXITSTATUS(status), 0);
    EXPECT_TRUE(run.done());
    ChipRun next = submit(lane, 3, 0);
    g_complete[0] = true;
    EXPECT_TRUE(next.done());
}

TEST(ChipRunLaneTest, ForkedLaneRefusesBeforeTakingAnInheritedMutex) {
    ChipWorker worker;
    prime_worker(worker);
    auto lane = std::make_unique<ChipRunLane>(worker);
    ChipRun run = submit(*lane, 1, 0);
    const int status = fork_with_lane_locked(run, [&] {
        const auto events = g_events;
        require_process_refusal([&] {
            (void)submit(*lane, 2, 1);
        });
        require_process_refusal([&] {
            (void)lane->submit(1, ChipStorageTaskArgs{}, CallConfig{});
        });
        require_process_refusal([&] {
            lane->drain();
        });
        require_process_refusal([&] {
            lane->close();
        });
        require_process_refusal([&] {
            (void)lane->poisoned();
        });
        lane->stop_admission();
        lane.reset();
        if (events != g_events) throw std::runtime_error("child entered the runtime");
    });
    ASSERT_TRUE(WIFEXITED(status)) << "child status=" << status;
    EXPECT_EQ(WEXITSTATUS(status), 0);
    ChipRun next = submit(*lane, 2, 0);
    g_complete[0] = true;
    EXPECT_TRUE(next.done());
}

TEST(ChipRunLaneTest, ForkedWorkerDestructionDoesNotDetachAnInheritedLane) {
    auto worker = std::make_unique<ChipWorker>();
    prime_worker(*worker);
    worker->execution_environment_ = ChipWorker::ExecutionEnvironment{static_cast<uint64_t>(getpid()), 1, 1, 0, false};
    worker->run_lane_ = std::make_unique<ChipRunLane>(*worker);
    ChipRun run = submit(*worker->run_lane_, 1, 0);
    const int status = fork_with_lane_locked(run, [&] {
        const auto events = g_events;
        worker.reset();
        require_process_refusal([&] {
            (void)run.done();
        });
        if (events != g_events) throw std::runtime_error("child entered the runtime");
    });
    ASSERT_TRUE(WIFEXITED(status)) << "child status=" << status;
    EXPECT_EQ(WEXITSTATUS(status), 0);
    EXPECT_TRUE(run.done());
    EXPECT_TRUE(worker->execution_environment_.has_value());
    ChipRun next = submit(*worker->run_lane_, 2, 0);
    g_complete[0] = true;
    EXPECT_TRUE(next.done());
    worker->finalize();
}

TEST(ChipRunLaneTest, NativeSubmissionPinsTheNativeWorkerUntilCancellation) {
    auto worker = std::make_shared<ChipWorker>();
    prime_worker(*worker);
    worker->validate_caller_stream_fn_ = [](void *, void *) {
        return 0;
    };
    worker->launch_run_on_stream_fn_ = [](void *, void *, void *, void *) {
        return 0;
    };
    std::weak_ptr<ChipWorker> observed = worker;
    auto token = worker->prepare_chip_submission(
        1, CallArgumentSnapshot(ChipStorageTaskArgs{}), CallConfig{}, reinterpret_cast<void *>(1)
    );
    worker.reset();
    EXPECT_FALSE(observed.expired());
    std::thread queue([token = std::move(token), observed] {
        EXPECT_TRUE(token->cancel(std::make_exception_ptr(RunPreparationRefused("cancelled"))));
        EXPECT_FALSE(observed.expired());
        token->retire();
    });
    queue.join();
    EXPECT_TRUE(observed.expired());
    EXPECT_TRUE(g_events.empty());
}

TEST(ChipRunLaneTest, CallerOwnedRunLeavesItsSlotAvailableForEagerExecution) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    ChipRun model;
    worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), model);
    EXPECT_THROW(model.activate(), std::logic_error);
    EXPECT_THROW(model.abandon(), std::logic_error);
    const auto recorded = model.runtime_buffer_addr();
    EXPECT_NE(recorded, 0u);
    const auto before = g_events;
    std::optional<ChipRun> eager;
    try {
        eager.emplace(worker->submit_chip_run(1, device_args(), CallConfig{}));
    } catch (const std::exception &error) {
        ADD_FAILURE() << error.what();
    }
    if (eager) {
        EXPECT_NE(eager->runtime_buffer_addr(), 0u);
        EXPECT_NE(eager->runtime_buffer_addr(), recorded);
        EXPECT_EQ(model.runtime_buffer_addr(), recorded);
        g_complete[0] = true;
        EXPECT_TRUE(eager->wait_until(ChipRun::Clock::now()));
        EXPECT_EQ(eager->runtime_buffer_addr(), 0u);
        EXPECT_EQ(model.runtime_buffer_addr(), recorded);
        EXPECT_EQ(g_polled_slots, (std::vector<uint32_t>{0, 0}));
        EXPECT_EQ(
            std::vector<std::string>(g_events.begin() + before.size(), g_events.end()),
            (std::vector<std::string>{"prepare0", "launch0", "wait0", "finalize0"})
        );
        EXPECT_FALSE(model.done());
        EXPECT_EQ(g_caller_owned_loans.size(), 1);
    }
    expect_last_use_notification(model, [&] {
        model.finalize_after_last_use();
    });
    EXPECT_TRUE(model.done());
    EXPECT_EQ(model.runtime_buffer_addr(), 0u);
    worker->finalize();
    EXPECT_EQ(model.runtime_buffer_addr(), 0u);
}

TEST(ChipRunLaneTest, FullLiveGrantBesideRetainedModelsRefusesWithoutProgress) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    ChipRun a;
    worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), a);
    ChipRun b;
    worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), b);
    auto first = worker->submit_chip_run(1, device_args(), CallConfig{});
    auto second = worker->run_lane_->submit(
        1, device_args(), CallConfig{}, PipelineSlotLease{1, 0, 1}, 100, 100, nullptr, 0, true
    );
    const auto before = g_events;
    EXPECT_THROW(worker->submit_chip_run(1, device_args(), CallConfig{}), RunPreparationRefused);
    EXPECT_EQ(g_events, before);
    EXPECT_EQ(g_poll_count, 0);
    EXPECT_EQ(g_completion_wait_count, 0);
    EXPECT_EQ(g_span_borrows.size() + g_caller_owned_loans.size(), 4);
    EXPECT_FALSE(a.done());
    EXPECT_FALSE(b.done());
    g_complete[0] = true;
    EXPECT_TRUE(first.wait_until(ChipRun::Deadline::max()));
    g_complete[1] = true;
    EXPECT_TRUE(second.wait_until(ChipRun::Deadline::max()));
    EXPECT_EQ(g_caller_owned_loans.size(), 2);
    a.finalize_after_last_use();
    EXPECT_TRUE(a.done());
    EXPECT_FALSE(b.done());
    EXPECT_EQ(g_caller_owned_loans.size(), 1);
    b.finalize_after_last_use();
    EXPECT_TRUE(b.done());
    EXPECT_TRUE(g_span_borrows.empty());
    worker->finalize();
}

TEST(ChipRunLaneTest, FailedCallerOwnedSubmitPreservesItsSlotUntilFinalization) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    ChipRun pending;
    g_launch_rc[0] = -8;
    EXPECT_THROW(
        worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), pending),
        std::runtime_error
    );
    const auto before = g_events;
    EXPECT_THROW(worker->submit_chip_run(1, device_args(), CallConfig{}), RunPreparationRefused);
    std::optional<ChipRun> leased;
    try {
        leased.emplace(worker->run_lane_->submit(
            1, device_args(), CallConfig{}, PipelineSlotLease{1, 0, 1}, 100, 100, nullptr, 0, true
        ));
    } catch (const RunPreparationRefused &) {}
    EXPECT_FALSE(leased.has_value());
    EXPECT_EQ(g_events, before);
    EXPECT_EQ(g_span_borrows.size(), 1);
    if (leased) leased->abandon();
    pending.finalize_after_last_use();
    worker->finalize();
}

TEST(ChipRunLaneTest, LargerGrantSelectsOrdinaryJoinAfterMultipleRetainedModels) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker, 4);
    worker->supports_joined_native_launch_fn_ = [](void *) {
        return 1;
    };
    worker->launch_run_joined_fn_ = [](void *, void *runtime, void *predecessor) {
        g_events.push_back("join" + std::to_string(slot_of(runtime)) + "_after" + std::to_string(slot_of(predecessor)));
        return 0;
    };
    ChipRun a;
    worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), a);
    ChipRun b;
    worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), b);
    const auto before = g_events;
    std::optional<ChipRun> first;
    try {
        first.emplace(worker->submit_chip_run(1, device_args(), CallConfig{}));
    } catch (const std::exception &error) {
        ADD_FAILURE() << error.what();
    }
    if (first) {
        auto second = worker->run_lane_->submit(
            1, device_args(), CallConfig{}, PipelineSlotLease{3, 0, 1}, 200, 200, nullptr, 0, true
        );
        second.activate();
        EXPECT_TRUE(second.launched());
        EXPECT_EQ(
            std::vector<std::string>(g_events.begin() + before.size(), g_events.end()),
            (std::vector<std::string>{"prepare0", "launch0", "prepare3", "join3_after0"})
        );
        g_complete[0] = true;
        g_complete[3] = true;
        EXPECT_TRUE(second.wait_until(ChipRun::Clock::now()));
        EXPECT_TRUE(first->wait_until(ChipRun::Clock::now()));
        for (auto slot : g_polled_slots)
            EXPECT_TRUE(slot == 0 || slot == 3);
        EXPECT_EQ(g_caller_owned_loans.size(), 2);
        EXPECT_FALSE(a.done());
        EXPECT_FALSE(b.done());
        auto c = worker->submit_chip_run(1, device_args(), CallConfig{});
        auto d = worker->run_lane_->submit(
            1, device_args(), CallConfig{}, PipelineSlotLease{3, 0, 2}, 300, 300, nullptr, 0, true
        );
        auto e = worker->run_lane_->submit(
            1, device_args(), CallConfig{}, PipelineSlotLease{1, 0, 3}, 301, 301, nullptr, 0, true
        );
        auto f = worker->run_lane_->submit(
            1, device_args(), CallConfig{}, PipelineSlotLease{2, 0, 4}, 302, 302, nullptr, 0, true
        );
        const auto full_before = g_events;
        EXPECT_THROW(worker->submit_chip_run(1, device_args(), CallConfig{}), RunPreparationRefused);
        EXPECT_EQ(g_events, full_before);
        EXPECT_EQ(g_span_borrows.size() + g_caller_owned_loans.size(), 6);
        g_complete[0] = true;
        g_complete[3] = true;
        EXPECT_TRUE(c.wait_until(ChipRun::Clock::now()));
        EXPECT_TRUE(d.wait_until(ChipRun::Clock::now()));
        g_complete[1] = true;
        g_complete[2] = true;
        EXPECT_TRUE(e.wait_until(ChipRun::Clock::now()));
        EXPECT_TRUE(f.wait_until(ChipRun::Clock::now()));
        EXPECT_EQ(g_caller_owned_loans.size(), 2);
    }
    a.finalize_after_last_use();
    b.finalize_after_last_use();
    worker->finalize();
}

TEST(ChipRunLaneTest, CallerOwnedRunFinalizedDuringCreditWaitRechecksTheExecutingHead) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    static int context;
    worker->run_lane_.reset();
    worker->device_ctx_ = &context;
    static std::atomic<uint64_t> generation{1};
    generation.store(1);
    worker->finalize_run_fn_ = [](void *ctx, void *runtime, char *detail, size_t capacity) {
        const int rc = finalize_run(ctx, runtime, detail, capacity);
        if (rc == 0 && generation.load() == 1) generation.fetch_add(1);
        return rc;
    };
    worker->credit_generation_fn_ = [](void *) -> uint64_t {
        return generation.load();
    };
    worker->credit_wait_fn_ = [](void *, uint64_t seen, int32_t) {
        EXPECT_EQ(seen, 1);
        std::unique_lock<std::mutex> lock(g_wait_mu);
        g_wait_entered = true;
        g_wait_cv.notify_all();
        g_wait_cv.wait(lock, [] {
            return g_release_wait;
        });
        return generation.load() != seen ? 1 : 0;
    };
    worker->run_lane_ = std::make_unique<ChipRunLane>(*worker);
    ChipRun model;
    worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), model);
    g_launch_rc[0] = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    auto eager = worker->submit_chip_run(1, device_args(), CallConfig{});
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_wait_entered = false;
        g_release_wait = false;
    }
    bool completed = false;
    std::exception_ptr error;
    std::thread waiter([&] {
        try {
            completed = eager.wait_until(ChipRun::Deadline::max());
        } catch (...) {
            error = std::current_exception();
        }
    });
    struct ReleaseAndJoin {
        std::thread &waiter;
        ~ReleaseAndJoin() {
            if (!waiter.joinable()) return;
            {
                std::lock_guard<std::mutex> lock(g_wait_mu);
                g_release_wait = true;
            }
            g_wait_cv.notify_all();
            waiter.join();
        }
    } cleanup{waiter};
    bool entered;
    {
        std::unique_lock<std::mutex> lock(g_wait_mu);
        entered = g_wait_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return g_wait_entered;
        });
    }
    if (entered) {
        // Real checked release takes lane.mu while the actual credit callback
        // is parked outside it, removing the physical model prefix.
        model.finalize_after_last_use();
        EXPECT_TRUE(model.done());
    }
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_launch_rc[0] = 0;
        g_release_wait = true;
    }
    g_wait_cv.notify_all();
    waiter.join();
    EXPECT_TRUE(entered);
    EXPECT_EQ(error, nullptr);
    EXPECT_TRUE(completed);
    EXPECT_EQ(generation.load(), 2);
    EXPECT_EQ(g_completion_waited_slots, (std::vector<uint32_t>{0}));
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 2);
    if (!entered) model.finalize_after_last_use();
    worker->device_ctx_ = nullptr;
    worker->finalize();
}

namespace {
NativeSubmissionRef origin_ref(const std::shared_ptr<NativeSubmissionState> &state) {
    auto *holder = new NativeSubmissionCapsule(state);
    NativeSubmissionRef result(holder->api);
    NativeSubmissionCapsule::release(holder);
    return result;
}

struct AclNoticeTransport {
    struct Registration {
        void (*callback)(void *);
        void *cookie;
        void notify() const { callback(cookie); }
    };
    void *active_model;
    uint32_t capture_status{1};
    int registration_rc{0};
    bool hold_query{false};
    std::vector<Registration> registrations;
};

AclNoticeTransport *acl_notice_transport = nullptr;

void bind_acl_notice_transport(ChipWorker &worker, AclNoticeTransport &transport) {
    acl_notice_transport = &transport;
    worker.acl_capture_info_fn_ = [](void *stream, void *status, void **model) {
        if (stream == nullptr) return -1;
        if (acl_notice_transport->hold_query) {
            std::unique_lock<std::mutex> lock(g_wait_mu);
            g_wait_entered = true;
            g_wait_cv.notify_all();
            g_wait_cv.wait(lock, [] {
                return g_release_wait;
            });
        }
        std::memcpy(status, &acl_notice_transport->capture_status, sizeof(uint32_t));
        *model = acl_notice_transport->active_model;
        return 0;
    };
    worker.acl_model_destroy_register_fn_ = [](void *model, void (*callback)(void *), void *cookie) {
        if (model != acl_notice_transport->active_model) return -1;
        acl_notice_transport->registrations.push_back({callback, cookie});
        return acl_notice_transport->registration_rc;
    };
}

std::shared_ptr<NativeSubmissionState>
capture_origin(const std::shared_ptr<ChipWorker> &worker, const CallArgumentSnapshot &values) {
    return worker->prepare_chip_submission(1, values, CallConfig{}, reinterpret_cast<void *>(1));
}

class JoinedFrameworkRetirementTest : public ::testing::Test {
protected:
    void SetUp() override {
        prime_capture_worker(*worker);
        enable_framework_transfer(*worker);
        worker->supports_joined_native_launch_fn_ = supports_successor;
        first = worker->submit_chip_run(1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1));
        second = capture_origin(worker, CallArgumentSnapshot(device_args()));
        second->claim_framework();
        second->submit();
        ASSERT_EQ(g_events, (std::vector<std::string>{"prepare0", "stream_launch0", "prepare1", "stream_launch1"}));
        ASSERT_EQ(g_span_borrows.size(), 2u);
    }

    void TearDown() override { worker->finalize(); }

    std::shared_ptr<ChipWorker> worker = std::make_shared<ChipWorker>();
    ChipRun first;
    std::shared_ptr<NativeSubmissionState> second;
};
}  // namespace

TEST_F(JoinedFrameworkRetirementTest, FiniteRetirementDefersTheFirstPredecessorPollFailure) {
    g_polled_slots.clear();
    g_poll_rc[0] = -908;
    const auto deadline = ChipRun::Clock::now() + std::chrono::milliseconds(20);
    EXPECT_FALSE(second->retire_framework(true, deadline));
    EXPECT_GE(ChipRun::Clock::now(), deadline);
    EXPECT_EQ(g_polled_slots, (std::vector<uint32_t>{0}));
    EXPECT_FALSE(second->framework_transferred());
    EXPECT_EQ(g_span_borrows.size(), 2u);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 0);

    try {
        first.wait_until(ChipRun::Deadline::max());
        ADD_FAILURE() << "predecessor poll error was lost";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("-908"), std::string::npos);
    }
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 1);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
    g_complete[1] = true;
    EXPECT_TRUE(second->retire_framework(true, ChipRun::Clock::now() + std::chrono::seconds(1)));
    EXPECT_TRUE(second->framework_transferred());
    EXPECT_TRUE(g_span_borrows.empty());
}

namespace {
template <typename Query>
std::future<bool> query_while_predecessor_observes(ChipRun &first, Query query) {
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_wait_entered = false;
        g_release_wait = false;
    }
    auto observer = std::async(std::launch::async, [&] {
        return first.wait_until(ChipRun::Deadline::max());
    });
    {
        std::unique_lock<std::mutex> lock(g_wait_mu);
        EXPECT_TRUE(g_wait_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return g_wait_entered;
        }));
    }
    auto reader = std::async(std::launch::async, query);
    const auto status = reader.wait_for(std::chrono::seconds(5));
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_release_wait = true;
    }
    g_wait_cv.notify_all();
    EXPECT_EQ(status, std::future_status::ready);
    reader.get();
    return observer;
}
}  // namespace

TEST_F(JoinedFrameworkRetirementTest, FiniteRetirementReturnsWhilePredecessorHoldsLane) {
    g_complete[0] = true;
    auto observer = query_while_predecessor_observes(first, [&] {
        const auto deadline = ChipRun::Clock::now() + std::chrono::milliseconds(20);
        EXPECT_FALSE(second->retire_framework(true, deadline));
        EXPECT_GE(ChipRun::Clock::now(), deadline);
    });
    EXPECT_TRUE(observer.get());
    EXPECT_FALSE(second->framework_transferred());
    g_complete[1] = true;
    EXPECT_TRUE(second->retire_framework(false, ChipRun::Clock::now()));
    EXPECT_TRUE(second->framework_transferred());
    EXPECT_TRUE(g_span_borrows.empty());
}

TEST(ChipRunLaneTest, FrameworkReleaseFactsSurviveTransferErrorWhilePredecessorHoldsLane) {
    ChipWorker worker;
    prime_capture_worker(worker);
    enable_framework_transfer(worker);
    worker.supports_joined_native_launch_fn_ = supports_successor;
    auto *stream = reinterpret_cast<void *>(1);
    auto first = worker.submit_chip_run(1, device_args(), CallConfig{}, nullptr, 0, stream);
    auto second = worker.submit_chip_run(2, device_args(), CallConfig{}, nullptr, 0, stream, nullptr, true);
    g_complete[0] = g_complete[1] = true;
    framework_transfer_rc = -907;
    try {
        (void)second.retire_framework(true, ChipRun::Clock::now());
        ADD_FAILURE() << "transfer did not report its original error";
    } catch (const std::runtime_error &error) {
        ASSERT_TRUE(first.execution_ended());
        // The predecessor takes the lane between the transfer verdict and the
        // two queries used by the submission's error handler.
        auto observer = query_while_predecessor_observes(first, [&] {
            EXPECT_TRUE(second.framework_transferred());
            EXPECT_FALSE(second.owner_recovery_required());
            EXPECT_NE(std::string(error.what()).find("-907"), std::string::npos);
        });
        EXPECT_THROW(observer.get(), std::runtime_error);
    }
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "transfer1"), 1);
    EXPECT_TRUE(g_span_borrows.empty());
    EXPECT_THROW(worker.close_chip_run_lane(), std::runtime_error);
    worker.finalize();
}

TEST_F(JoinedFrameworkRetirementTest, ExplicitWaitPublishesReleaseBeforePredecessorObservation) {
    g_complete[0] = g_complete[1] = true;
    ASSERT_TRUE(second->wait_framework_until(ChipRun::Clock::now()));
    ASSERT_TRUE(first.execution_ended());
    auto observer = query_while_predecessor_observes(first, [&] {
        EXPECT_FALSE(second->owner_recovery_required());
        EXPECT_FALSE(second->framework_transferred());
    });
    EXPECT_TRUE(observer.get());
    EXPECT_TRUE(g_span_borrows.empty());
}

TEST(ChipRunLaneTest, KernelOperatorRequiresConfirmedStreamFailureModeBeforeQueueOwnership) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    enable_framework_transfer(*worker);
    worker->validate_kernel_operator_fn_ = [](void *, void *stream) -> int {
        EXPECT_EQ(stream, reinterpret_cast<void *>(1));
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    };
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    EXPECT_THROW(state->claim_framework(), RunPreparationRefused);
    EXPECT_FALSE(state->framework_claimed());
    EXPECT_TRUE(g_events.empty());
    EXPECT_TRUE(state->cancel(std::make_exception_ptr(RunPreparationRefused("refused"))));
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, FrameworkSubmitWithoutAPublishedRunCanRecoverItsPartialLaunchAtLaneClose) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker, 1);
    enable_framework_transfer(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    state->claim_framework();
    EXPECT_FALSE(state->framework_submit_failed());
    g_launch_rc[0] = -6;
    EXPECT_THROW(origin_ref(state).submit(), std::runtime_error);
    ASSERT_TRUE(state->framework_submit_failed());
    EXPECT_THROW(state->retire_framework(true, ChipRun::Clock::now()), std::runtime_error);
    EXPECT_EQ(worker->native_runs_.size(), 1u);
    EXPECT_EQ(g_span_borrows.size(), 1u);

    g_launch_rc[0] = 0;
    worker->close_chip_run_lane(false);
    EXPECT_TRUE(worker->native_runs_.empty());
    EXPECT_TRUE(g_span_borrows.empty());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
    state->retire();
    EXPECT_FALSE(state->framework_submit_failed());
    worker->finalize();
}

TEST(ChipRunLaneTest, WorkerTeardownDoesNotObserveAFrameworkLaunchFailureWithCompletionProof) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker, 1);
    enable_framework_transfer(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    state->claim_framework();
    g_launch_rc[0] = -6;
    g_poll_completes_after = 1;
    EXPECT_THROW(origin_ref(state).submit(), std::runtime_error);
    ASSERT_TRUE(state->framework_submit_failed());
    ASSERT_EQ(g_poll_count, 1u);
    worker->finalize_run_fn_ = finalize_with_transient_failure;
    g_finalize_rc[0] = -99;
    EXPECT_THROW(worker->finalize(), std::runtime_error);
    EXPECT_EQ(worker->native_runs_.size(), 1u);
    EXPECT_EQ(g_span_borrows.size(), 1u);
    worker->finalize();
    EXPECT_TRUE(worker->native_runs_.empty());
    EXPECT_TRUE(g_span_borrows.empty());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 0);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 2);
}

TEST(ChipRunLaneTest, FrameworkCallbackPreflightRefusalNeedsNoLaneRecovery) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    enable_framework_transfer(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    state->claim_framework();
    worker->validate_kernel_operator_fn_ = [](void *, void *) -> int {
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    };
    EXPECT_THROW(state->submit(), RunPreparationRefused);
    EXPECT_FALSE(state->framework_submit_failed());
    EXPECT_FALSE(state->framework_cancelled());
    EXPECT_THROW(state->retire_framework(true, ChipRun::Clock::now()), RunPreparationRefused);
    EXPECT_TRUE(g_events.empty());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, DroppingTheLastQueueReferenceCancelsOnlyAnUnsubmittedFrameworkToken) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    enable_framework_transfer(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    state->claim_framework();
    {
        auto reference = origin_ref(state);
        EXPECT_THROW(origin_ref(state), std::logic_error);
        { auto transient = reference; }
        EXPECT_FALSE(state->retire_framework(true, ChipRun::Clock::now()));
        std::thread queue([](NativeSubmissionRef) {}, std::move(reference));
        queue.join();
    }
    EXPECT_THROW(state->retire_framework(true, ChipRun::Clock::now()), RunPreparationRefused);
    EXPECT_THROW(state->wait_framework_until(ChipRun::Clock::now()), RunPreparationRefused);
    EXPECT_THROW(state->submit(), std::logic_error);
    EXPECT_FALSE(state->framework_submit_failed());
    EXPECT_TRUE(state->framework_cancelled());
    EXPECT_FALSE(state->framework_transferred());
    EXPECT_TRUE(g_events.empty());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, DroppingPublicCapsulesLeavesTheOriginalSubmissionAvailable) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    enable_framework_transfer(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    origin_ref(state);
    origin_ref(state);
    EXPECT_FALSE(state->done());
    EXPECT_TRUE(state->cancel(std::make_exception_ptr(RunPreparationRefused("cancelled"))));
    EXPECT_FALSE(state->framework_cancelled());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, SharedOriginFrameworkClaimUsesTheSameQueueAndPhysicalTransfer) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    enable_framework_transfer(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    state->claim_framework();
    EXPECT_TRUE(state->framework_claimed());
    int started = 1;
    EXPECT_THROW(state->register_model_destroy_notice(started), std::runtime_error);
    EXPECT_FALSE(started);
    EXPECT_TRUE(g_events.empty());
    origin_ref(state).submit();
    EXPECT_THROW(state->done(), std::logic_error);
    EXPECT_FALSE(state->framework_submit_failed());
    EXPECT_FALSE(state->retire_framework(false, ChipRun::Clock::now()));
    g_complete[0] = true;
    EXPECT_TRUE(state->retire_framework(false, ChipRun::Clock::now()));
    EXPECT_TRUE(state->framework_transferred());
    EXPECT_TRUE(worker->native_runs_.empty());
    EXPECT_EQ(g_completion_wait_count, 0);
    EXPECT_EQ(g_events.back(), "transfer0");
    state->retire();
    worker->finalize();
    EXPECT_EQ(g_completion_wait_count, 0);
    EXPECT_TRUE(g_observation_slots.empty());
}

TEST(ChipRunLaneTest, SharedOriginCaptureRegistrationCannotBeClaimedByTheEagerObserver) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    enable_framework_transfer(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int started = 0;
    state->register_model_destroy_notice(started);
    ASSERT_EQ(started, 1);
    EXPECT_THROW(state->claim_framework(), RunPreparationRefused);
    EXPECT_FALSE(state->framework_claimed());
    auto reference = origin_ref(state);
    reference.submit();
    EXPECT_FALSE(state->done());
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    state->release_model_resources();
    EXPECT_TRUE(state->done());
    EXPECT_FALSE(state->framework_transferred());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, HostSnapshotChecksOriginalAddressesBeforeDetachingInputs) {
    uint32_t words[4]{};
    for (bool reverse : {false, true}) {
        ChipStorageTaskArgs args;
        const uint32_t shape[] = {2};
        auto input = make_tensor_external(words, shape, 1, DataType::UINT32, AddressSpace::HOST, TensorTransfer::NONE);
        input.start_offset = 1;
        input.buffer.size = sizeof(words);
        auto writer =
            make_tensor_external(words + 2, shape, 1, DataType::UINT32, AddressSpace::HOST, TensorTransfer::NONE);
        writer.tag = TensorArgType::OUTPUT_EXISTING;
        args.add_tensor(reverse ? writer : input);
        args.add_tensor(reverse ? input : writer);
        EXPECT_THROW((void)CallArgumentSnapshot(args), std::invalid_argument);
        args.tensor(reverse ? 0 : 1).tag = TensorArgType::INPUT;
        EXPECT_NO_THROW((void)CallArgumentSnapshot(args));
        args.tensor(reverse ? 0 : 1).tag = TensorArgType::INOUT;
        args.tensor(reverse ? 1 : 0).start_offset = 0;
        EXPECT_NO_THROW((void)CallArgumentSnapshot(args));
    }
}

TEST(ChipRunLaneTest, OriginStateOwnsTheHostSnapshotBeforeLateRegistration) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    std::shared_ptr<NativeSubmissionState> state;
    {
        int32_t controls[] = {99, 7, 11, 13};
        ChipStorageTaskArgs args{};
        ChipTensor host{};
        host.buffer.addr = reinterpret_cast<uintptr_t>(controls);
        host.buffer.size = sizeof(controls);
        host.shapes[0] = 2;
        host.strides[0] = 2;
        host.start_offset = 1;
        host.ndims = 1;
        host.dtype = DataType::INT32;
        host.address_space = AddressSpace::HOST;
        host.transfer = TensorTransfer::NONE;
        args.add_tensor(host);
        args.add_scalar(41);
        state = capture_origin(worker, CallArgumentSnapshot(args));
        controls[1] = 19;
        args.scalars_[0] = 22;
        EXPECT_TRUE(g_events.empty());
    }
    auto reference = origin_ref(state);
    int started = 0;
    state->register_model_destroy_notice(started);
    ASSERT_TRUE(started);
    EXPECT_EQ(g_prepare_count[0], 0);
    reference.submit();
    EXPECT_EQ(g_host_controls[0], (std::array<int32_t, 2>{7, 13}));
    EXPECT_EQ(g_control_scalars[0], 41);
    EXPECT_EQ(g_prepare_count[0], 1);
    EXPECT_EQ(worker->native_runs_.size(), 1u);
    EXPECT_FALSE(state->done());
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    state->release_model_resources();
    EXPECT_TRUE(state->done());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginCapsuleViewsShareOneRegistrationAndTheOriginalRun) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    auto first = origin_ref(state);
    auto second = origin_ref(state);
    int started = 0;
    state->register_model_destroy_notice(started);
    ASSERT_TRUE(started);
    int duplicate_started = 1;
    EXPECT_THROW(state->register_model_destroy_notice(duplicate_started), std::runtime_error);
    EXPECT_FALSE(duplicate_started);
    EXPECT_TRUE(worker->native_runs_.empty());
    EXPECT_TRUE(g_events.empty());
    first.submit();
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch0"), 1);
    EXPECT_THROW(second.submit(), std::runtime_error);
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    state->release_model_resources();
    state->release_model_resources();
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
    EXPECT_TRUE(g_span_borrows.empty());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, ModelRegistrationRejectsWritableHostArgumentsBeforePreparingARun) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    auto args = device_args();
    args.tensor(0).address_space = AddressSpace::HOST;
    args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;
    auto state = capture_origin(worker, CallArgumentSnapshot(args));
    int started = 1;
    EXPECT_THROW(state->register_model_destroy_notice(started), RunPreparationRefused);
    EXPECT_FALSE(started);
    EXPECT_TRUE(g_events.empty());
    EXPECT_TRUE(state->release_model_resources());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginModelQueryRefusalConsumesTheTokenAndStillAllowsCheckedCancellation) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    auto reference = origin_ref(state);
    int started = 0;
    state->register_model_destroy_notice(started);
    notice.capture_status = 0;
    EXPECT_THROW(reference.submit(), std::runtime_error);
    notice.capture_status = 1;
    EXPECT_THROW(reference.submit(), std::runtime_error);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch0"), 0);
    EXPECT_FALSE(state->done());
    EXPECT_FALSE(state->wait_until(ChipRun::Clock::now()));
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    EXPECT_FALSE(state->wait_until(ChipRun::Clock::now()));
    state->release_model_resources();
    EXPECT_TRUE(state->done());
    EXPECT_THROW(state->wait_until(ChipRun::Clock::now()), RunPreparationRefused);
    EXPECT_TRUE(worker->native_runs_.empty());
    EXPECT_TRUE(g_span_borrows.empty());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, ModelSubmitContextRefusalIsTerminalAfterCheckedRelease) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    worker->device_ctx_ = &model;
    worker->validate_execution_context_fn_ = validate_context;
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int started = 0;
    state->register_model_destroy_notice(started);
    ASSERT_EQ(notice.registrations.size(), 1u);

    // Registration succeeded on the owner. The queue callback runs in the
    // wrong context, before any device work can be published.
    g_context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_THROW(state->submit(), RunPreparationRefused);
    g_context_rc = 0;
    EXPECT_TRUE(g_events.empty());
    EXPECT_FALSE(state->wait_until(ChipRun::Clock::now()));
    notice.registrations.front().notify();
    EXPECT_FALSE(state->done());
    EXPECT_FALSE(state->release_model_resources());
    EXPECT_TRUE(state->done());
    EXPECT_THROW(state->wait_until(ChipRun::Clock::now()), RunPreparationRefused);
    EXPECT_FALSE(state->owner_recovery_required());
    state->retire();
    worker->device_ctx_ = nullptr;
    worker->finalize();
}

TEST(ChipRunLaneTest, OnlyCheckedModelReleaseMayCancelAnUnsubmittedCaptureToken) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int started = 0;
    state->register_model_destroy_notice(started);
    ASSERT_EQ(notice.registrations.size(), 1u);
    EXPECT_FALSE(state->cancel(std::make_exception_ptr(RunPreparationRefused("premature cancellation"))));
    EXPECT_FALSE(state->done());
    EXPECT_THROW(state->release_model_resources(), RunPreparationRefused);
    notice.registrations.front().notify();
    EXPECT_FALSE(state->cancel(std::make_exception_ptr(RunPreparationRefused("unchecked cancellation"))));
    ASSERT_TRUE(state->release_model_resources());
    EXPECT_TRUE(state->done());
    EXPECT_THROW(state->wait_until(ChipRun::Clock::now()), RunPreparationRefused);
    EXPECT_TRUE(g_events.empty());
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginSubmittingModelQueryCannotBeCancelledOrReleaseItsResourcesEarly) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    auto reference = origin_ref(state);
    int started = 0;
    state->register_model_destroy_notice(started);
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        notice.hold_query = true;
        g_release_wait = false;
    }
    std::exception_ptr submission_error;
    std::thread queue([&] {
        try {
            reference.submit();
        } catch (...) {
            submission_error = std::current_exception();
        }
    });
    bool entered;
    {
        std::unique_lock<std::mutex> lock(g_wait_mu);
        entered = g_wait_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return g_wait_entered;
        });
    }
    EXPECT_TRUE(entered);
    if (entered) {
        EXPECT_THROW(state->release_model_resources(), std::runtime_error);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 0);
    }
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_release_wait = true;
    }
    g_wait_cv.notify_all();
    queue.join();
    EXPECT_EQ(submission_error, nullptr);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch0"), 1);
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    state->release_model_resources();
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginCleanupProgressDoesNotReplaceTheHistoricalLaunchError) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    auto reference = origin_ref(state);
    int started = 0;
    state->register_model_destroy_notice(started);
    worker->finalize_run_fn_ = [](void *, void *storage, char *, size_t) {
        g_events.push_back("finalize" + std::to_string(slot_of(storage)));
        const uint64_t tag = g_finalize_rc[0] != 0 ? kNativeRunContextMagic : 0;
        std::memcpy(storage, &tag, sizeof(tag));
        return g_finalize_rc[0];
    };
    g_launch_rc[0] = -81;
    g_finalize_rc[0] = -73;
    EXPECT_THROW(reference.submit(), std::runtime_error);
    EXPECT_THROW(state->release_model_resources(), std::runtime_error);
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    EXPECT_THROW(state->release_model_resources(), std::runtime_error);
    g_finalize_rc[0] = 0;
    EXPECT_NO_THROW(state->release_model_resources());
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch0"), 1);
    EXPECT_EQ(g_poll_count, 0);
    try {
        state->wait_until(ChipRun::Clock::now());
        FAIL() << "the original error remains observable after successful cleanup";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("-81"), std::string::npos);
        EXPECT_EQ(std::string(error.what()).find("-73"), std::string::npos);
    }
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginPrepareFailureKeepsItsActualCleanRollbackProof) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    g_prepare_rc[0] = -72;
    int started = 0;
    state->register_model_destroy_notice(started);
    EXPECT_THROW(state->submit(), std::runtime_error);
    EXPECT_TRUE(started);
    notice.registrations.front().notify();
    EXPECT_EQ(g_prepare_count[0], 1);
    EXPECT_TRUE(worker->native_runs_.empty());
    EXPECT_TRUE(g_span_borrows.empty());
    state->release_model_resources();
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginUnknownPrepareRollbackPinsTheExactNativeOwnersWithoutDestructorRetry) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    std::weak_ptr<ChipWorker> observed = worker;
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    auto reference = std::make_unique<NativeSubmissionRef>(origin_ref(state));
    g_prepare_rc[0] = -72;
    g_prepare_release_proven = false;
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    int started = 0;
    state->register_model_destroy_notice(started);
    EXPECT_THROW(state->submit(), std::runtime_error);
    EXPECT_TRUE(started);
    notice.registrations.front().notify();
    EXPECT_THROW(state->release_model_resources(), std::runtime_error);
    EXPECT_THROW(state->retire(), RunPreparationRefused);
    EXPECT_EQ(g_span_borrows.size(), 1);
    auto events = g_events;
    state.reset();
    worker.reset();
    std::thread queue([reference = std::move(reference)]() mutable {
        reference.reset();
    });
    queue.join();
    EXPECT_FALSE(observed.expired());
    EXPECT_EQ(g_events, events);
    EXPECT_EQ(g_span_borrows.size(), 1);
}

TEST(ChipRunLaneTest, OriginRetiredTokenRejectsRegistrationBeforeTouchingTheReleasedWorkerPin) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int context = 0;
    worker->device_ctx_ = &context;
    worker->validate_execution_context_fn_ = validate_context;
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    EXPECT_TRUE(state->release_model_resources());
    state->retire();
    const size_t checks = g_context_checks;
    g_context_rc = -89;
    int started = 1;
    EXPECT_THROW(state->register_model_destroy_notice(started), std::runtime_error);
    EXPECT_FALSE(started);
    EXPECT_EQ(g_context_checks, checks);
    g_context_rc = 0;
    std::weak_ptr<ChipWorker> observed = worker;
    worker->device_ctx_ = nullptr;
    worker.reset();
    EXPECT_TRUE(observed.expired());
    started = 1;
    EXPECT_THROW(state->register_model_destroy_notice(started), std::runtime_error);
    EXPECT_FALSE(started);
}

TEST(ChipRunLaneTest, OriginSnapshotOnlyFactoryStillEnforcesOrdinaryStreamAdmissionAtSubmit) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    size_t stream_checks = 0;
    worker->device_ctx_ = &stream_checks;
    worker->validate_caller_stream_fn_ = [](void *context, void *) {
        ++*static_cast<size_t *>(context);
        return -66;
    };
    auto state = worker->prepare_chip_submission(
        1, CallArgumentSnapshot(device_args()), CallConfig{}, reinterpret_cast<void *>(1)
    );
    EXPECT_EQ(stream_checks, 0);
    EXPECT_TRUE(g_events.empty());
    auto reference = origin_ref(state);
    EXPECT_THROW(reference.submit(), std::runtime_error);
    EXPECT_EQ(stream_checks, 1);
    EXPECT_TRUE(g_events.empty());
    int started = 1;
    EXPECT_THROW(state->register_model_destroy_notice(started), std::runtime_error);
    EXPECT_FALSE(started);
    state->retire();
    worker->device_ctx_ = nullptr;
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginRegistrationGateRefusesSubmitAndReportsInFlightToEveryCleanupPath) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    auto first = origin_ref(state);
    auto second = origin_ref(state);
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        notice.hold_query = true;
        g_release_wait = false;
    }
    int started = 0;
    std::exception_ptr registration_error;
    std::thread registration([&] {
        try {
            state->register_model_destroy_notice(started);
        } catch (...) {
            registration_error = std::current_exception();
        }
    });
    bool entered;
    {
        std::unique_lock<std::mutex> lock(g_wait_mu);
        entered = g_wait_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return g_wait_entered;
        });
    }
    EXPECT_TRUE(entered);
    if (entered) {
        EXPECT_THROW(second.submit(), std::runtime_error);
        int duplicate_started = 1;
        EXPECT_THROW(state->register_model_destroy_notice(duplicate_started), std::runtime_error);
        EXPECT_FALSE(duplicate_started);
        EXPECT_FALSE(state->cancel(std::make_exception_ptr(RunPreparationRefused("concurrent cancel"))));
        EXPECT_THROW(state->release_model_resources(), std::runtime_error);
        EXPECT_THROW(state->retire(), RunPreparationRefused);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch0"), 0);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 0);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "release0"), 0);
    }
    {
        std::lock_guard<std::mutex> lock(g_wait_mu);
        g_release_wait = true;
    }
    g_wait_cv.notify_all();
    registration.join();
    EXPECT_EQ(registration_error, nullptr);
    EXPECT_TRUE(started);
    EXPECT_EQ(g_prepare_count[0], 0);
    first.submit();
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch0"), 1);
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    state->release_model_resources();
    state->retire();
    worker->finalize();
}

namespace {
struct OriginContextGate {
    std::mutex mutex;
    std::condition_variable changed;
    bool hold_next{true};
    size_t destroys{0};
    bool entered{false};
    bool proceed{false};
    static int validate(void *context) {
        auto &gate = *static_cast<OriginContextGate *>(context);
        std::unique_lock<std::mutex> lock(gate.mutex);
        if (!gate.hold_next) return 0;
        gate.hold_next = false;
        gate.entered = true;
        gate.changed.notify_all();
        gate.changed.wait(lock, [&] {
            return gate.proceed;
        });
        return 0;
    }
    bool wait_for_entry() {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(5), [&] {
            return entered;
        });
    }
    void release() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            proceed = true;
        }
        changed.notify_all();
    }
};
}  // namespace

TEST(ChipRunLaneTest, OriginOrdinarySubmitCanWinBeforeRegistrationClaimsWithoutChangingItsMode) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    auto reference = origin_ref(state);
    OriginContextGate gate;
    worker->device_ctx_ = &gate;
    worker->validate_execution_context_fn_ = OriginContextGate::validate;
    int started = 1;
    std::exception_ptr registration_error;
    std::thread registration([&] {
        try {
            state->register_model_destroy_notice(started);
        } catch (...) {
            registration_error = std::current_exception();
        }
    });
    const bool entered = gate.wait_for_entry();
    EXPECT_TRUE(entered);
    if (entered) EXPECT_NO_THROW(reference.submit());
    gate.release();
    registration.join();
    EXPECT_NE(registration_error, nullptr);
    EXPECT_FALSE(started);
    EXPECT_EQ(g_prepare_count[0], 1);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch0"), 1);
    g_complete[0] = true;
    EXPECT_TRUE(state->wait_until(ChipRun::Clock::now()));
    state->retire();
    worker->device_ctx_ = nullptr;
    worker->finalize();
}

TEST(ChipRunLaneTest, OriginCancellationCanWinBeforeRegistrationClaimAndKeepsItsLocalWorkerPin) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    OriginContextGate gate;
    worker->device_ctx_ = &gate;
    worker->validate_execution_context_fn_ = OriginContextGate::validate;
    worker->destroy_device_context_fn_ = [](void *context) {
        ++static_cast<OriginContextGate *>(context)->destroys;
    };
    int started = 1;
    std::exception_ptr registration_error;
    std::thread registration([&] {
        try {
            state->register_model_destroy_notice(started);
        } catch (...) {
            registration_error = std::current_exception();
        }
    });
    const bool entered = gate.wait_for_entry();
    EXPECT_TRUE(entered);
    std::weak_ptr<ChipWorker> observed = worker;
    if (entered) {
        EXPECT_TRUE(state->release_model_resources());
        state->retire();
        worker.reset();
        EXPECT_FALSE(observed.expired());
    }
    gate.release();
    registration.join();
    EXPECT_NE(registration_error, nullptr);
    EXPECT_FALSE(started);
    EXPECT_TRUE(g_events.empty());
    EXPECT_TRUE(observed.expired());
    EXPECT_EQ(gate.destroys, 1);
}

TEST(ChipRunLaneTest, DefaultGrantRecordsFiveTokensWhileEveryModelReferenceStaysLive) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    int model;
    AclNoticeTransport notice{&model};
    bind_acl_notice_transport(*worker, notice);
    std::vector<std::shared_ptr<NativeSubmissionState>> states;
    std::vector<NativeSubmissionRef> references;
    size_t submitted = 0;
    for (size_t index = 0; index < 5; ++index) {
        states.push_back(capture_origin(worker, CallArgumentSnapshot(ChipStorageTaskArgs{})));
        references.push_back(origin_ref(states.back()));
        int started = 0;
        try {
            states.back()->register_model_destroy_notice(started, index == 0 ? nullptr : states.front().get());
            EXPECT_TRUE(started);
            references.back().submit();
            ++submitted;
            EXPECT_EQ(worker->native_runs_.size(), submitted);
            for (const auto &state : states)
                EXPECT_FALSE(state->done());
            const auto events = g_events;
            EXPECT_THROW(worker->finalize(), std::runtime_error);
            EXPECT_EQ(g_events, events);
        } catch (const std::exception &error) {
            ADD_FAILURE() << "node " << index << ": " << error.what();
            break;
        }
    }
    EXPECT_EQ(submitted, 5u);
    EXPECT_EQ(g_poll_count, 0);
    EXPECT_EQ(g_completion_wait_count, 0);
    ASSERT_EQ(notice.registrations.size(), 1u);
    notice.registrations.front().notify();
    for (size_t index = 0; index < references.size(); ++index) {
        states[index]->release_model_resources();
        states[index]->retire();
    }
    EXPECT_TRUE(worker->native_runs_.empty());
    worker->finalize();
}

TEST(ChipRunLaneTest, AclModelNoticeHoldsAllOriginalRunsUntilTheSharedCallback) {
    int model;
    AclNoticeTransport transport{&model};
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    bind_acl_notice_transport(*worker, transport);
    std::vector<std::shared_ptr<NativeSubmissionState>> states;
    for (int i = 0; i < 3; ++i) {
        auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
        int started = 0;
        state->register_model_destroy_notice(started, states.empty() ? nullptr : states.front().get());
        EXPECT_EQ(started, 1);
        state->submit();
        EXPECT_EQ(worker->native_runs_.size(), states.size() + 1);
        EXPECT_EQ(g_caller_owned_loans.size(), states.size() + 1);
        EXPECT_FALSE(state->done());
        EXPECT_FALSE(state->model_destroyed());
        const auto before = g_events;
        EXPECT_THROW(state->release_model_resources(), RunPreparationRefused);
        EXPECT_EQ(g_events, before);
        states.push_back(std::move(state));
    }
    ASSERT_EQ(transport.registrations.size(), 1u);
    const auto before = g_events;
    const auto callback = transport.registrations.front();
    std::thread destroy([&] {
        // A runtime lock held across the callback cannot become part of
        // checked Simpler resource release.
        std::lock_guard<std::mutex> lock(worker->native_run_mu_);
        callback.notify();
    });
    destroy.join();
    EXPECT_EQ(g_events, before);
    for (auto &state : states) {
        EXPECT_TRUE(state->model_destroyed());
        const size_t live = g_caller_owned_loans.size();
        state->release_model_resources();
        EXPECT_EQ(g_caller_owned_loans.size() + 1, live);
        EXPECT_TRUE(state->done());
        const auto released = g_events;
        state->release_model_resources();
        EXPECT_EQ(g_events, released);
        state->retire();
    }
    worker->finalize();
}

TEST(ChipRunLaneTest, DestroyedModelCannotStartItsFirstRun) {
    int model;
    AclNoticeTransport transport{&model};
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    bind_acl_notice_transport(*worker, transport);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int started = 0;
    state->register_model_destroy_notice(started);
    ASSERT_EQ(transport.registrations.size(), 1u);
    transport.registrations.front().notify();
    EXPECT_TRUE(state->model_destroyed());
    const auto before = g_events;
    EXPECT_THROW(state->submit(), RunPreparationRefused);
    EXPECT_FALSE(state->release_model_resources());
    EXPECT_EQ(g_events, before);
    state->release_model_resources();
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, AclModelHandleReuseRequiresTheEarlierDestroyNotice) {
    int model;
    AclNoticeTransport transport{&model};
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    bind_acl_notice_transport(*worker, transport);
    int started = 0;
    auto first = capture_origin(worker, CallArgumentSnapshot(device_args()));
    first->register_model_destroy_notice(started);
    first->submit();
    auto uncertain = capture_origin(worker, CallArgumentSnapshot(device_args()));
    EXPECT_THROW(uncertain->register_model_destroy_notice(started), RunPreparationRefused);
    EXPECT_EQ(started, 1);
    uncertain->release_model_resources();
    uncertain->retire();
    ASSERT_EQ(transport.registrations.size(), 1u);

    transport.registrations.front().notify();
    auto successor = capture_origin(worker, CallArgumentSnapshot(device_args()));
    successor->register_model_destroy_notice(started);
    successor->submit();
    ASSERT_EQ(transport.registrations.size(), 2u);
    EXPECT_NE(transport.registrations[0].cookie, transport.registrations[1].cookie);
    EXPECT_TRUE(first->model_destroyed());
    EXPECT_FALSE(successor->model_destroyed());
    first->release_model_resources();
    first->retire();
    EXPECT_THROW(successor->release_model_resources(), RunPreparationRefused);
    transport.registrations.back().notify();
    successor->release_model_resources();
    successor->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, AclModelAnchorAndSubmitRefuseAnotherActiveModel) {
    int model, other_model;
    AclNoticeTransport transport{&model};
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    bind_acl_notice_transport(*worker, transport);
    int started = 0;
    auto first = capture_origin(worker, CallArgumentSnapshot(device_args()));
    first->register_model_destroy_notice(started);
    auto wrong_stream = worker->prepare_chip_submission(
        1, CallArgumentSnapshot(device_args()), CallConfig{}, reinterpret_cast<void *>(2)
    );
    EXPECT_THROW(wrong_stream->register_model_destroy_notice(started, first.get()), RunPreparationRefused);
    wrong_stream->release_model_resources();
    wrong_stream->retire();

    transport.active_model = &other_model;
    auto wrong = capture_origin(worker, CallArgumentSnapshot(device_args()));
    EXPECT_THROW(wrong->register_model_destroy_notice(started, first.get()), RunPreparationRefused);
    wrong->release_model_resources();
    wrong->retire();
    const auto before = g_events;
    EXPECT_THROW(first->submit(), RunPreparationRefused);
    EXPECT_EQ(g_events, before);
    ASSERT_EQ(transport.registrations.size(), 1u);
    EXPECT_THROW(first->release_model_resources(), RunPreparationRefused);
    transport.registrations.front().notify();
    first->release_model_resources();
    first->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, AclModelRegistrationFailurePreservesTheCallbackCookie) {
    int model;
    AclNoticeTransport transport{&model};
    transport.registration_rc = -17;
    {
        auto worker = std::make_shared<ChipWorker>();
        prime_capture_worker(*worker);
        bind_acl_notice_transport(*worker, transport);
        auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
        int started = 0;
        EXPECT_THROW(state->register_model_destroy_notice(started), RunPreparationRefused);
        EXPECT_EQ(started, 1);
        state->release_model_resources();
        state->retire();
        worker->finalize();
    }
    // An ambiguous registration failure can leave RTS holding its cookie
    // even though no capture emission or native run ownership escaped.
    ASSERT_EQ(transport.registrations.size(), 1u);
    transport.registrations.front().notify();
    transport.registration_rc = 0;
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    bind_acl_notice_transport(*worker, transport);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int started = 0;
    state->register_model_destroy_notice(started);
    ASSERT_EQ(transport.registrations.size(), 2u);
    transport.registrations.back().notify();
    state->release_model_resources();
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, AclModelNoticeKeepsTheCheckedReleaseFailureRetryable) {
    int model;
    AclNoticeTransport transport{&model};
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    bind_acl_notice_transport(*worker, transport);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int started = 0;
    state->register_model_destroy_notice(started);
    state->submit();
    ASSERT_EQ(transport.registrations.size(), 1u);
    transport.registrations.front().notify();
    worker->finalize_run_fn_ = [](void *, void *storage, char *, size_t) {
        uint64_t tag = g_finalize_rc[0] ? kNativeRunContextMagic : 0;
        std::memcpy(storage, &tag, sizeof(tag));
        return g_finalize_rc[0];
    };
    g_finalize_rc[0] = -72;
    EXPECT_THROW(state->release_model_resources(), std::runtime_error);
    EXPECT_TRUE(state->model_destroyed());
    g_finalize_rc[0] = 0;
    state->release_model_resources();
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, AclModelRetentionRefusesInactiveCaptureWithoutEmitting) {
    int model;
    AclNoticeTransport transport{&model};
    transport.capture_status = 0;
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker);
    bind_acl_notice_transport(*worker, transport);
    auto state = capture_origin(worker, CallArgumentSnapshot(device_args()));
    int started = 0;
    EXPECT_THROW(state->register_model_destroy_notice(started), RunPreparationRefused);
    EXPECT_EQ(started, 1);
    EXPECT_TRUE(transport.registrations.empty());
    const auto before = g_events;
    EXPECT_THROW(state->submit(), RunPreparationRefused);
    EXPECT_EQ(g_events, before);
    state->release_model_resources();
    state->retire();
    worker->finalize();
}

TEST(ChipRunLaneTest, FourGrantedSlotsCanHoldFourNativePreparedAndLaunchedRuns) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker, 4);
    worker->supports_joined_native_launch_fn_ = [](void *) {
        return 1;
    };
    worker->launch_run_joined_fn_ = [](void *, void *runtime, void *predecessor) {
        g_events.push_back("join" + std::to_string(slot_of(runtime)) + "_after" + std::to_string(slot_of(predecessor)));
        return 0;
    };
    std::vector<ChipRun> runs;
    runs.push_back(worker->submit_chip_run(1, device_args(), CallConfig{}));
    for (uint32_t slot = 1; slot < 4; ++slot) {
        runs.push_back(worker->run_lane_->submit(
            1, device_args(), CallConfig{}, PipelineSlotLease{slot, 0, 1}, 200 + slot, 200 + slot, nullptr, 0, true
        ));
        runs.back().activate();
    }
    EXPECT_EQ(worker->native_runs_.size(), 4u);
    for (uint32_t slot = 0; slot < 4; ++slot) {
        EXPECT_EQ(g_prepare_count[slot], 1u);
        EXPECT_TRUE(runs[slot].launched());
        EXPECT_FALSE(g_complete[slot]);
    }
    EXPECT_EQ(
        g_events,
        (std::vector<std::string>{
            "prepare0", "launch0", "prepare1", "join1_after0", "prepare2", "join2_after1", "prepare3", "join3_after2"
        })
    );
    std::fill(g_complete.begin(), g_complete.end(), true);
    for (auto it = runs.rbegin(); it != runs.rend(); ++it)
        EXPECT_TRUE(it->wait_until(ChipRun::Deadline::max()));
    EXPECT_TRUE(worker->native_runs_.empty());
    worker->finalize();
}

TEST(ChipRunLaneTest, OrderedPreparationOfIdleHeldHeadDoesNotLaunch) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0, false);
    EXPECT_EQ(run.preparation_disposition(), ChipRunPreparationDisposition::VALIDATED_ONLY);
    run.prepare_front();
    EXPECT_EQ(run.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    EXPECT_FALSE(run.launched());
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0"}));
    run.prepare_front();
    EXPECT_EQ(g_events.size(), 1u);
    run.abandon();
    EXPECT_FALSE(run.launched());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, OrderedPreparationOfHeldHeadDoesNotAuthorizeFollowingRun) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun first = submit(lane, 101, 0, false);
    first.prepare_front();
    ChipRun second = submit(lane, 102, 1, false);
    EXPECT_EQ(first.preparation_disposition(), ChipRunPreparationDisposition::NATIVE_PREPARED);
    // Native successor preparation still requires an executing predecessor.
    EXPECT_EQ(second.preparation_disposition(), ChipRunPreparationDisposition::VALIDATED_ONLY);
    EXPECT_FALSE(first.launched());
    EXPECT_FALSE(second.launched());
    second.abandon();
    first.abandon();
    EXPECT_EQ(g_events, (std::vector<std::string>{"prepare0", "finalize0"}));
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, OrderedPreparationFailureNeverLaunchesHeldRun) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    g_prepare_rc[0] = -5;
    ChipRun run = submit(lane, 101, 0, false);
    EXPECT_THROW(run.prepare_front(), RunPreparationRefused);
    EXPECT_TRUE(run.done());
    EXPECT_FALSE(run.launched());
    EXPECT_THROW(run.wait_until(ChipRunLane::Deadline::max()), RunPreparationRefused);
    EXPECT_FALSE(lane.poisoned());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, LatePreparationAuthorizationCannotReviveAbandonedRun) {
    ChipWorker worker;
    prime_worker(worker);
    ChipRunLane lane(worker);
    ChipRun run = submit(lane, 101, 0, false);
    run.abandon();
    const auto events = g_events;
    try {
        run.prepare_front();
    } catch (const std::runtime_error &) {
        // The cached cancellation may be reported, but must not reenter prepare.
    }
    EXPECT_EQ(g_events, events);
    EXPECT_FALSE(run.launched());
    lane.close();
    worker.finalize();
}

TEST(ChipRunLaneTest, SurvivingHandleAfterRefusedLaneDestructionDoesNotDereferenceNullWorker) {
    ChipWorker worker;
    prime_worker(worker);
    auto lane = std::make_unique<ChipRunLane>(worker);
    ChipRun run = submit(*lane, 101, 0);
    ASSERT_TRUE(run.launched());

    int context = 0;
    worker.device_ctx_ = &context;
    worker.validate_execution_context_fn_ = validate_context;
    g_context_rc = PTO_RUNTIME_ERR_INVALID_STATE;

    lane.reset();

    EXPECT_TRUE(run.done());
    try {
        (void)run.wait_until(ChipRun::Deadline::max());
        FAIL() << "expected poisoned error from detached surviving handle";
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find("poisoned"), std::string::npos);
        EXPECT_NE(std::string(err.what()).find("-1003"), std::string::npos);
    }

    g_context_rc = 0;
    worker.cleanup_native_runs_noexcept();
    worker.device_ctx_ = nullptr;
    worker.finalize();
}

TEST(ChipRunLaneTest, CallerOwnedSurvivingHandleWakesAndRefusesAfterLaneDestruction) {
    enum class Exit { Destroy, Detach, PoisonThenDetach };
    for (auto mode : {Exit::Destroy, Exit::Detach, Exit::PoisonThenDetach}) {
        SCOPED_TRACE(static_cast<int>(mode));
        ChipWorker worker;
        prime_capture_worker(worker);
        ChipRun model;
        worker.submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), model);
        if (mode == Exit::PoisonThenDetach) {
            g_launch_rc[0] = -71;
            (void)worker.run_lane_->submit(
                1, device_args(), CallConfig{}, nullptr, 0, nullptr, nullptr, ChipRunOwner::FrameworkObserver
            );
            g_launch_rc[0] = 0;
            ASSERT_TRUE(worker.run_lane_->poisoned());
        }
        const char *failure = mode == Exit::Destroy ? "caller-owned" : mode == Exit::Detach ? "detached" : "-71";
        expect_last_use_notification(
            model,
            [&] {
                if (mode != Exit::Destroy) worker.run_lane_->detach_after_failed_teardown(nullptr);
                worker.run_lane_.reset();
            },
            failure
        );
        EXPECT_THROW(model.wait_until(ChipRun::Clock::now()), std::runtime_error);
        EXPECT_FALSE(model.done());
        EXPECT_TRUE(model.owner_recovery_required());
        EXPECT_THROW(model.finalize_after_last_use(), std::runtime_error);
        int ctx = 0;
        worker.device_ctx_ = &ctx;
        worker.cleanup_native_runs_noexcept();
        worker.device_ctx_ = nullptr;
        worker.finalize();
    }
}

void prime_program_stream_worker(ChipWorker &worker, size_t depth) {
    prime_capture_worker(worker, depth);
    enable_framework_transfer(worker);
    worker.execution_environment_->borrowed = false;
}

TEST(ChipRunLaneTest, CallerStreamSubmitRollsBackAfterPredecessorFailure) {
    for (auto owner : {ChipRunOwner::Lane, ChipRunOwner::FrameworkObserver}) {
        for (int depth : {1, 2}) {
            SCOPED_TRACE(static_cast<int>(owner));
            SCOPED_TRACE(depth);
            ChipWorker worker;
            prime_program_stream_worker(worker, depth);
            ChipRun first =
                worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, nullptr, nullptr, owner);
            ASSERT_TRUE(first.launched());
            g_completion_wait_rc = -42;
            try {
                (void)worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1));
                FAIL() << "expected refusal before caller-stream launch";
            } catch (const RunPreparationRefused &error) {
                EXPECT_NE(std::string(error.what()).find("-42"), std::string::npos);
            }
            const auto retained = owner == ChipRunOwner::FrameworkObserver ? 1u : 0u;
            EXPECT_TRUE(worker.run_lane_->poisoned());
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "prepare0"), 1);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "prepare1"), depth - 1);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), depth - 1);
            EXPECT_EQ(worker.native_runs_.size(), retained);
            EXPECT_EQ(g_span_borrows.size(), retained);

            g_completion_wait_rc = 0;
            worker.run_lane_->close(false);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1u - retained);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "transfer0"), retained);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "wait0"), 1u - retained);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), depth - 1);
            EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch1"), 0);
            EXPECT_TRUE(g_span_borrows.empty());
            EXPECT_TRUE(worker.native_runs_.empty());
            worker.finalize();
        }
    }
}

TEST(ChipRunLaneTest, CallerStreamRollbackRetainsBorrowUntilCheckedRetry) {
    for (auto owner : {ChipRunOwner::Lane, ChipRunOwner::FrameworkObserver}) {
        SCOPED_TRACE(static_cast<int>(owner));
        ChipWorker worker;
        prime_program_stream_worker(worker, 2);
        ChipRun first = worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, nullptr, nullptr, owner);
        ASSERT_TRUE(first.launched());
        g_completion_wait_rc = -42;
        worker.finalize_run_fn_ = finalize_with_transient_failure;
        g_finalize_rc[1] = -99;
        try {
            (void)worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1));
            FAIL() << "expected failure when rollback leaves a live preparation";
        } catch (const RunPreparationRefused &) {
            FAIL() << "a live preparation still owns the inputs";
        } catch (const std::runtime_error &err) {
            EXPECT_NE(std::string(err.what()).find("-42"), std::string::npos);
            EXPECT_NE(std::string(err.what()).find("-99"), std::string::npos);
        }
        EXPECT_TRUE(worker.run_lane_->poisoned());
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 1);
        EXPECT_EQ(g_span_borrows.size(), owner == ChipRunOwner::FrameworkObserver ? 2u : 1u);
        g_completion_wait_rc = 0;
        worker.run_lane_->close(false);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 2);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch1"), 0);
        EXPECT_TRUE(g_span_borrows.empty());
        EXPECT_TRUE(worker.native_runs_.empty());
        try {
            (void)first.wait_until(ChipRun::Deadline::max());
            FAIL() << "predecessor completion error was lost";
        } catch (const std::runtime_error &err) {
            EXPECT_NE(std::string(err.what()).find("-42"), std::string::npos);
        }
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, BorrowedKernelRollbackFailureRetainsBothBorrowsUntilCloseRetries) {
    ChipWorker worker;
    prime_capture_worker(worker, 2);
    auto *stream = reinterpret_cast<void *>(1);
    ChipRun first = worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, stream);
    ASSERT_TRUE(first.launched());
    worker.finalize_run_fn_ = finalize_with_transient_failure;
    g_finalize_rc[1] = -99;
    try {
        (void)worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, stream);
        FAIL() << "expected failure when the unlaunched successor still holds its inputs";
    } catch (const RunPreparationRefused &) {
        FAIL() << "rollback did not prove that the successor released its inputs";
    } catch (const std::runtime_error &err) {
        EXPECT_NE(std::string(err.what()).find("-99"), std::string::npos);
    }
    EXPECT_TRUE(worker.run_lane_->poisoned());
    EXPECT_EQ(g_completion_wait_count, 0u);
    EXPECT_EQ(g_span_borrows, (std::multiset<uint64_t>{1, 2}));
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 1);
    worker.run_lane_->close(false);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 2);
    EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch1"), 0);
    EXPECT_TRUE(g_span_borrows.empty());
    EXPECT_TRUE(worker.native_runs_.empty());
    worker.finalize();
}

TEST(ChipRunLaneTest, CallerStreamSubmitKeepsLaunchJoinedDuringFailingDrain) {
    for (auto owner : {ChipRunOwner::Lane, ChipRunOwner::FrameworkObserver}) {
        SCOPED_TRACE(static_cast<int>(owner));
        ChipWorker worker;
        prime_program_stream_worker(worker, 2);
        ChipRun first = worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, nullptr, nullptr, owner);
        ASSERT_TRUE(first.launched());
        bool can_join = false;
        worker.device_ctx_ = &can_join;
        worker.supports_joined_native_launch_fn_ = [](void *ctx) {
            return std::exchange(*static_cast<bool *>(ctx), true) ? 1 : 0;
        };
        g_completion_wait_rc = -42;
        ChipRun second;
        EXPECT_NO_THROW(
            second = worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1))
        );
        g_completion_wait_rc = 0;
        worker.device_ctx_ = nullptr;
        EXPECT_TRUE(second.launched());
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "stream_launch1"), 1);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 0);
        worker.run_lane_->close(false);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize1"), 1);
        EXPECT_THROW((void)second.wait_until(ChipRun::Deadline::max()), std::runtime_error);
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, WaitUntilClampsLargeFiniteCallerBudgetWithoutIntOverflow) {
    ChipWorker worker;
    prime_worker(worker, 1);
    int context = 0;
    worker.device_ctx_ = &context;
    static std::vector<int32_t> observed_timeouts;
    static std::atomic<uint64_t> credit_generation{1};
    observed_timeouts.clear();
    credit_generation.store(1, std::memory_order_release);
    worker.credit_generation_fn_ = [](void *) {
        return credit_generation.load(std::memory_order_acquire);
    };
    worker.credit_wait_fn_ = [](void *, uint64_t, int32_t timeout_ms) {
        observed_timeouts.push_back(timeout_ms);
        credit_generation.fetch_add(1, std::memory_order_acq_rel);
        g_launch_rc[0] = 0;
        g_complete[0] = true;
        return 0;
    };

    g_launch_rc[0] = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    {
        ChipRunLane lane(worker);
        ChipRun run = submit(lane, 101, 0);
        ASSERT_FALSE(run.launched());
        const auto huge_deadline = ChipRun::Clock::now() + std::chrono::milliseconds((int64_t{1} << 32) + 500);
        ASSERT_TRUE(run.wait_until(huge_deadline));
        ASSERT_EQ(observed_timeouts.size(), 1u);
        EXPECT_GT(observed_timeouts.front(), 500);
    }

    worker.device_ctx_ = nullptr;
    worker.finalize();
}

TEST(ChipRunLaneTest, CallerStreamPartialLaunchMissingProofStaysPoisonedNotPreparedRefusal) {
    // Subcase A: default Lane owner launch failure poisons lane and does not wrap as RunPreparationRefused.
    {
        ChipWorker worker;
        prime_capture_worker(worker, 1);
        g_launch_rc[0] = -6;
        g_poll_rc[0] = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
        try {
            (void)worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1));
            FAIL() << "expected a terminal launch error";
        } catch (const RunPreparationRefused &) {
            FAIL() << "missing no-submission proof must not wrap launch error as RunPreparationRefused";
        } catch (const std::runtime_error &err) {
            EXPECT_NE(std::string(err.what()).find("-6"), std::string::npos);
        }
        EXPECT_TRUE(worker.run_lane_->poisoned());
        EXPECT_THROW(worker.run_lane_->close(), std::runtime_error);
        worker.finalize();
    }

    // Subcase B: FrameworkObserver caller_stream launch failure keeps carrier live in fifo for close(false) recovery.
    {
        ChipWorker worker;
        prime_capture_worker(worker, 1);
        g_launch_rc[0] = -6;
        g_finalize_rc[0] = -99;
        try {
            (void)worker.run_lane_->submit(
                1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1), nullptr,
                ChipRunOwner::FrameworkObserver
            );
            FAIL() << "expected a terminal launch error";
        } catch (const RunPreparationRefused &) {
            FAIL() << "FrameworkObserver partial launch must not retire or wrap as RunPreparationRefused";
        } catch (const std::runtime_error &err) {
            EXPECT_NE(std::string(err.what()).find("-6"), std::string::npos);
        }
        EXPECT_TRUE(worker.run_lane_->poisoned());
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 0);
        EXPECT_EQ(worker.native_runs_.size(), 1u);

        g_launch_rc[0] = 0;
        g_finalize_rc[0] = 0;
        worker.run_lane_->close(false);
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), 1);
        EXPECT_TRUE(worker.native_runs_.empty());
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, FrameworkHandlesSurviveLaneDestructionWithoutNullWorkerDereference) {
    // Close transfers a completed framework run even if the adapter has not polled it yet.
    {
        ChipWorker worker;
        prime_worker(worker, 1);
        enable_framework_transfer(worker);
        auto lane = std::make_unique<ChipRunLane>(worker);
        auto run = submit_framework(*lane);
        g_complete[0] = true;
        lane.reset();
        EXPECT_TRUE(run.framework_transferred());
        EXPECT_TRUE(run.retire_framework(false));
        worker.finalize();
    }

    // Subcase B: wait_until() on an already-transferred framework handle after lane destruction.
    {
        ChipWorker worker;
        prime_worker(worker, 1);
        enable_framework_transfer(worker);
        auto lane = std::make_unique<ChipRunLane>(worker);
        auto run = submit_framework(*lane);
        g_complete[0] = true;
        ASSERT_TRUE(run.retire_framework(false));
        ASSERT_TRUE(run.framework_transferred());
        lane.reset();
        EXPECT_NO_THROW(run.prepare_front());
        EXPECT_NO_THROW(run.activate());
        EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
        worker.finalize();
    }
}

TEST(ChipRunLaneTest, ConcurrentCloseRefusesAdmissionWhileClosingCreditGate) {
    auto worker = std::make_shared<ChipWorker>();
    prime_capture_worker(*worker, 1);
    int context = 0;
    worker->device_ctx_ = &context;

    static std::promise<void> *g_gate_entered = nullptr;
    static std::shared_future<void> *g_release_gate = nullptr;
    static std::atomic<bool> g_gate_signaled{false};
    std::promise<void> gate_entered;
    auto entered = gate_entered.get_future();
    std::promise<void> release_gate;
    auto release = release_gate.get_future().share();
    g_gate_entered = &gate_entered;
    g_release_gate = &release;
    g_gate_signaled.store(false, std::memory_order_release);
    worker->credit_cancel_fn_ = [](void *) {
        if (g_gate_entered != nullptr && !g_gate_signaled.exchange(true, std::memory_order_acq_rel)) {
            g_gate_entered->set_value();
        }
        if (g_release_gate != nullptr) g_release_gate->wait();
    };
    worker->run_lane_ = std::make_unique<ChipRunLane>(*worker);

    std::atomic<bool> close_threw{false};
    std::thread closer([&] {
        try {
            worker->run_lane_->close();
        } catch (const std::runtime_error &) {
            close_threw.store(true, std::memory_order_release);
        }
    });
    struct CloserGuard {
        std::promise<void> *release_promise{nullptr};
        bool released{false};
        std::thread *thread{nullptr};
        ~CloserGuard() {
            if (release_promise != nullptr && !released) release_promise->set_value();
            if (thread != nullptr && thread->joinable()) thread->join();
            g_gate_entered = nullptr;
            g_release_gate = nullptr;
        }
    } closer_guard{&release_gate, false, &closer};
    ASSERT_EQ(entered.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    ChipRun model;
    EXPECT_THROW(
        worker->submit_caller_owned_run(1, device_args(), CallConfig{}, reinterpret_cast<void *>(1), model),
        std::runtime_error
    );
    EXPECT_THROW((void)submit(*worker->run_lane_, 101, 0), RunPreparationRefused);
    EXPECT_THROW(
        (void)worker->run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, nullptr), std::runtime_error
    );
    release_gate.set_value();
    closer_guard.released = true;
    closer.join();

    EXPECT_FALSE(close_threw.load(std::memory_order_acquire));
    EXPECT_THROW((void)submit(*worker->run_lane_, 102, 1), RunPreparationRefused);
    worker->credit_cancel_fn_ = nullptr;
    worker->device_ctx_ = nullptr;
    worker->finalize();
}

TEST(ChipRunLaneTest, CallerStreamSubmitKeepsRunThatEndedDuringCreditWait) {
    ChipWorker worker;
    prime_program_stream_worker(worker, 1);
    ChipRun pending;
    worker.device_ctx_ = &pending;
    worker.credit_generation_fn_ = [](void *) -> uint64_t {
        return 1;
    };
    worker.credit_wait_fn_ = [](void *ctx, uint64_t, int32_t) {
        auto &run = *static_cast<ChipRun *>(ctx);
        g_launch_rc[0] = 0;
        g_complete[0] = true;
        EXPECT_TRUE(run.done());
        EXPECT_TRUE(run.execution_ended());
        return 0;
    };
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    g_launch_rc[0] = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;

    ChipRun run =
        worker.run_lane_->submit(1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1), &pending);
    EXPECT_TRUE(run.launched());
    EXPECT_TRUE(run.execution_ended());
    EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
    worker.run_lane_->close();
    worker.device_ctx_ = nullptr;
    worker.finalize();
}

TEST(ChipRunLaneTest, CloseDuringCreditWaitKeepsAnAlreadyLaunchedSubmission) {
    enum class Order { Launched, SubmitFirst, DrainFirst, RetryRollback };
    for (auto order : {Order::Launched, Order::SubmitFirst, Order::DrainFirst, Order::RetryRollback}) {
        SCOPED_TRACE(static_cast<int>(order));
        struct Gate {
            Order order;
            ChipRunLane *lane;
            ChipRun pending;
            std::promise<void> parked;
            std::promise<void> closing;
            std::promise<void> returned;
        } gate{};
        gate.order = order;
        ChipWorker worker;
        prime_program_stream_worker(worker, 1);
        worker.device_ctx_ = &gate;
        worker.credit_generation_fn_ = [](void *) -> uint64_t {
            return 1;
        };
        worker.credit_wait_fn_ = [](void *ctx, uint64_t, int32_t) {
            auto &g = *static_cast<Gate *>(ctx);
            if (g.order == Order::Launched || g.order == Order::SubmitFirst) g_launch_rc[0] = 0;
            if (g.order == Order::Launched) g.pending.activate();
            g.parked.set_value();
            EXPECT_EQ(g.closing.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
            return 0;
        };
        worker.credit_cancel_fn_ = [](void *ctx) {
            auto &g = *static_cast<Gate *>(ctx);
            // Drain while the submitter is still outside the lane mutex.
            if (g.order == Order::DrainFirst) EXPECT_NO_THROW(g.lane->drain());
            if (g.order == Order::RetryRollback) EXPECT_THROW(g.lane->drain(), std::runtime_error);
            g.closing.set_value();
            EXPECT_EQ(g.returned.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        };
        worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
        gate.lane = worker.run_lane_.get();
        if (order == Order::RetryRollback) {
            g_finalize_rc[0] = -99;
            worker.finalize_run_fn_ = finalize_with_transient_failure;
        }
        g_launch_rc[0] = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
        auto submitted = std::async(std::launch::async, [&] {
            ChipRun handle;
            auto submit_stream = [&] {
                return worker.run_lane_->submit(
                    1, device_args(), CallConfig{}, nullptr, 0, reinterpret_cast<void *>(1), &gate.pending
                );
            };
            if (order == Order::Launched) {
                EXPECT_NO_THROW(handle = submit_stream());
            } else if (order == Order::RetryRollback) {
                try {
                    (void)submit_stream();
                    ADD_FAILURE() << "rollback failure was lost";
                } catch (const std::runtime_error &err) {
                    EXPECT_NE(std::string(err.what()).find("closing"), std::string::npos);
                    EXPECT_NE(std::string(err.what()).find("-99"), std::string::npos);
                }
            } else {
                EXPECT_THROW((void)submit_stream(), RunPreparationRefused);
            }
            gate.returned.set_value();
            return handle;
        });
        EXPECT_EQ(gate.parked.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        worker.run_lane_->close(order != Order::RetryRollback);
        auto handle = submitted.get();
        worker.device_ctx_ = nullptr;
        const bool launch = order == Order::Launched;
        EXPECT_EQ(gate.pending.launched(), launch);
        if (launch) {
            EXPECT_TRUE(handle.launched());
            EXPECT_TRUE(handle.wait_until(ChipRun::Clock::now()));
        } else {
            EXPECT_FALSE(gate.pending.owner_recovery_required());
            EXPECT_TRUE(g_span_borrows.empty());
        }
        EXPECT_EQ(std::count(g_events.begin(), g_events.end(), "finalize0"), order == Order::RetryRollback ? 2 : 1);
        EXPECT_TRUE(worker.native_runs_.empty());
        worker.finalize();
    }
}
