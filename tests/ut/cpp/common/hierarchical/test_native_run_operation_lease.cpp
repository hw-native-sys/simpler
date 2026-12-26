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
/*
 * The native-run operation lease and the finalization protocol, driven directly against ChipWorker.
 *
 * These are the properties no hardware run can show, because a run that happens to be fast enough
 * satisfies them by accident: which thread owns a finalization, what a second one is told, whether a
 * completed wait is repeated, and what the worker does with a run whose teardown left an ambiguous
 * tag. The runtime entries are stubs here, so each of those can be produced on demand rather than
 * waited for.
 */
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <unordered_map>
#include <vector>

#include <dlfcn.h>

#include <gtest/gtest.h>

#define private public
#define protected public
// ChipWorker holds its run lane by unique_ptr, so the lane's definition has to be visible for the
// worker to be destructible here.
#include "chip_run_lane.h"
#include "chip_worker.h"
#include "runtime_module.h"
#undef private
#undef protected

#include "native_run_storage_tag.h"

namespace {

TEST(NativeRunOperationLeaseTest, RunStorageRetainsItsModuleAcrossMoves) {
    auto module = std::make_shared<RuntimeModule>(nullptr);
    std::weak_ptr<RuntimeModule> weak = module;
    ChipWorker::RuntimeStorage first(64, alignof(std::max_align_t), module);
    void *address = first.data();
    module.reset();
    EXPECT_FALSE(weak.expired());
    ChipWorker::RuntimeStorage second(std::move(first));
    EXPECT_EQ(first.data(), nullptr);
    EXPECT_EQ(second.data(), address);
    EXPECT_FALSE(weak.expired());
    first = std::move(second);
    EXPECT_EQ(second.data(), nullptr);
    EXPECT_EQ(first.data(), address);
    first = ChipWorker::RuntimeStorage{};
    EXPECT_TRUE(weak.expired());
}

// Stub state is shared by all workers in a case.
std::mutex g_mu;
std::condition_variable g_cv;
bool g_prepare_entered = false;
bool g_prepare_released = true;
bool g_prepare_in_progress = false;
bool g_finalize_during_prepare = false;
bool g_wait_entered = false;
bool g_wait_released = true;
int g_wait_rc = 0;
bool g_wait_throws = false;
int g_finalize_rc = 0;
bool g_finalize_throws = false;
bool g_finalize_destroys = true;
bool g_finalize_corrupts = false;
int g_wait_calls = 0;
int g_finalize_calls = 0;
int g_poll_rc = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
int g_launch_rc = 0;
// The joined launch and the capability query both dereference two carriers, so both can be held
// open here while another thread tries to destroy one of them.
std::mutex g_join_mu;
std::condition_variable g_join_cv;
bool g_join_entered = false;
bool g_join_released = true;
int g_join_rc = 0;
int g_join_calls = 0;
bool g_query_entered = false;
bool g_query_released = true;
int g_query_calls = 0;
int g_device_finalize_rc = 0;
int g_device_finalize_calls = 0;
int g_destroy_context_calls = 0;
int g_comm_free_calls = 0;
int g_context_rc = 0;
struct StubCarrier {
    uint64_t magic;
    uint64_t dispatch;
};
std::unordered_map<uint64_t, int> g_per_run_wait_rc;
std::vector<uint64_t> g_waited_dispatches;

int validate_context(void *) { return g_context_rc; }
int g_comm_rc = 0;
int g_comm_stream_free_calls = 0;
int g_comm_stream_rc = 0;
int g_comm_alloc_calls = 0;
int g_comm_abort_calls = 0;

int stub_release_domain(void *, uint64_t, size_t, uint32_t) {
    ++g_comm_free_calls;
    return g_comm_rc;
}
int stub_release_global_domain(uint64_t) {
    ++g_comm_free_calls;
    return 0;
}
int stub_abort_domain(void *, uint64_t, size_t, uint32_t) {
    ++g_comm_abort_calls;
    return g_comm_rc;
}
int stub_destroy_comm(void *) {
    ++g_comm_free_calls;
    return g_comm_rc;
}

int stub_destroy_comm_stream(void *, void *) {
    ++g_comm_stream_free_calls;
    return g_comm_stream_rc;
}

int stub_alloc_domain(
    void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t, uint32_t, uint64_t *, uint64_t *, size_t *,
    const CommWorkspaceConfig *
) {
    ++g_comm_alloc_calls;
    return g_comm_rc;
}

int prepare_run(
    void *, void *runtime, int32_t, const void *, const CallConfig *, const NativeRunDescriptor *descriptor
) {
    {
        std::unique_lock<std::mutex> lk(g_mu);
        g_prepare_entered = true;
        g_prepare_in_progress = true;
        g_cv.notify_all();
        g_cv.wait(lk, [] {
            return g_prepare_released;
        });
        g_prepare_in_progress = false;
    }
    // The carrier the platform would place here; only its tag matters to the worker.
    const StubCarrier carrier{kNativeRunContextMagic, descriptor->dispatch_id};
    std::memcpy(runtime, &carrier, sizeof(carrier));
    return 0;
}

int launch_run(void *, void *) { return g_launch_rc; }

int poll_run(void *, void *) { return g_poll_rc; }

int wait_run(void *, void *runtime) {
    {
        std::unique_lock<std::mutex> lk(g_mu);
        ++g_wait_calls;
        g_wait_entered = true;
        g_cv.notify_all();
        g_cv.wait(lk, [] {
            return g_wait_released;
        });
    }
    if (g_wait_throws) throw std::runtime_error("stub wait failed");
    StubCarrier carrier{};
    std::memcpy(&carrier, runtime, sizeof(carrier));
    std::lock_guard<std::mutex> lk(g_mu);
    g_waited_dispatches.push_back(carrier.dispatch);
    const auto found = g_per_run_wait_rc.find(carrier.dispatch);
    if (found != g_per_run_wait_rc.end()) return found->second;
    if (g_wait_rc == 0) g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    return g_wait_rc;
}

int wait_run_completion(void *, void *) {
    std::unique_lock<std::mutex> lk(g_mu);
    g_wait_entered = true;
    g_cv.notify_all();
    g_cv.wait(lk, [] {
        return g_wait_released;
    });
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    return 0;
}

int finalize_run(void *, void *runtime, char *, size_t) {
    ++g_finalize_calls;
    if (g_finalize_destroys) {
        uint64_t cleared = 0;
        std::memcpy(runtime, &cleared, sizeof(cleared));
    } else if (g_finalize_corrupts) {
        uint64_t garbage = kNativeRunContextMagic ^ UINT64_C(0xff);
        std::memcpy(runtime, &garbage, sizeof(garbage));
    }
    if (g_finalize_throws) throw std::runtime_error("stub finalize failed");
    return g_finalize_rc;
}

int supports_successor(void *) { return 1; }

int launch_run_joined(void *, void *, void *predecessor_runtime) {
    {
        std::unique_lock<std::mutex> lk(g_join_mu);
        ++g_join_calls;
        g_join_entered = true;
        g_join_cv.notify_all();
        g_join_cv.wait(lk, [] {
            return g_join_released;
        });
    }
    // Read after the release, which is the dereference a destruction underneath this call would
    // have invalidated: the predecessor's carrier must still be the one this join was handed.
    uint64_t tag = 0;
    std::memcpy(&tag, predecessor_runtime, sizeof(tag));
    EXPECT_EQ(tag, kNativeRunContextMagic) << "the predecessor's carrier was destroyed under a joined launch";
    return g_join_rc;
}

int supports_joined_diagnostic_launch(void *, void *, void *predecessor_runtime) {
    {
        std::unique_lock<std::mutex> lk(g_join_mu);
        ++g_query_calls;
        g_query_entered = true;
        g_join_cv.notify_all();
        g_join_cv.wait(lk, [] {
            return g_query_released;
        });
    }
    uint64_t tag = 0;
    std::memcpy(&tag, predecessor_runtime, sizeof(tag));
    EXPECT_EQ(tag, kNativeRunContextMagic) << "the predecessor's carrier was destroyed under a capability query";
    return 1;
}

int stub_finalize_device(void *) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_finalize_during_prepare |= g_prepare_in_progress;
    ++g_device_finalize_calls;
    return g_device_finalize_rc;
}

void stub_destroy_device_context(void *) { ++g_destroy_context_calls; }

void prime(ChipWorker &worker, uint32_t depth = 2) {
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_prepare_entered = false;
        g_prepare_released = true;
        g_prepare_in_progress = g_finalize_during_prepare = false;
        g_wait_entered = false;
        g_wait_released = true;
    }
    {
        std::lock_guard<std::mutex> lk(g_join_mu);
        g_join_entered = false;
        g_join_released = true;
        g_query_entered = false;
        g_query_released = true;
    }
    g_wait_rc = 0;
    g_wait_throws = false;
    g_finalize_rc = 0;
    g_finalize_throws = false;
    g_finalize_destroys = true;
    g_finalize_corrupts = false;
    g_wait_calls = 0;
    g_finalize_calls = 0;
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    g_launch_rc = 0;
    g_join_rc = 0;
    g_join_calls = 0;
    g_query_calls = 0;
    g_device_finalize_rc = 0;
    g_device_finalize_calls = 0;
    g_destroy_context_calls = 0;
    g_comm_free_calls = 0;
    g_context_rc = 0;
    g_per_run_wait_rc.clear();
    g_waited_dispatches.clear();
    g_comm_rc = 0;
    g_comm_stream_free_calls = 0;
    g_comm_stream_rc = 0;
    g_comm_alloc_calls = 0;
    g_comm_abort_calls = 0;
    worker.comm_query_domain_allocation_fn_ = [](CommHandle, uint64_t, CommAllocationSpan *spans, size_t,
                                                 size_t *count) {
        *count = 1;
        if (spans != nullptr) *spans = {0x200, 4096};
        return 0;
    };
    worker.device_register_domain_owner_ctx_fn_ = [](void *, uint64_t, uint64_t, const CallerBufferSpan *, uint32_t) {
        return 0;
    };
    worker.initialized_ = true;
    // The stubs ignore it, but teardown refuses to run without one, which is the production
    // guard against closing a worker that never reached a device.
    static int device_context_placeholder = 0;
    worker.device_ctx_ = &device_context_placeholder;
    worker.destroy_device_context_fn_ = stub_destroy_device_context;
    worker.validate_execution_context_fn_ = validate_context;
    // A reference to this executable supplies the runtime owner without another DSO.
    if (worker.runtime_module_ == nullptr) worker.runtime_module_ = std::make_shared<RuntimeModule>(nullptr);
    EXPECT_NE(worker.runtime_module_, nullptr);
    worker.pipeline_contract_ = {0, depth, {}};
    // One generation per granted set, as `init` sizes it: an unsized filter has no entry for
    // slot 0, and `is_admissible` refuses a lease outside it, so every preparation would be
    // refused as stale before reaching the stubs below.
    worker.pipeline_generations_.resize(depth);
    worker.configure_runtime_storage(depth, 64, alignof(std::max_align_t));
    worker.prepare_run_fn_ = prepare_run;
    worker.launch_run_fn_ = launch_run;
    worker.poll_run_fn_ = poll_run;
    worker.wait_run_fn_ = wait_run;
    worker.wait_run_completion_fn_ = wait_run_completion;
    worker.finalize_run_fn_ = finalize_run;
    worker.supports_concurrent_native_prepare_fn_ = supports_successor;
}

// What the joined launch and the diagnostic capability query additionally need: both are gated on
// a multi-slot grant and on the backend answering that it can order two runs.
void prime_joined(ChipWorker &worker) {
    worker.launch_run_joined_fn_ = launch_run_joined;
    worker.supports_joined_native_launch_fn_ = supports_successor;
    worker.supports_joined_diagnostic_launch_fn_ = supports_joined_diagnostic_launch;
    worker.retained_epoch_limit_granted_ = 3;
}

ChipWorkerNativeRun prepare(ChipWorker &worker, uint32_t slot, uint64_t generation) {
    ChipStorageTaskArgs args{};
    return worker.prepare_native_run(
        1, args, CallConfig{}, PipelineSlotLease{slot, 0, generation}, generation, generation
    );
}

void expect_finalize_error(ChipWorker &worker, const ChipWorkerNativeRun &run, int code) {
    try {
        worker.finalize_native_run(run);
        FAIL() << "finalization lost error " << code;
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("code " + std::to_string(code) + " "), std::string::npos)
            << error.what();
    }
}

void await_wait_entered() {
    std::unique_lock<std::mutex> lk(g_mu);
    ASSERT_TRUE(g_cv.wait_for(lk, std::chrono::seconds(5), [] {
        return g_wait_entered;
    }));
}

void release_wait() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_wait_released = true;
    g_cv.notify_all();
}

void hold_wait() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_wait_released = false;
    g_wait_entered = false;
}

// A busy run reports no progress. Once a finalizer reserves the run, it rejects polls.
bool await_poll_refusal(ChipWorker &worker, const ChipWorkerNativeRun &run) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
        try {
            if (worker.poll_native_run(run)) return false;
        } catch (const std::runtime_error &) {
            return true;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

void hold_join() {
    std::lock_guard<std::mutex> lk(g_join_mu);
    g_join_released = false;
    g_join_entered = false;
    g_query_released = false;
    g_query_entered = false;
}

void await_join_entered() {
    std::unique_lock<std::mutex> lk(g_join_mu);
    ASSERT_TRUE(g_join_cv.wait_for(lk, std::chrono::seconds(5), [] {
        return g_join_entered;
    }));
}

void await_query_entered() {
    std::unique_lock<std::mutex> lk(g_join_mu);
    ASSERT_TRUE(g_join_cv.wait_for(lk, std::chrono::seconds(5), [] {
        return g_query_entered;
    }));
}

void release_join() {
    std::lock_guard<std::mutex> lk(g_join_mu);
    g_join_released = true;
    g_query_released = true;
    g_join_cv.notify_all();
}

/**
 * A parked waiter thread that is always released and joined, however the case ends.
 *
 * A case that holds a waiter inside the stub's `wait` and then fails a fatal assertion returns
 * from its body with that thread still joinable, which calls `std::terminate` and destroys the
 * finding it was about to report. An exception thrown by anything between the two — a refused
 * preparation, for one — does the same. Both are cleanup, so both belong in a destructor.
 *
 * The waiter's own exception is carried out rather than escaping its thread, and `rethrow` is
 * what a case calls to make it the case's failure.
 */
class ParkedWaiter {
public:
    template <typename Fn>
    explicit ParkedWaiter(Fn &&body) {
        // Started in the body, not in a member initializer. A thread launched from an initializer
        // begins running while the members declared after it are still unconstructed, and the
        // very first thing this one may do is assign `failure_` — so the only safe order is every
        // member first, the thread last.
        thread_ = std::thread([this, body = std::forward<Fn>(body)] {
            try {
                body();
            } catch (...) {
                failure_ = std::current_exception();
            }
        });
    }

    ParkedWaiter(const ParkedWaiter &) = delete;
    ParkedWaiter &operator=(const ParkedWaiter &) = delete;

    ~ParkedWaiter() { settle(); }

    /** Release the stub and join, once. Safe to call again from the destructor. */
    void settle() {
        release_wait();
        if (thread_.joinable()) thread_.join();
    }

    /** The waiter's own exception, if it had one. Call after `settle`: the join is what makes
     *  the thread's write to it visible here. */
    void rethrow() const {
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    std::exception_ptr failure_;
    std::thread thread_;
};

}  // namespace

TEST(NativeRunOperationLeaseTest, CompletedPollDoesNotReplaceTheExplicitObserver) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    EXPECT_TRUE(worker.poll_native_run(run));
    EXPECT_TRUE(worker.poll_native_run(run));
    EXPECT_EQ(g_wait_calls, 0);
    EXPECT_EQ(g_finalize_calls, 0);

    g_wait_rc = -731;
    worker.wait_native_run(run);
    EXPECT_EQ(g_wait_calls, 1);
    g_wait_rc = -732;
    worker.wait_native_run(run);
    EXPECT_EQ(g_wait_calls, 1);
    try {
        worker.finalize_native_run(run);
        FAIL() << "the explicit observer's failure was replaced by a completed poll";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("-731"), std::string::npos);
    }
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_EQ(g_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, CloseBeforeWaitObservesEvenAfterCompletedPoll) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    ASSERT_TRUE(worker.poll_native_run(run));
    g_wait_rc = -733;
    try {
        worker.finalize_native_run(run);
        FAIL() << "closing an unobserved call omitted the explicit observer";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("-733"), std::string::npos);
    }
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_EQ(g_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, CompletedPollKeepsAnUnobservedRunRetryableAfterContextRefusal) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    ASSERT_TRUE(worker.poll_native_run(run));
    g_context_rc = PTO_RUNTIME_ERR_INVALID_STATE;
    EXPECT_THROW(worker.wait_native_run(run), ExecutionContextRefused);
    EXPECT_THROW(worker.finalize_native_run(run), ExecutionContextRefused);
    EXPECT_EQ(g_wait_calls, 0);
    EXPECT_EQ(g_finalize_calls, 0);
    g_context_rc = 0;
    g_wait_rc = -734;
    worker.wait_native_run(run);
    EXPECT_EQ(g_wait_calls, 1);
    try {
        worker.finalize_native_run(run);
        FAIL() << "context refusal lost the pending explicit observation";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("-734"), std::string::npos);
    }
    EXPECT_EQ(g_wait_calls, 1);
}

TEST(NativeRunOperationLeaseTest, SlotReuseKeepsEachUnobservedCallAndDoesNotForceAnObserver) {
    ChipWorker worker;
    prime(worker);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    std::vector<ChipWorkerNativeRun> runs;
    for (uint64_t generation = 1; generation <= 6; ++generation) {
        std::optional<ChipWorkerNativeRun> current;
        EXPECT_NO_THROW(current = prepare(worker, (generation - 1) % 2, generation));
        if (!current) break;
        runs.push_back(*current);
        g_per_run_wait_rc[current->dispatch_id()] = -740 - static_cast<int>(generation);
        worker.launch_native_run(*current);
        ASSERT_TRUE(worker.poll_native_run(*current));
        EXPECT_EQ(g_wait_calls, 0);
        EXPECT_EQ(g_finalize_calls, 0);
    }
    ASSERT_EQ(runs.size(), 6u) << "unobserved calls are not executing occupants of the pipeline slots";
    for (auto it = runs.rbegin(); it != runs.rend(); ++it) {
        const int expected = g_per_run_wait_rc.at(it->dispatch_id());
        EXPECT_TRUE(worker.poll_native_run(*it));
        worker.wait_native_run(*it);
        worker.wait_native_run(*it);
        try {
            worker.finalize_native_run(*it);
            FAIL() << "the old handle lost its own observer error";
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find(std::to_string(expected)), std::string::npos);
        }
    }
    EXPECT_EQ(g_wait_calls, 6);
    EXPECT_EQ(g_finalize_calls, 6);
    std::vector<uint64_t> expected_dispatches;
    for (auto it = runs.rbegin(); it != runs.rend(); ++it)
        expected_dispatches.push_back(it->dispatch_id());
    EXPECT_EQ(g_waited_dispatches, expected_dispatches);
}

TEST(NativeRunOperationLeaseTest, ObserverErrorDoesNotProvePhysicalCompletionOrReleaseTheSlot) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    g_wait_rc = -751;
    worker.wait_native_run(run);
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_FALSE(worker.poll_native_run(run)) << "an observer error does not prove that device readers stopped";
    EXPECT_THROW(prepare(worker, 0, 2), RunPreparationRefused);
    EXPECT_EQ(g_finalize_calls, 0);
    g_finalize_destroys = false;
    g_finalize_rc = -752;
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_THROW(prepare(worker, 0, 3), RunPreparationRefused);
    EXPECT_EQ(g_wait_calls, 1);
}

// A refused finalization must not undo the completion its own wait established, or the next
// attempt waits again and reports whatever that second wait says instead of the first error.
TEST(NativeRunOperationLeaseTest, RefusedFinalizeKeepsItsWaitOutcomeAndDoesNotWaitTwice) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);

    // The teardown refuses without destroying the carrier, which is the context-refusal shape.
    g_wait_rc = -7;
    g_finalize_rc = -5;
    g_finalize_destroys = false;
    expect_finalize_error(worker, run, -5);
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_FALSE(worker.poll_native_run(run));

    g_finalize_rc = 0;
    g_finalize_destroys = true;
    expect_finalize_error(worker, run, -7);
    EXPECT_EQ(g_wait_calls, 1) << "the completed wait was repeated";
    EXPECT_EQ(g_finalize_calls, 2);
}

// Two finalizations of one run: one owns it, the other is told so and never reaches the runtime.
TEST(NativeRunOperationLeaseTest, SecondFinalizerIsRefusedAndNeverEntersTheRuntime) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);

    hold_wait();
    std::atomic<bool> first_threw{false};
    std::thread owner([&] {
        try {
            worker.finalize_native_run(run);
        } catch (...) {
            first_threw = true;
        }
    });
    await_wait_entered();

    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 0) << "the refused finalizer reached the runtime";

    release_wait();
    owner.join();
    EXPECT_FALSE(first_threw.load());
    EXPECT_EQ(g_finalize_calls, 1);
    EXPECT_EQ(g_wait_calls, 1);
}

// A poll while another operation holds the lease reports no progress rather than entering
// concurrently or blocking; a wait on the same run waits for the lease instead.
TEST(NativeRunOperationLeaseTest, PollReportsNoProgressWhileAnotherOperationHoldsTheLease) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);

    hold_wait();
    std::thread waiter([&] {
        worker.wait_native_run(run);
    });
    await_wait_entered();

    EXPECT_FALSE(worker.poll_native_run(run));

    release_wait();
    waiter.join();
    EXPECT_EQ(g_wait_calls, 1);
    // Completion is established, so a later poll answers from the record without a device call.
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
    EXPECT_TRUE(worker.poll_native_run(run));
}

TEST(NativeRunOperationLeaseTest, ParkedWaiterKeepsItsOwnResultAcrossLaterAdmissions) {
    constexpr uint32_t kDepth = 24;
    ChipWorker worker;
    prime(worker, kDepth);
    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);

    hold_wait();
    g_per_run_wait_rc[run.dispatch_id()] = -7;
    ParkedWaiter waiter([&] {
        worker.wait_native_run(run);
    });
    await_wait_entered();

    std::vector<ChipWorkerNativeRun> later;
    for (uint32_t slot = 1; slot < kDepth; ++slot) {
        later.push_back(prepare(worker, slot, slot + 1));
        worker.launch_native_run(later.back());
    }
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    EXPECT_FALSE(worker.poll_native_run(run)) << "a second operation reached the parked waiter's carrier";

    waiter.settle();
    ASSERT_NO_THROW(waiter.rethrow());
    ASSERT_EQ(g_waited_dispatches, std::vector<uint64_t>{run.dispatch_id()});
    expect_finalize_error(worker, run, -7);
    EXPECT_EQ(g_wait_calls, 1);
    for (const auto &launched : later) {
        EXPECT_NO_THROW(worker.finalize_native_run(launched));
    }
    EXPECT_EQ(g_finalize_calls, kDepth);
}

// A joined launch dereferences the predecessor's carrier too, so a finalization of that
// predecessor must wait for the launch to return rather than destroying it underneath. The join is
// held open inside the runtime while the other thread tries exactly that.
TEST(NativeRunOperationLeaseTest, JoinedLaunchHoldsThePredecessorAgainstConcurrentFinalize) {
    ChipWorker worker;
    prime(worker);
    prime_joined(worker);
    const ChipWorkerNativeRun ahead = prepare(worker, 0, 1);
    worker.launch_native_run(ahead);
    const ChipWorkerNativeRun behind = prepare(worker, 1, 2);

    hold_join();
    std::atomic<bool> joined{false};
    std::thread launcher([&] {
        joined = worker.launch_native_run_joined(behind, ahead);
    });
    await_join_entered();

    // The predecessor's finalization has to drain this join first. It is started here and must
    // still be outside the runtime when the join is released.
    std::atomic<bool> finalize_returned{false};
    std::thread closer([&] {
        try {
            worker.finalize_native_run(ahead);
        } catch (...) {}
        finalize_returned = true;
    });
    EXPECT_TRUE(await_poll_refusal(worker, ahead));
    EXPECT_EQ(g_finalize_calls, 0) << "a finalization entered the runtime under a live joined launch";
    EXPECT_FALSE(finalize_returned.load());

    release_join();
    launcher.join();
    closer.join();
    EXPECT_TRUE(joined.load());
    EXPECT_EQ(g_join_calls, 1);
    EXPECT_EQ(g_finalize_calls, 1) << "the drained finalization never ran";
}

// A predecessor that is no longer executing is a decline, not a failure, and never reaches the
// backend.
TEST(NativeRunOperationLeaseTest, JoinedLaunchDeclinesARetiredPredecessor) {
    ChipWorker worker;
    prime(worker);
    prime_joined(worker);
    const ChipWorkerNativeRun ahead = prepare(worker, 0, 1);
    worker.launch_native_run(ahead);
    const ChipWorkerNativeRun behind = prepare(worker, 1, 2);

    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    ASSERT_TRUE(worker.poll_native_run(ahead));
    EXPECT_FALSE(worker.launch_native_run_joined(behind, ahead));
    EXPECT_EQ(g_join_calls, 0) << "a declined join still entered the backend";
    EXPECT_NO_THROW(worker.finalize_native_run(ahead));
    EXPECT_EQ(worker.launch_native_run(behind), ChipWorker::NativeLaunch::Launched);
    EXPECT_NO_THROW(worker.finalize_native_run(behind));
}

// The diagnostic capability query dereferences both carriers, so it holds both leases for the
// duration of the backend call — a finalization cannot destroy either one under it.
TEST(NativeRunOperationLeaseTest, CapabilityQueryHoldsBothCarriersAgainstConcurrentFinalize) {
    ChipWorker worker;
    prime(worker);
    prime_joined(worker);
    const ChipWorkerNativeRun ahead = prepare(worker, 0, 1);
    worker.launch_native_run(ahead);
    const ChipWorkerNativeRun behind = prepare(worker, 1, 2);

    hold_join();
    std::atomic<bool> answered{false};
    std::thread asker([&] {
        answered = worker.supports_joined_diagnostic_launch(behind, ahead);
    });
    await_query_entered();

    std::atomic<bool> finalize_returned{false};
    std::thread closer([&] {
        try {
            worker.finalize_native_run(ahead);
        } catch (...) {}
        finalize_returned = true;
    });
    EXPECT_TRUE(await_poll_refusal(worker, ahead));
    EXPECT_EQ(g_finalize_calls, 0) << "a finalization entered the runtime under a live capability query";
    EXPECT_FALSE(finalize_returned.load());

    release_join();
    asker.join();
    closer.join();
    EXPECT_TRUE(answered.load());
    EXPECT_EQ(g_query_calls, 1);
    EXPECT_EQ(g_finalize_calls, 1);
}

// The query is a scheduling question asked once a round: a run another operation is inside is a
// refusal for this round, never a wait, and never a backend call.
TEST(NativeRunOperationLeaseTest, CapabilityQueryRefusesRatherThanWaiting) {
    ChipWorker worker;
    prime(worker);
    prime_joined(worker);
    const ChipWorkerNativeRun ahead = prepare(worker, 0, 1);
    worker.launch_native_run(ahead);
    const ChipWorkerNativeRun behind = prepare(worker, 1, 2);

    hold_wait();
    std::thread waiter([&] {
        worker.wait_native_run(ahead);
    });
    await_wait_entered();

    EXPECT_EQ(worker.runtime_buffer_addr(ahead), 0u);
    EXPECT_FALSE(worker.supports_joined_diagnostic_launch(behind, ahead));
    EXPECT_EQ(g_query_calls, 0) << "a refused query still entered the backend";

    release_wait();
    waiter.join();
}

TEST(NativeRunOperationLeaseTest, InvalidStorageLayoutIsRejectedBeforePreparation) {
    ChipWorker worker;
    EXPECT_THROW(worker.configure_runtime_storage(2, kNativeRunPrepareReleaseBytes - 1, 64), std::runtime_error);
    EXPECT_THROW(worker.configure_runtime_storage(2, 64, 3 * sizeof(void *)), std::runtime_error);
    EXPECT_EQ(worker.runtime_slot_count(), 0u);
}

TEST(NativeRunOperationLeaseTest, OnlyPreparedSlotsAllocateAndReuseHostStorage) {
    ChipWorker worker;
    constexpr uint32_t slots = 8;
    prime(worker, slots);
    ASSERT_EQ(worker.runtime_slot_count(), slots);
    for (const auto &cache : worker.runtime_bufs_)
        EXPECT_EQ(cache.data(), nullptr);

    const auto first = prepare(worker, slots - 1, 1);
    const auto address = worker.runtime_buffer_addr(first);
    ASSERT_NE(address, 0u);
    EXPECT_EQ(address % alignof(std::max_align_t), 0u);
    EXPECT_EQ(worker.runtime_bufs_.back().data(), nullptr);
    worker.launch_native_run(first);
    worker.wait_native_run(first);
    worker.finalize_native_run(first);
    EXPECT_EQ(reinterpret_cast<uint64_t>(worker.runtime_bufs_.back().data()), address);
    for (uint32_t i = 0; i < slots - 1; ++i)
        EXPECT_EQ(worker.runtime_bufs_[i].data(), nullptr);

    const auto second = prepare(worker, slots - 1, 2);
    EXPECT_EQ(worker.runtime_buffer_addr(second), address);
    EXPECT_EQ(worker.runtime_buffer_addr(first), 0u);
    worker.launch_native_run(second);
    worker.wait_native_run(second);
    worker.finalize_native_run(second);
}

TEST(NativeRunOperationLeaseTest, StorageFollowsTheHandleAcrossSameSlotReuseAndReverseFinalization) {
    ChipWorker worker;
    prime(worker);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    const auto first = prepare(worker, 0, 1);
    const auto original = worker.runtime_buffer_addr(first);
    ASSERT_NE(original, 0u);
    worker.launch_native_run(first);
    ASSERT_TRUE(worker.poll_native_run(first));

    const auto second = prepare(worker, 0, 1);
    const auto replacement = worker.runtime_buffer_addr(second);
    EXPECT_NE(replacement, 0u);
    EXPECT_NE(original, replacement);
    EXPECT_EQ(worker.runtime_buffer_addr(first), original);

    worker.launch_native_run(second);
    worker.wait_native_run(second);
    worker.finalize_native_run(second);
    EXPECT_EQ(worker.runtime_buffer_addr(second), 0u);
    EXPECT_EQ(worker.runtime_buffer_addr(first), original);
    worker.wait_native_run(first);
    worker.finalize_native_run(first);
    EXPECT_EQ(worker.runtime_buffer_addr(first), 0u);
}

TEST(NativeRunOperationLeaseTest, EmptyHandleCannotActOnALiveRun) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun empty;
    EXPECT_FALSE(empty);
    const auto run = prepare(worker, 0, 1);
    ASSERT_TRUE(run);
    EXPECT_EQ(worker.runtime_buffer_addr(empty), 0u);
    EXPECT_THROW(worker.launch_native_run(empty), std::runtime_error);
    EXPECT_THROW(worker.finalize_native_run(empty), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 0);
    EXPECT_NO_THROW(worker.launch_native_run(run));
    EXPECT_NO_THROW(worker.finalize_native_run(run));
}

TEST(NativeRunOperationLeaseTest, LiveHandlesOnlyWorkOnTheirOwningWorker) {
    ChipWorker worker;
    ChipWorker other;
    prime(worker);
    prime(other);
    prime_joined(worker);
    prime_joined(other);
    const auto ahead = prepare(worker, 0, 1);
    const auto foreign_ahead = prepare(other, 0, 1);
    worker.launch_native_run(ahead);
    other.launch_native_run(foreign_ahead);
    const auto behind = prepare(worker, 1, 2);
    const auto foreign_behind = prepare(other, 1, 2);

    EXPECT_FALSE(worker.supports_joined_diagnostic_launch(foreign_behind, ahead));
    EXPECT_FALSE(worker.supports_joined_diagnostic_launch(behind, foreign_ahead));
    EXPECT_FALSE(worker.supports_joined_diagnostic_launch(foreign_behind, foreign_ahead));
    EXPECT_EQ(g_query_calls, 0);
    EXPECT_EQ(worker.runtime_buffer_addr(foreign_ahead), 0u);
    EXPECT_THROW(worker.launch_native_run(foreign_behind), std::runtime_error);
    EXPECT_THROW(worker.poll_native_run(foreign_ahead), std::runtime_error);
    EXPECT_THROW(worker.wait_native_run(foreign_ahead), std::runtime_error);
    EXPECT_THROW(worker.finalize_native_run(foreign_ahead), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 0);
    EXPECT_EQ(g_finalize_calls, 0);
    EXPECT_TRUE(worker.supports_joined_diagnostic_launch(behind, ahead));
    EXPECT_TRUE(other.supports_joined_diagnostic_launch(foreign_behind, foreign_ahead));
    EXPECT_EQ(g_query_calls, 2);
}

TEST(NativeRunOperationLeaseTest, FinalizedHandleCannotReachAReplacementOnTheSameLease) {
    ChipWorker worker;
    prime(worker);
    prime_joined(worker);
    ChipStorageTaskArgs args{};
    const PipelineSlotLease lease{0, 0, 7};
    const auto first = worker.prepare_native_run(1, args, CallConfig{}, lease, 19, 23);
    const auto old = first;
    worker.finalize_native_run(first);
    const auto current = worker.prepare_native_run(1, args, CallConfig{}, lease, 19, 23);
    EXPECT_EQ(old.slot_id(), lease.slot_id);
    EXPECT_EQ(old.generation(), lease.generation);
    EXPECT_EQ(old.run_id(), 19u);
    EXPECT_EQ(old.dispatch_id(), 23u);
    EXPECT_EQ(old.generation(), current.generation());
    EXPECT_EQ(old.dispatch_id(), current.dispatch_id());
    EXPECT_EQ(worker.runtime_buffer_addr(old), 0u);
    EXPECT_THROW(worker.launch_native_run(old), std::runtime_error);
    worker.launch_native_run(current);
    const auto behind = prepare(worker, 1, 2);
    EXPECT_FALSE(worker.supports_joined_diagnostic_launch(behind, old));
    EXPECT_THROW(worker.poll_native_run(old), std::runtime_error);
    EXPECT_THROW(worker.wait_native_run(old), std::runtime_error);
    EXPECT_THROW(worker.finalize_native_run(old), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 0);
    EXPECT_EQ(g_finalize_calls, 1);
    EXPECT_TRUE(worker.supports_joined_diagnostic_launch(behind, current));
    EXPECT_EQ(g_query_calls, 1);
}

TEST(NativeRunOperationLeaseTest, ClosedWorkerHandlesCannotReachANewWorkerAtTheSameAddress) {
    std::optional<ChipWorker> owner(std::in_place);
    prime(*owner);
    owner->finalize_device_fn_ = stub_finalize_device;
    std::weak_ptr<RuntimeModule> module = owner->runtime_module_;
    const auto first = prepare(*owner, 0, 1);
    owner->launch_native_run(first);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    ASSERT_TRUE(owner->poll_native_run(first));
    const auto second = prepare(*owner, 0, 1);
    owner->finalize();
    EXPECT_EQ(g_finalize_calls, 2);
    EXPECT_TRUE(module.expired()) << "closed handles still retain runtime storage";
    EXPECT_THROW(owner->finalize_native_run(second), std::runtime_error);

    owner.emplace();
    prime(*owner);
    const auto replacement = prepare(*owner, 0, 1);
    EXPECT_EQ(owner->runtime_buffer_addr(second), 0u);
    EXPECT_THROW(owner->launch_native_run(second), std::runtime_error);
    owner->launch_native_run(replacement);
    EXPECT_THROW(owner->wait_native_run(first), std::runtime_error);
    EXPECT_THROW(owner->finalize_native_run(second), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 0);
    EXPECT_EQ(g_finalize_calls, 0);
    EXPECT_NO_THROW(owner->finalize_native_run(replacement));
    EXPECT_EQ(g_finalize_calls, 1);
}

// A teardown that leaves neither a destroyed nor a canonical tag is isolated, and a success is
// never reported for it.
TEST(NativeRunOperationLeaseTest, UnknownTeardownIsIsolatedAndNeverReportsSuccess) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);

    g_finalize_destroys = false;
    g_finalize_corrupts = true;
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_TRUE(worker.has_isolated_native_run());
    EXPECT_EQ(worker.runtime_buffer_addr(run), 0u);
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped), std::runtime_error);
    // Nothing further reaches an isolated run, including another finalization.
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 1);
}

// A teardown that returns success without destroying the carrier is self-contradictory: it is
// reported as a cleanup failure and the run is isolated rather than offered for another attempt.
TEST(NativeRunOperationLeaseTest, NonDestroyingSuccessIsACleanupFailure) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);

    g_finalize_destroys = false;
    g_finalize_rc = 0;
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_TRUE(worker.has_isolated_native_run());
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 1);
}

// A wait that throws never reaches the teardown, so the carrier is intact and the run may be
// finalized again.
TEST(NativeRunOperationLeaseTest, WaitThrowLeavesTheRunFinalizableAgain) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);

    g_wait_throws = true;
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 0) << "the teardown ran after its wait threw";

    g_wait_throws = false;
    EXPECT_NO_THROW(worker.finalize_native_run(run));
    EXPECT_EQ(g_finalize_calls, 1);
}

// Teardown closes every run it can and isolates the rest, without letting a stub's exception
// leave a noexcept path and without leaving a lease behind that would block it.
TEST(NativeRunOperationLeaseTest, TeardownClosesEveryRunAndSwallowsForeignExceptions) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun first = prepare(worker, 0, 1);
    worker.launch_native_run(first);
    const ChipWorkerNativeRun second = prepare(worker, 1, 2);

    g_finalize_throws = true;
    g_finalize_destroys = false;
    EXPECT_NO_THROW(worker.cleanup_native_runs_noexcept());
    EXPECT_EQ(g_finalize_calls, 2) << "teardown skipped a run it owned";
    EXPECT_EQ(worker.unproven_native_run_count(), 2u);
    EXPECT_THROW(worker.finalize_native_run(first), std::runtime_error);
    EXPECT_THROW(worker.finalize_native_run(second), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 2);
}

TEST(NativeRunOperationLeaseTest, WholeCloseDefersAnIntactRunUntilTheCallerRestoresItsContext) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    (void)prepare(worker, 0, 1);

    // The owner preflight succeeds, then the per-run check refuses entry.
    // Fail once so a sweep that retries in a loop fails the test without hanging.
    static int checks;
    checks = 0;
    worker.validate_execution_context_fn_ = [](void *) -> int {
        return ++checks == 2 ? PTO_RUNTIME_ERR_INVALID_STATE : 0;
    };
    EXPECT_THROW(worker.finalize(), ExecutionContextRefused);
    EXPECT_EQ(checks, 2);
    EXPECT_EQ(g_finalize_calls, 0);
    EXPECT_EQ(g_device_finalize_calls, 0);
    EXPECT_EQ(worker.unproven_native_run_count(), 1u);

    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_finalize_calls, 1);
    EXPECT_EQ(g_device_finalize_calls, 1);
    EXPECT_EQ(worker.unproven_native_run_count(), 0u);
}

TEST(NativeRunOperationLeaseTest, WholeCloseCannotDetachAHostPreparationInProgress) {
    EXPECT_EXIT(
        {
            ChipWorker worker;
            prime(worker);
            worker.finalize_device_fn_ = stub_finalize_device;
            worker.destroy_device_context_fn_ = stub_destroy_device_context;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                g_prepare_released = false;
            }
            std::thread preparer([&] {
                try {
                    (void)prepare(worker, 0, 1);
                } catch (...) {}
            });
            {
                std::unique_lock<std::mutex> lk(g_mu);
                if (!g_cv.wait_for(lk, std::chrono::seconds(5), [] {
                        return g_prepare_entered;
                    }))
                    _exit(2);
            }
            std::thread closer([&] {
                try {
                    worker.finalize();
                } catch (...) {}
            });
            {
                std::unique_lock<std::mutex> lk(worker.native_run_mu_);
                if (!worker.native_run_ops_done_.wait_for(lk, std::chrono::seconds(5), [&] {
                        return worker.native_runs_closing_;
                    }))
                    _exit(5);
                if (worker.native_runs_.size() != 1 || !(*worker.native_runs_.begin())->storage.data()) _exit(3);
            }
            {
                std::lock_guard<std::mutex> lk(g_mu);
                g_prepare_released = true;
                g_cv.notify_all();
            }
            preparer.join();
            closer.join();
            if (g_finalize_during_prepare || g_device_finalize_calls != 1 || g_finalize_calls != 1) _exit(4);
            _exit(0);
        },
        ::testing::ExitedWithCode(0), ""
    );
}

// The whole close, not just its sweep: a worker whose every run closed cleanly reaches the device
// teardown and the context destruction, and gives up its run storage.
TEST(NativeRunOperationLeaseTest, WholeCloseReleasesEverythingWhenEveryRunIsProvedDestroyed) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.destroy_device_context_fn_ = stub_destroy_device_context;
    const ChipWorkerNativeRun first = prepare(worker, 0, 1);
    worker.launch_native_run(first);
    (void)prepare(worker, 1, 2);

    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_finalize_calls, 2);
    EXPECT_EQ(g_device_finalize_calls, 1);
    EXPECT_EQ(g_destroy_context_calls, 1);
    EXPECT_TRUE(worker.runtime_bufs_.empty());
    EXPECT_EQ(worker.unproven_native_run_count(), 0u);
}

TEST(NativeRunOperationLeaseTest, WholeCloseRetainsGlobalDomainWhenReleaseIsUnconfirmed) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.destroy_device_context_fn_ = stub_destroy_device_context;
    worker.comm_global_domain_release_fn_ = [](uint64_t) {
        return static_cast<int>(COMM_RECLAMATION_UNCONFIRMED);
    };
    worker.comm_global_domain_unmap_fn_ = [](uint64_t) {
        return 0;
    };
    worker.global_domains_.try_emplace(7);
    ASSERT_NO_THROW(worker.comm_global_domain_unmap(7));
    EXPECT_THROW(worker.comm_global_domain_release(7), std::runtime_error);

    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    EXPECT_EQ(worker.global_domains_.count(7), 1u);
    EXPECT_EQ(g_device_finalize_calls, 0);
    EXPECT_EQ(g_destroy_context_calls, 0);
}

// Carrier destruction leaves communication owners live when the lane has failed.
TEST(NativeRunOperationLeaseTest, PoisonedLaneRefusesDeviceTeardownWithLiveCommunication) {
    for (bool failed : {false, true}) {
        SCOPED_TRACE(failed);
        ChipWorker worker;
        prime(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        worker.comm_release_domain_windows_fn_ = stub_release_domain;
        worker.comm_global_domain_release_fn_ = stub_release_global_domain;
        worker.comm_global_domain_unmap_fn_ = [](uint64_t) {
            return 0;
        };
        worker.comm_destroy_fn_ = stub_destroy_comm;
        static int comm_placeholder = 0;
        const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
        ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
        worker.base_comm_handle_ = comm;
        worker.global_domains_.try_emplace(7);
        const auto module = worker.runtime_module_;
        worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
        ChipStorageTaskArgs args{};
        ChipRun run = worker.run_lane_->submit(1, args, CallConfig{});
        g_wait_rc = failed ? -5 : 0;
        if (failed) {
            EXPECT_THROW(run.wait_until(ChipRun::Deadline::max()), std::runtime_error);
        } else {
            EXPECT_TRUE(run.wait_until(ChipRun::Deadline::max()));
        }
        EXPECT_EQ(worker.run_lane_->poisoned(), failed);
        EXPECT_EQ(g_finalize_calls, 1);
        EXPECT_EQ(worker.unproven_native_run_count(), 0u);
        uint64_t tag = kNativeRunContextMagic;
        ASSERT_NE(worker.runtime_bufs_[0].data(), nullptr);
        std::memcpy(&tag, worker.runtime_bufs_[0].data(), sizeof(tag));
        EXPECT_EQ(tag, 0u);
        if (!failed) {
            EXPECT_THROW(worker.finalize(), std::runtime_error);
            EXPECT_EQ(g_device_finalize_calls, 0);
            EXPECT_EQ(g_comm_free_calls, 0);
            EXPECT_THROW(worker.comm_global_domain_release(7), std::runtime_error);
            EXPECT_NO_THROW(worker.comm_global_domain_unmap(7));
            EXPECT_NO_THROW(worker.comm_global_domain_release(7));
            EXPECT_NO_THROW(worker.finalize());
            EXPECT_EQ(g_comm_free_calls, 2);
            EXPECT_EQ(g_device_finalize_calls, 1);
            EXPECT_TRUE(module->unload_allowed_);
            EXPECT_TRUE(worker.comm_sessions_.empty());
            EXPECT_TRUE(worker.global_domains_.empty());
            continue;
        }
        const auto expect_refused = [&] {
            EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), std::runtime_error);
            EXPECT_THROW(worker.comm_global_domain_release(7), std::runtime_error);
            EXPECT_THROW(worker.comm_global_domain_unmap(7), std::runtime_error);
            EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
            EXPECT_THROW(worker.comm_destroy_all(), std::runtime_error);
            EXPECT_EQ(g_comm_free_calls, 0);
            ASSERT_EQ(worker.comm_sessions_.size(), 1u);
            EXPECT_EQ(worker.comm_sessions_[0].handle, &comm_placeholder);
            EXPECT_EQ(worker.global_domains_.count(7), 1u);
        };
        expect_refused();
        EXPECT_THROW(worker.finalize(), std::runtime_error);
        EXPECT_EQ(g_device_finalize_calls, 0);
        EXPECT_EQ(g_destroy_context_calls, 0);
        EXPECT_FALSE(module->unload_allowed_);
        EXPECT_NE(worker.device_ctx_, nullptr);
        expect_refused();
        EXPECT_THROW(worker.finalize(), std::runtime_error);
        EXPECT_EQ(g_device_finalize_calls, 0);
        EXPECT_EQ(g_destroy_context_calls, 0);
        EXPECT_EQ(g_comm_free_calls, 0);
    }
}

TEST(NativeRunOperationLeaseTest, UnpublishedDomainAbortUsesLocalBackendAndHonorsReclamationGuard) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_destroy_fn_ = stub_destroy_comm;
    worker.comm_release_domain_windows_fn_ = stub_release_domain;
    worker.comm_abort_domain_windows_fn_ = stub_abort_domain;
    int comm_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
    EXPECT_NO_THROW(worker.comm_abort_domain_windows(comm, 1, 2, 0));
    EXPECT_EQ(g_comm_abort_calls, 1);
    EXPECT_EQ(g_comm_free_calls, 0);

    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    EXPECT_THROW(worker.comm_abort_domain_windows(comm, 2, 2, 0), std::runtime_error);
    EXPECT_EQ(g_comm_abort_calls, 1);
    worker.finalize_native_run(run);

    g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
    EXPECT_THROW(worker.comm_abort_domain_windows(comm, 2, 2, 0), std::runtime_error);
    EXPECT_EQ(g_comm_abort_calls, 2);
    ASSERT_NE(worker.find_comm_session(comm), nullptr);
    EXPECT_THROW(worker.comm_abort_domain_windows(comm, 2, 2, 0), std::runtime_error);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_comm_abort_calls, 2);
    EXPECT_EQ(g_comm_free_calls, 0);
    EXPECT_EQ(g_device_finalize_calls, 0);
    EXPECT_EQ(g_destroy_context_calls, 0);
}

TEST(NativeRunOperationLeaseTest, CcuAbortRetainsOwnersWhenFaultedContextRefusesTheSdkCall) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    g_context_rc = -1;
    EXPECT_THROW(worker.control_ccu_run(1, 0, 4, 1), std::runtime_error);
    EXPECT_FALSE(worker.communication_cleanup_confirmed());
    g_context_rc = 0;
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_device_finalize_calls, 0);
    EXPECT_EQ(g_destroy_context_calls, 0);
}

TEST(NativeRunOperationLeaseTest, ActiveCcuBlocksPoisonedLaneResetWithoutParentAbort) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return 0;
    };
    ASSERT_EQ(worker.control_ccu_run(1, 2, 1, 3), 0);
    worker.comm_reclamation_unconfirmed_ = true;
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    ASSERT_NE(worker.runtime_module_, nullptr);
    EXPECT_EQ(g_device_finalize_calls, 0);
    EXPECT_EQ(g_destroy_context_calls, 0);
}

TEST(NativeRunOperationLeaseTest, CcuStopProofMustCoverEveryDomainAndGeneration) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return 0;
    };
    ASSERT_EQ(worker.control_ccu_run(1, 2, 1, 3), 0);
    ASSERT_EQ(worker.control_ccu_run(1, 4, 1, 3), 0);
    ASSERT_EQ(worker.control_ccu_run(1, 2, 3, 3), 0);
    ASSERT_EQ(worker.control_ccu_run(1, 4, 3, 2), 0);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_device_finalize_calls, 0);
}

TEST(NativeRunOperationLeaseTest, ConfirmedCcuStopAllowsDeviceFinalizeAndReuse) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return 0;
    };
    for (uint64_t generation : {3u, 4u}) {
        ASSERT_EQ(worker.control_ccu_run(1, 2, 1, generation), 0);
        ASSERT_EQ(worker.control_ccu_run(1, 2, generation == 3 ? 3 : 9, generation), 0);
    }
    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_device_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, ConfirmedCcuAbortAllowsCleanupButNeverAnotherLaunch) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return 0;
    };
    ASSERT_EQ(worker.control_ccu_run(1, 2, 1, 3), 0);
    ASSERT_EQ(worker.control_ccu_run(1, 2, 4, 3), 0);
    EXPECT_TRUE(worker.communication_cleanup_confirmed());
    EXPECT_THROW(worker.control_ccu_run(1, 2, 1, 4), std::runtime_error);
    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_device_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, CcuAbortRetryCannotClearAnotherRunsStopDebt) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return g_comm_rc;
    };
    ASSERT_EQ(worker.control_ccu_run(1, 2, 1, 3), 0);
    ASSERT_EQ(worker.control_ccu_run(1, 4, 1, 3), 0);
    g_comm_rc = 1;
    EXPECT_EQ(worker.control_ccu_run(1, 2, 4, 3), 1);
    g_comm_rc = 0;
    ASSERT_EQ(worker.control_ccu_run(1, 4, 4, 3), 0);
    EXPECT_FALSE(worker.communication_cleanup_confirmed());
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    ASSERT_EQ(worker.control_ccu_run(1, 2, 4, 3), 0);
    EXPECT_TRUE(worker.communication_cleanup_confirmed());
    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_device_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, TerminalCcuPreflightKeepsNeverLaunchedCarrierUntilDiscard) {
    ChipWorker worker;
    prime(worker);
    const auto run = prepare(worker, 0, 1);
    EXPECT_NO_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped));
    EXPECT_EQ(g_finalize_calls, 0);
    EXPECT_THROW(worker.launch_native_run(run), std::runtime_error);
    EXPECT_NO_THROW(worker.control_ccu_terminal(ChipWorker::kCcuStopMissions));
    EXPECT_EQ(g_finalize_calls, 0);
    EXPECT_NO_THROW(worker.reclaim_stopped_ccu_owners());
    EXPECT_EQ(g_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, ProducerConfirmationRequiresEvidenceAfterProbeSuccessorDrainFails) {
    ChipWorker worker;
    prime(worker);
    prime_joined(worker);
    const auto ahead = prepare(worker, 0, 1);
    worker.launch_native_run(ahead);
    const auto behind = prepare(worker, 1, 2);
    worker.probe_run_retention_fn_ = [](void *, void *, void *, const RunRetentionProbeConfig *,
                                        RunRetentionProbeReport *report) {
        report->successor_drain_rc = -1;
        return 0;
    };
    RunRetentionProbeConfig config{};
    config.launch_successor = 1;
    EXPECT_EQ(worker.probe_run_retention(ahead, behind, config).successor_drain_rc, -1);
    static uint64_t predecessor_dispatch;
    predecessor_dispatch = ahead.dispatch_id();
    worker.query_run_completion_fn_ = [](void *, void *storage) -> int {
        return static_cast<StubCarrier *>(storage)->dispatch == predecessor_dispatch ?
                   SIMPLER_NATIVE_RUN_POLL_COMPLETE :
                   g_poll_rc;
    };
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped), std::runtime_error);
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuStopMissions), std::runtime_error);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    EXPECT_NO_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped));
    EXPECT_NO_THROW(worker.control_ccu_terminal(ChipWorker::kCcuStopMissions));
    EXPECT_NO_THROW(worker.reclaim_stopped_ccu_owners());
}

TEST(NativeRunOperationLeaseTest, ProducerConfirmationObservesDelayedCompletionWithoutRetiringRun) {
    static int query_calls;
    query_calls = 0;
    ChipWorker worker;
    prime(worker);
    worker.query_run_completion_fn_ = [](void *, void *) {
        ++query_calls;
        return g_poll_rc;
    };
    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped), std::runtime_error);
    EXPECT_EQ(query_calls, 1);
    EXPECT_EQ(g_wait_calls, 0);
    EXPECT_EQ(g_finalize_calls, 0);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    EXPECT_NO_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped));
    EXPECT_EQ(query_calls, 2);
    EXPECT_THROW(worker.wait_native_run(run), std::runtime_error);
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 0);
    EXPECT_EQ(g_finalize_calls, 0);
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_EQ(g_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, FailedPeerCanStillHaveALiveTriggerProducer) {
    ChipWorker mission_rank;
    ChipWorker producer_rank;
    prime(mission_rank);
    prime(producer_rank);
    mission_rank.comm_prepare_ccu_run_fn_ = [](void *, uint64_t, uint64_t, uint64_t, uint64_t *workspace) {
        *workspace = 100;
        return 0;
    };
    mission_rank.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t operation, uint64_t) {
        if (operation == 4) ++g_comm_abort_calls;
        return 0;
    };
    mission_rank.prepare_ccu_run(1, 2, 3, 10, 20);
    ASSERT_EQ(mission_rank.control_ccu_run(1, 2, 1, 3), 0);
    const auto run = prepare(producer_rank, 0, 1);
    producer_rank.launch_native_run(run);
    g_wait_rc = -751;
    producer_rank.wait_native_run(run);
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_FALSE(producer_rank.poll_native_run(run));
    producer_rank.query_run_completion_fn_ = poll_run;

    mission_rank.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    EXPECT_THROW(producer_rank.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped), std::runtime_error);
    // A local mission stop has no knowledge of the other rank's still-live producer.
    // The parent joins producer confirmations before sending either mission stop.
    EXPECT_NO_THROW(mission_rank.control_ccu_terminal(ChipWorker::kCcuStopMissions));
    EXPECT_EQ(g_comm_abort_calls, 1);
    EXPECT_THROW(producer_rank.control_ccu_terminal(ChipWorker::kCcuStopMissions), std::runtime_error);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    producer_rank.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    producer_rank.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    mission_rank.reclaim_stopped_ccu_owners();
    producer_rank.reclaim_stopped_ccu_owners();
}

TEST(NativeRunOperationLeaseTest, TerminalCompletionQueryNeverReentersUnknownDestruction) {
    static int query_calls;
    query_calls = 0;
    ChipWorker worker;
    prime(worker);
    worker.query_run_completion_fn_ = [](void *, void *) -> int {
        ++query_calls;
        return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    };
    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_wait_throws = true;
    worker.cleanup_native_runs_noexcept();
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped), std::runtime_error);
    EXPECT_EQ(query_calls, 0);
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_EQ(g_finalize_calls, 0);
}

TEST(NativeRunOperationLeaseTest, StandaloneCcuAbortPendingKeepsCarriersUntilConfirmedRetry) {
    ChipWorker worker;
    prime(worker);
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return g_comm_rc;
    };
    const auto run = prepare(worker, 0, 1);
    g_comm_rc = 1;
    EXPECT_EQ(worker.control_ccu_run(1, 2, 4, 3), 1);
    EXPECT_FALSE(worker.communication_cleanup_confirmed());
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 0);
    g_comm_rc = 0;
    EXPECT_EQ(worker.control_ccu_run(1, 2, 4, 3), 0);
    EXPECT_TRUE(worker.communication_cleanup_confirmed());
    EXPECT_NO_THROW(worker.finalize_native_run(run));
    EXPECT_EQ(g_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, HardCcuAbortFailureCannotBeClearedByLaterSuccess) {
    for (bool run_set : {false, true}) {
        ChipWorker worker;
        prime(worker);
        worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
            return g_comm_rc;
        };
        worker.comm_control_ccu_run_set_fn_ = [](void *, uint64_t, uint32_t) {
            return g_comm_rc;
        };
        const auto run = prepare(worker, 0, 1);
        const auto abort = [&] {
            return run_set ? worker.control_ccu_run_set(1, 2, 4) : worker.control_ccu_run(1, 2, 4, 3);
        };
        g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
        EXPECT_THROW(abort(), std::runtime_error);
        g_comm_rc = 0;
        EXPECT_EQ(abort(), 0);
        EXPECT_FALSE(worker.communication_cleanup_confirmed());
        EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
        EXPECT_EQ(g_finalize_calls, 0);
    }
}

TEST(NativeRunOperationLeaseTest, CoordinatedCcuAbortSuccessStillRequiresPeerDiscardPermission) {
    ChipWorker worker;
    prime(worker);
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return 0;
    };
    const auto run = prepare(worker, 0, 1);
    worker.fence_chip_run_lane();
    EXPECT_EQ(worker.control_ccu_run(1, 2, 4, 3), 0);
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 0);
    worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(g_finalize_calls, 1);
    worker.fence_chip_run_lane();
    EXPECT_NO_THROW(worker.finalize());
}

TEST(NativeRunOperationLeaseTest, TerminalCcuPreflightRejectsPartiallySubmittedPreparedRun) {
    ChipWorker worker;
    prime(worker);
    const auto run = prepare(worker, 0, 1);
    g_launch_rc = -1;
    EXPECT_THROW(worker.launch_native_run(run), std::runtime_error);
    g_launch_rc = SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL;
    EXPECT_EQ(worker.launch_native_run(run), ChipWorker::NativeLaunch::DiagnosticCreditFull);
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped), std::runtime_error);
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuStopMissions), std::runtime_error);
    EXPECT_EQ(g_finalize_calls, 0);
}

TEST(NativeRunOperationLeaseTest, ConfirmedCcuAbortDoesNotClearUnknownCommunicationDestruction) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return 0;
    };
    worker.comm_destroy_fn_ = stub_destroy_comm;
    int comm_placeholder{};
    const auto comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
    ASSERT_EQ(worker.control_ccu_run(comm, 2, 1, 3), 0);
    g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
    EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
    ASSERT_EQ(worker.control_ccu_run(comm, 2, 4, 3), 0);
    EXPECT_FALSE(worker.communication_cleanup_confirmed());
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_device_finalize_calls, 0);
}

TEST(NativeRunOperationLeaseTest, TerminalCcuStopJoinsEveryRunSetAndDomainBeforeDiscard) {
    static std::vector<std::tuple<uint64_t, uint32_t, uint64_t>> controls;
    static bool fail_stop;
    controls.clear();
    fail_stop = true;
    ChipWorker worker;
    prime(worker);
    worker.comm_prepare_ccu_run_fn_ = [](void *, uint64_t, uint64_t, uint64_t, uint64_t *workspace) {
        *workspace = 100;
        return 0;
    };
    worker.comm_prepare_ccu_run_set_fn_ = [](void *, const uint64_t *, size_t, uint64_t, uint64_t *id,
                                             uint64_t *workspace) {
        *id = 11;
        *workspace = 200;
        return 0;
    };
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t id, uint32_t op, uint64_t generation) {
        controls.emplace_back(id, op, generation);
        return id == 4 && op == 4 && fail_stop ? 1 : 0;
    };
    worker.comm_control_ccu_run_set_fn_ = [](void *, uint64_t id, uint32_t op) {
        controls.emplace_back(id, op, UINT64_MAX);
        return 0;
    };
    worker.prepare_ccu_run(1, 2, 3, 10, 20);
    worker.prepare_ccu_run(1, 4, 5, 11, 21);
    worker.prepare_ccu_run_set(1, {7, 8}, 6, 12);
    worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    EXPECT_THROW(worker.control_ccu_terminal(ChipWorker::kCcuStopMissions), std::runtime_error);
    EXPECT_EQ(controls.size(), 3u);
    EXPECT_THROW(worker.reclaim_stopped_ccu_owners(), std::runtime_error);
    for (const auto &control : controls)
        EXPECT_EQ(std::get<1>(control), 4u);
    fail_stop = false;
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(controls.size(), 9u);
    EXPECT_EQ(std::get<1>(controls[6]), 7u);
    EXPECT_EQ(std::get<1>(controls[7]), 7u);
    EXPECT_EQ(std::get<1>(controls[8]), 7u);
    worker.reclaim_stopped_ccu_owners();
    EXPECT_EQ(controls.size(), 9u);
    EXPECT_THROW(worker.prepare_ccu_run_set(1, {7, 8}, 7, 13), std::runtime_error);
}

TEST(NativeRunOperationLeaseTest, CcuLaunchFailureAndPendingStopRetainDeviceOwners) {
    for (bool launch_fails : {false, true}) {
        ChipWorker worker;
        prime(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t operation, uint64_t) {
            return operation == 1 ? COMM_RECLAMATION_UNCONFIRMED : 1;
        };
        if (launch_fails) {
            EXPECT_THROW(worker.control_ccu_run(1, 2, 1, 3), std::runtime_error);
        } else {
            worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t operation, uint64_t) {
                return operation == 1 ? 0 : 1;
            };
            ASSERT_EQ(worker.control_ccu_run(1, 2, 1, 3), 0);
            ASSERT_EQ(worker.control_ccu_run(1, 2, 3, 3), 1);
        }
        EXPECT_THROW(worker.finalize(), std::runtime_error);
        EXPECT_EQ(g_device_finalize_calls, 0);
    }
}

TEST(NativeRunOperationLeaseTest, RejectedCcuBeginDoesNotPoisonWorkerCleanup) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return -1;
    };
    EXPECT_THROW(worker.control_ccu_run(1, 2, 1, 3), std::runtime_error);
    EXPECT_TRUE(worker.unstopped_ccu_runs_.empty());
    EXPECT_FALSE(worker.ccu_cleanup_unconfirmed_);
    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_device_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, OrdinaryCommCleanupFailureStillDrainsLaunchedNativeRun) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_destroy_fn_ = stub_destroy_comm;
    int comm_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
    EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_EQ(g_finalize_calls, 1);
    EXPECT_EQ(worker.unproven_native_run_count(), 0u);
    EXPECT_EQ(g_device_finalize_calls, 0);
}

TEST(NativeRunOperationLeaseTest, DomainAllocationFailurePublishesCleanupOwnership) {
    const int results[] = {
        -1,
        COMM_DOMAIN_WORKSPACE_UNSUPPORTED,
        COMM_DOMAIN_URMA_CONFIG_INVALID,
        COMM_DOMAIN_URMA_INIT_FAILED,
        COMM_DOMAIN_URMA_WORKSPACE_INVALID,
        COMM_DOMAIN_ADMISSION_STOPPED,
        COMM_INITIALIZATION_ABORT_REQUIRED,
        COMM_RECLAMATION_UNCONFIRMED
    };
    for (int rc : results) {
        SCOPED_TRACE(rc);
        ChipWorker worker;
        prime(worker);
        worker.comm_destroy_fn_ = stub_destroy_comm;
        worker.comm_alloc_domain_windows_fn_ = stub_alloc_domain;
        worker.comm_abort_domain_windows_fn_ = stub_abort_domain;
        int comm_placeholder = 0;
        const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
        ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
        uint64_t ownership = 0;
        g_comm_rc = rc;
        EXPECT_THROW(worker.comm_alloc_domain_windows(comm, 1, {0, 1}, 0, 4096, 2, &ownership), std::runtime_error);
        EXPECT_EQ(
            __atomic_load_n(&ownership, __ATOMIC_ACQUIRE),
            (rc == COMM_INITIALIZATION_ABORT_REQUIRED || rc == COMM_RECLAMATION_UNCONFIRMED) ? COMM_DOMAIN_OWNED :
                                                                                               COMM_DOMAIN_REJECTED
        );
        ASSERT_NE(worker.find_comm_session(comm), nullptr);
        EXPECT_EQ(worker.comm_cleanup_unconfirmed_, rc == COMM_RECLAMATION_UNCONFIRMED);
        g_comm_rc = 0;
        if (rc == COMM_INITIALIZATION_ABORT_REQUIRED) {
            EXPECT_NO_THROW(worker.comm_abort_domain_windows(comm, 1, 2, 0));
            EXPECT_EQ(g_comm_abort_calls, 1);
            EXPECT_NO_THROW(worker.finalize());
        } else if (rc == COMM_RECLAMATION_UNCONFIRMED) {
            EXPECT_THROW(worker.comm_abort_domain_windows(comm, 1, 2, 0), std::runtime_error);
            EXPECT_EQ(g_comm_abort_calls, 0);
            EXPECT_THROW(worker.finalize(), std::runtime_error);
        }
    }
}

TEST(NativeRunOperationLeaseTest, DomainAllocationOwnershipPrecedesOutputValidation) {
    ChipWorker worker;
    prime(worker);
    worker.comm_destroy_fn_ = stub_destroy_comm;
    worker.comm_alloc_domain_windows_fn_ = stub_alloc_domain;
    worker.comm_abort_domain_windows_fn_ = stub_abort_domain;
    int comm_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
    uint64_t ownership = 0;
    EXPECT_THROW(worker.comm_alloc_domain_windows(comm, 1, {0, 1}, 0, 4096, 2, &ownership), std::runtime_error);
    EXPECT_EQ(__atomic_load_n(&ownership, __ATOMIC_ACQUIRE), 1u);
    EXPECT_NO_THROW(worker.comm_abort_domain_windows(comm, 1, 2, 0));

    worker.comm_alloc_domain_windows_fn_ = [](void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t, uint32_t,
                                              uint64_t *ctx, uint64_t *window, size_t *size,
                                              const CommWorkspaceConfig *config) {
        EXPECT_NE(config, nullptr);
        if (config) {
            EXPECT_EQ(config->urma_jetties_per_aiv, 2u);
            EXPECT_EQ(config->urma_sq_depth, 512u);
            EXPECT_EQ(config->ccu_mode, COMM_CCU_MODE_SCHED);
        }
        *ctx = 0x100;
        *window = 0x200;
        *size = 4096;
        return 0;
    };
    ownership = 0;
    const CommWorkspaceConfig config{2, 512, COMM_CCU_MODE_SCHED, 1, 0, {}};
    const auto result = worker.comm_alloc_domain_windows(comm, 2, {0, 1}, 0, 4096, 2, &ownership, {}, &config);
    EXPECT_EQ(std::get<0>(result), 0x100u);
    EXPECT_EQ(std::get<1>(result), 0x200u);
    EXPECT_EQ(__atomic_load_n(&ownership, __ATOMIC_ACQUIRE), 1u);
}

TEST(NativeRunOperationLeaseTest, FailedCommCleanupRetainsOwnerStreamAndDeviceAcrossClose) {
    for (int operation = 0; operation < 6; ++operation) {
        SCOPED_TRACE(operation);
        const auto module = std::make_shared<RuntimeModule>(nullptr);
        {
            int memory_calls = 0;
            ChipWorker worker;
            worker.runtime_module_ = module;
            prime(worker);
            worker.device_ctx_ = &memory_calls;
            worker.comm_get_local_window_base_fn_ = [](void *, uint64_t *addr) {
                *addr = 0x200;
                return 0;
            };
            worker.copy_to_device_ctx_fn_ =
                worker.copy_from_device_ctx_fn_ = [](void *ctx, void *, const void *, size_t) {
                    ++*static_cast<int *>(ctx);
                    return 0;
                };
            worker.device_malloc_ctx_fn_ = [](void *ctx, size_t) {
                ++*static_cast<int *>(ctx);
                return ctx;
            };
            worker.finalize_device_fn_ = stub_finalize_device;
            worker.comm_destroy_fn_ = stub_destroy_comm;
            worker.comm_release_domain_windows_fn_ = stub_release_domain;
            worker.comm_alloc_domain_windows_fn_ = stub_alloc_domain;
            worker.destroy_comm_stream_fn_ = stub_destroy_comm_stream;
            int comm_placeholder = 0;
            int stream_placeholder = 0;
            const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
            ASSERT_NE(worker.create_comm_session(&comm_placeholder, &stream_placeholder, true), nullptr);
            worker.base_comm_handle_ = comm;
            const auto window = worker.comm_get_local_window_base(comm);
            const auto host = reinterpret_cast<uint64_t>(&comm_placeholder);
            worker.copy_to(window, host, sizeof(comm_placeholder));
            worker.copy_from(host, window, sizeof(comm_placeholder));
            EXPECT_NE(worker.malloc(4096), 0u);
            ASSERT_EQ(memory_calls, 3);
            memory_calls = 0;
            g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
            if (operation == 0) {
                EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
            } else if (operation == 1) {
                EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), std::runtime_error);
            } else if (operation == 2) {
                EXPECT_THROW(worker.comm_alloc_domain_windows(comm, 1, {0, 1}, 0, 4096, 2), std::runtime_error);
            } else if (operation == 3) {
                worker.comm_barrier_fn_ = [](void *) -> int {
                    return COMM_RECLAMATION_UNCONFIRMED;
                };
                EXPECT_THROW(worker.comm_barrier(comm), std::runtime_error);
            } else if (operation == 4) {
                worker.comm_alloc_windows_fn_ = [](void *, size_t, uint64_t *) -> int {
                    return COMM_RECLAMATION_UNCONFIRMED;
                };
                EXPECT_THROW(worker.comm_alloc_windows(comm, 4096), std::runtime_error);
            } else {
                worker.comm_derive_context_fn_ = [](void *, const uint32_t *, size_t, uint32_t, size_t, size_t,
                                                    uint64_t *) -> int {
                    return COMM_RECLAMATION_UNCONFIRMED;
                };
                EXPECT_THROW(worker.comm_derive_context(comm, {0, 1}, 0, 0, 4096), std::runtime_error);
            }
            EXPECT_FALSE(worker.communication_cleanup_confirmed());
            EXPECT_THROW(worker.copy_to(window, host, sizeof(comm_placeholder)), std::runtime_error);
            EXPECT_THROW(worker.copy_from(host, window, sizeof(comm_placeholder)), std::runtime_error);
            EXPECT_THROW(worker.malloc(4096), std::runtime_error);
            EXPECT_EQ(memory_calls, 0);
            EXPECT_FALSE(module->unload_allowed_);
            ASSERT_NE(worker.find_comm_session(comm), nullptr);
            EXPECT_EQ(worker.find_comm_session(comm)->handle, &comm_placeholder);
            EXPECT_EQ(worker.find_comm_session(comm)->stream, &stream_placeholder);
            EXPECT_EQ(worker.base_comm_handle_, comm);
            EXPECT_EQ(g_comm_stream_free_calls, 0);
            const int cleanup_calls = g_comm_free_calls;
            const int allocation_calls = g_comm_alloc_calls;
            EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
            EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), std::runtime_error);
            EXPECT_THROW(worker.comm_alloc_domain_windows(comm, 2, {0, 1}, 0, 4096, 2), std::runtime_error);
            EXPECT_THROW(prepare(worker, 0, 1), std::runtime_error);
            EXPECT_THROW(worker.finalize(), std::runtime_error);
            EXPECT_THROW(worker.finalize(), std::runtime_error);
            EXPECT_EQ(g_comm_free_calls, cleanup_calls);
            EXPECT_EQ(g_comm_alloc_calls, allocation_calls);
            EXPECT_EQ(g_device_finalize_calls, 0);
            EXPECT_EQ(g_destroy_context_calls, 0);
            EXPECT_FALSE(module->unload_allowed_);
        }
        EXPECT_EQ(g_comm_stream_free_calls, 0);
        EXPECT_EQ(g_device_finalize_calls, 0);
        EXPECT_EQ(g_destroy_context_calls, 0);
        EXPECT_FALSE(module->unload_allowed_);
    }
}

TEST(NativeRunOperationLeaseTest, FinalizeStopsBeforeBaseWhenChildCommCleanupIsUnconfirmed) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_destroy_fn_ = stub_destroy_comm;
    worker.destroy_comm_stream_fn_ = stub_destroy_comm_stream;
    int base = 0;
    int child = 0;
    int stream = 0;
    ASSERT_NE(worker.create_comm_session(&base, &stream, true), nullptr);
    ASSERT_NE(worker.create_comm_session(&child, &stream, false), nullptr);
    worker.base_comm_handle_ = reinterpret_cast<uint64_t>(&base);
    g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_comm_free_calls, 1);
    EXPECT_EQ(worker.comm_sessions_.size(), 2u);
    EXPECT_EQ(worker.comm_session_index_.size(), 2u);
    EXPECT_EQ(g_comm_stream_free_calls, 0);
    EXPECT_EQ(g_device_finalize_calls, 0);
    EXPECT_EQ(g_destroy_context_calls, 0);
}

TEST(NativeRunOperationLeaseTest, ConsumedCommErrorStillReleasesSessionAndStream) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_destroy_fn_ = stub_destroy_comm;
    worker.destroy_comm_stream_fn_ = stub_destroy_comm_stream;
    int comm_placeholder = 0;
    int stream_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, &stream_placeholder, true), nullptr);
    worker.base_comm_handle_ = comm;
    g_comm_rc = -1;
    EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
    EXPECT_EQ(worker.find_comm_session(comm), nullptr);
    EXPECT_EQ(worker.base_comm_handle_, 0u);
    EXPECT_EQ(g_comm_stream_free_calls, 1);
    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_comm_free_calls, 1);
    EXPECT_EQ(g_device_finalize_calls, 1);
    EXPECT_EQ(g_destroy_context_calls, 1);
}

TEST(NativeRunOperationLeaseTest, FailedCommStreamDestroyRetainsStreamWithoutRetryingConsumedHandle) {
    static std::vector<void *> notified_handles;
    for (int backend_rc : {0, -1}) {
        SCOPED_TRACE(backend_rc);
        notified_handles.clear();
        ChipWorker worker;
        prime(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        worker.comm_destroy_fn_ = stub_destroy_comm;
        worker.destroy_comm_stream_fn_ = stub_destroy_comm_stream;
        worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
            notified_handles.push_back(handle);
        };
        int comm_placeholder = 0;
        int stream_placeholder = 0;
        const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
        ASSERT_NE(worker.create_comm_session(&comm_placeholder, &stream_placeholder, true), nullptr);
        worker.base_comm_handle_ = comm;
        g_comm_rc = backend_rc;
        g_comm_stream_rc = -7;
        EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
        ASSERT_EQ(worker.comm_sessions_.size(), 1u);
        EXPECT_EQ(worker.comm_sessions_[0].handle, nullptr);
        EXPECT_EQ(worker.comm_sessions_[0].stream, &stream_placeholder);
        EXPECT_EQ(worker.find_comm_session(comm), nullptr);
        EXPECT_EQ(worker.base_comm_handle_, 0u);
        EXPECT_EQ(g_comm_free_calls, 1);
        EXPECT_EQ(g_comm_stream_free_calls, 1);
        EXPECT_TRUE(notified_handles.empty());
        EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
        EXPECT_TRUE(notified_handles.empty());
        EXPECT_THROW(worker.finalize(), std::runtime_error);
        EXPECT_EQ(g_comm_free_calls, 1);
        EXPECT_EQ(g_comm_stream_free_calls, 1);
        EXPECT_EQ(g_device_finalize_calls, 0);
        EXPECT_EQ(g_destroy_context_calls, 0);
        EXPECT_FALSE(worker.runtime_module_->unload_allowed_);
    }
}

TEST(NativeRunOperationLeaseTest, UntrackedCommCleanupFailureRegistersRetainedOwner) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_destroy_fn_ = stub_destroy_comm;
    int comm_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
    EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
    ASSERT_NE(worker.find_comm_session(comm), nullptr);
    EXPECT_EQ(worker.find_comm_session(comm)->handle, &comm_placeholder);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_comm_free_calls, 1);
    EXPECT_EQ(g_device_finalize_calls, 0);
}

TEST(NativeRunOperationLeaseTest, FailedCommInitRetainsStreamWhenRollbackFails) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.destroy_comm_stream_fn_ = stub_destroy_comm_stream;
    static int stream_placeholder = 0;
    worker.ensure_acl_ready_fn_ = [](void *, int) {
        return 0;
    };
    worker.create_comm_stream_fn_ = [](void *) -> void * {
        return &stream_placeholder;
    };
    worker.comm_init_fn_ = [](int, int, void *, const char *) -> void * {
        return nullptr;
    };
    g_comm_stream_rc = -7;
    EXPECT_THROW(worker.create_base_comm(0, 2, "unused"), std::runtime_error);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(worker.comm_sessions_[0].handle, nullptr);
    EXPECT_EQ(worker.comm_sessions_[0].stream, &stream_placeholder);
    EXPECT_EQ(g_comm_stream_free_calls, 1);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_comm_stream_free_calls, 1);
    EXPECT_EQ(g_device_finalize_calls, 0);
    EXPECT_EQ(g_destroy_context_calls, 0);
}

TEST(NativeRunOperationLeaseTest, DuplicateCommCleanupFailureRetainsBothStreams) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.comm_destroy_fn_ = stub_destroy_comm;
    worker.destroy_comm_stream_fn_ = stub_destroy_comm_stream;
    static int comm_placeholder = 0;
    static int new_stream_placeholder = 0;
    int old_stream_placeholder = 0;
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, &old_stream_placeholder, false), nullptr);
    worker.ensure_acl_ready_fn_ = [](void *, int) {
        return 0;
    };
    worker.create_comm_stream_fn_ = [](void *) -> void * {
        return &new_stream_placeholder;
    };
    worker.comm_init_fn_ = [](int, int, void *, const char *) -> void * {
        return &comm_placeholder;
    };
    g_comm_rc = COMM_RECLAMATION_UNCONFIRMED;
    EXPECT_THROW(worker.create_base_comm(0, 2, "unused"), std::runtime_error);
    EXPECT_EQ(g_comm_free_calls, 1);
    EXPECT_EQ(g_comm_stream_free_calls, 0);
    ASSERT_EQ(worker.comm_sessions_.size(), 2u);
    EXPECT_EQ(worker.comm_sessions_[0].stream, &old_stream_placeholder);
    EXPECT_EQ(worker.comm_sessions_[1].stream, &new_stream_placeholder);
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_comm_free_calls, 1);
    EXPECT_EQ(g_device_finalize_calls, 0);
}

// A run the sweep could not prove destroyed still owns whatever its carrier holds, and that
// carrier still lives in this worker's run storage. The close therefore refuses the whole
// reclamation below it rather than freeing those resources twice or unloading their owner.
TEST(NativeRunOperationLeaseTest, WholeCloseRetainsAnUnprovenRunWhenDeviceTeardownRefuses) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    g_device_finalize_rc = -9;
    worker.destroy_device_context_fn_ = stub_destroy_device_context;
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);
    worker.launch_native_run(run);

    g_finalize_destroys = false;
    g_finalize_corrupts = true;
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_device_finalize_calls, 1);
    EXPECT_EQ(g_destroy_context_calls, 0) << "the context was destroyed behind an undestroyed run";
    EXPECT_NE(worker.device_ctx_, nullptr);
    ASSERT_FALSE(worker.runtime_bufs_.empty());
    EXPECT_EQ(worker.runtime_bufs_[0].data(), nullptr) << "an unproven carrier was cached for reuse";
    EXPECT_TRUE(worker.has_isolated_native_run());
    // The refusal is not a one-shot: a second close sees the same unproven run and refuses again
    // without re-entering the partially executed destructor. The common close may retry its proof.
    EXPECT_THROW(worker.finalize(), std::runtime_error);
    EXPECT_EQ(g_device_finalize_calls, 2);
    EXPECT_EQ(g_finalize_calls, 1) << "an isolated run was handed to the runtime again";
    // The fixture's worker is destroyed holding the isolated run, which is what production does
    // too; its destructor absorbs the same refusal.
}

// This zero models the strengthened common-close contract, not the business
// verdict: the real architecture/probe consumer separately proves reset.
TEST(NativeRunOperationLeaseTest, ConfirmedTerminalCloseNeverReentersAPartialDestructor) {
    ChipWorker worker;
    prime(worker);
    worker.finalize_device_fn_ = stub_finalize_device;
    worker.destroy_device_context_fn_ = stub_destroy_device_context;
    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    void *carrier = reinterpret_cast<void *>(worker.runtime_buffer_addr(run));
    g_finalize_destroys = false;
    g_finalize_corrupts = true;
    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_finalize_calls, 1);
    EXPECT_EQ(g_device_finalize_calls, 1);
    EXPECT_EQ(g_destroy_context_calls, 1);
    EXPECT_EQ(worker.device_ctx_, nullptr);
    EXPECT_EQ(worker.unproven_native_run_count(), 0u);
    EXPECT_NO_THROW(worker.finalize());
    EXPECT_EQ(g_finalize_calls, 1);
    EXPECT_EQ(g_device_finalize_calls, 1);
    std::free(carrier);  // This stub carrier owns no real resources.
}

// Unproven teardown detaches the backing allocation. Its contents survive
// destruction of both the worker and the last handle.
TEST(NativeRunOperationLeaseTest, AnUnprovenRunsStorageOutlivesTheWorkerThatHeldIt) {
    static constexpr uint64_t kCarrierWitness = UINT64_C(0xA5A5C0FFEE5151A5);
    void *carrier = nullptr;
    {
        ChipWorker worker;
        prime(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        g_device_finalize_rc = -9;
        worker.destroy_device_context_fn_ = stub_destroy_device_context;
        const ChipWorkerNativeRun run = prepare(worker, 0, 1);
        worker.launch_native_run(run);
        carrier = reinterpret_cast<void *>(worker.runtime_buffer_addr(run));
        ASSERT_NE(carrier, nullptr);

        // A teardown that leaves the tag unreadable: the run is isolated, and
        // whether anything still reaches the carrier is exactly what the host
        // cannot tell.
        g_finalize_destroys = false;
        g_finalize_corrupts = true;
        EXPECT_THROW(worker.finalize(), std::runtime_error);

        EXPECT_EQ(worker.runtime_buffer_addr(run), 0u);
        ASSERT_EQ(worker.native_runs_.size(), 1u);
        EXPECT_EQ((*worker.native_runs_.begin())->storage.data(), nullptr)
            << "the carrier's storage is still owned by a worker that is about to be destroyed";
        std::memcpy(carrier, &kCarrierWitness, sizeof(kCarrierWitness));
    }

    uint64_t witness = 0;
    std::memcpy(&witness, carrier, sizeof(witness));
    EXPECT_EQ(witness, kCarrierWitness) << "the abandoned run storage did not survive its owner";
    // This case owns the leak it just proved, so it is the one that frees it.
    std::free(carrier);
}

// A launch error outranks the later explicit observer's error, independently of
// which operation first established physical completion.
TEST(NativeRunOperationLeaseTest, FailedLaunchThatCompletedKeepsItsOwnError) {
    ChipWorker worker;
    prime(worker);
    const ChipWorkerNativeRun run = prepare(worker, 0, 1);

    g_launch_rc = -11;
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    EXPECT_THROW(worker.launch_native_run(run), std::runtime_error);
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
    EXPECT_TRUE(worker.poll_native_run(run));
    g_wait_rc = -12;
    expect_finalize_error(worker, run, -11);
    EXPECT_EQ(g_wait_calls, 1);
}

// Model the checked sim wait's early binding failure using the existing backend
// stubs, while exercising the production ChipWorker state machine.
TEST(NativeRunOperationLeaseTest, IncompleteWaitRemainsRetryable) {
    ChipWorker worker;
    prime(worker);
    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_wait_rc = SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    EXPECT_THROW(worker.wait_native_run(run), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_FALSE(worker.poll_native_run(run));
    // A second caller must reach the backend while it still owes a drain.
    EXPECT_THROW(worker.wait_native_run(run), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 2);
    // A later successful wait must complete without retaining the transient error.
    g_wait_rc = 0;
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    EXPECT_NO_THROW(worker.wait_native_run(run));
    EXPECT_EQ(g_wait_calls, 3);
    EXPECT_TRUE(worker.poll_native_run(run));
    EXPECT_NO_THROW(worker.finalize_native_run(run));
}

TEST(NativeRunOperationLeaseTest, FinalizeIncompleteWaitRemainsRetryable) {
    ChipWorker worker;
    prime(worker);
    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_wait_rc = SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    g_finalize_rc = PTO_RUNTIME_ERR_INTERNAL;
    g_finalize_destroys = false;
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 1);
    EXPECT_FALSE(worker.poll_native_run(run));
    EXPECT_EQ(g_finalize_calls, 0);
    EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
    EXPECT_EQ(g_wait_calls, 2);
    g_wait_rc = 0;
    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    g_finalize_rc = 0;
    g_finalize_destroys = true;
    EXPECT_NO_THROW(worker.finalize_native_run(run));
    EXPECT_EQ(g_wait_calls, 3);
    EXPECT_EQ(g_finalize_calls, 1);
}

TEST(NativeRunOperationLeaseTest, CompletedExecutionErrorStaysComplete) {
    for (int error : {-7, static_cast<int>(PTO_RUNTIME_ERR_INTERNAL)}) {
        ChipWorker worker;
        prime(worker);
        const auto run = prepare(worker, 0, 1);
        worker.launch_native_run(run);
        g_wait_rc = error;
        g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
        EXPECT_NO_THROW(worker.wait_native_run(run));
        g_poll_rc = SIMPLER_NATIVE_RUN_POLL_ERROR;
        EXPECT_TRUE(worker.poll_native_run(run));
        EXPECT_NO_THROW(worker.wait_native_run(run));
        EXPECT_EQ(g_wait_calls, 1);
        EXPECT_THROW(worker.finalize_native_run(run), std::runtime_error);
        EXPECT_EQ(g_finalize_calls, 1);
    }
}

TEST(NativeRunOperationLeaseTest, UnconfirmedReclamationNotifiesCommBackendForPeers) {
    static std::vector<void *> notified_handles;
    notified_handles.clear();

    ChipWorker worker;
    prime(worker);
    int comm_placeholder = 0;
    int stream_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, &stream_placeholder, true), nullptr);
    worker.base_comm_handle_ = comm;
    worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
        notified_handles.push_back(handle);
    };
    worker.comm_release_domain_windows_fn_ = stub_release_domain;
    worker.comm_destroy_fn_ = stub_destroy_comm;

    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    g_wait_throws = true;
    worker.cleanup_native_runs_noexcept();
    ASSERT_GT(worker.unproven_native_run_count(), 0u);

    EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), std::runtime_error);
    ASSERT_FALSE(notified_handles.empty());
    EXPECT_EQ(notified_handles.front(), &comm_placeholder);

    notified_handles.clear();
    EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
    ASSERT_FALSE(notified_handles.empty());
    EXPECT_EQ(notified_handles.front(), &comm_placeholder);
}

TEST(NativeRunOperationLeaseTest, PrematureReleaseDuringLiveRunDoesNotPoisonRetryAfterFinalize) {
    static std::vector<void *> notified_handles;
    notified_handles.clear();

    ChipWorker worker;
    prime(worker);
    int comm_placeholder = 0;
    int stream_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, &stream_placeholder, true), nullptr);
    worker.base_comm_handle_ = comm;
    worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
        notified_handles.push_back(handle);
    };
    worker.comm_release_domain_windows_fn_ = stub_release_domain;
    worker.comm_destroy_fn_ = stub_destroy_comm;

    const auto run = prepare(worker, 0, 1);
    worker.launch_native_run(run);
    EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), std::runtime_error);
    EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
    EXPECT_TRUE(notified_handles.empty());

    g_poll_rc = SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    EXPECT_NO_THROW(worker.finalize_native_run(run));
    EXPECT_NO_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0));
    EXPECT_NO_THROW(worker.comm_destroy(comm));
    EXPECT_TRUE(notified_handles.empty());
}

TEST(NativeRunOperationLeaseTest, ConsumedCommDestroyFailureDoesNotNotifyFreedHandle) {
    static std::vector<void *> notified_handles;
    static void *consumed_target = nullptr;
    static bool consumed_freed = false;
    notified_handles.clear();
    consumed_freed = false;

    ChipWorker worker;
    prime(worker);
    int retained_handle = 0;
    int consumed_handle = 0;
    int stream_placeholder = 0;
    consumed_target = &consumed_handle;
    ASSERT_NE(worker.create_comm_session(&retained_handle, nullptr, true), nullptr);
    worker.base_comm_handle_ = reinterpret_cast<uint64_t>(&retained_handle);
    ASSERT_NE(worker.create_comm_session(&consumed_handle, &stream_placeholder, false), nullptr);

    worker.comm_destroy_fn_ = [](void *handle) {
        if (handle == consumed_target) {
            consumed_freed = true;
            return -1;
        }
        return 0;
    };
    worker.destroy_comm_stream_fn_ = [](void *, void *) {
        return -1;
    };
    worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
        if (handle == consumed_target && consumed_freed) {
            ADD_FAILURE() << "notified an already consumed handle";
        }
        notified_handles.push_back(handle);
    };

    EXPECT_THROW(worker.comm_destroy(reinterpret_cast<uint64_t>(&consumed_handle)), std::runtime_error);
    EXPECT_TRUE(consumed_freed);
    EXPECT_EQ(notified_handles, (std::vector<void *>{&retained_handle}));
}

TEST(NativeRunOperationLeaseTest, ForeignProcessDestructorDoesNotNotifyParentCommFailure) {
    static std::vector<void *> notified_handles;
    notified_handles.clear();

    int comm_placeholder = 0;
    {
        ChipWorker worker;
        prime(worker);
        ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
        worker.base_comm_handle_ = reinterpret_cast<uint64_t>(&comm_placeholder);
        worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
            notified_handles.push_back(handle);
        };
        ChipWorker::ExecutionEnvironment foreign{};
        foreign.process_id = static_cast<uint64_t>(getpid()) + 1;
        worker.execution_environment_ = foreign;
    }
    EXPECT_TRUE(notified_handles.empty());
}

TEST(NativeRunOperationLeaseTest, UntrackedConsumedCommDestroyFailureDoesNotNotifyFreedHandle) {
    static std::vector<void *> notified_handles;
    static void *consumed_target = nullptr;
    static bool consumed_freed = false;
    notified_handles.clear();
    consumed_freed = false;

    int retained_handle = 0;
    int consumed_handle = 0;
    int unconsumed_handle = 0;
    consumed_target = &consumed_handle;

    {
        ChipWorker worker;
        prime(worker);
        ASSERT_NE(worker.create_comm_session(&retained_handle, nullptr, true), nullptr);
        worker.base_comm_handle_ = reinterpret_cast<uint64_t>(&retained_handle);
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *, uint64_t) {
            return 0;
        };
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *, uint64_t, int) {
            return 0;
        };
        worker.comm_destroy_fn_ = [](void *handle) -> int {
            if (handle == consumed_target) {
                consumed_freed = true;
                return -1;
            }
            return COMM_RECLAMATION_UNCONFIRMED;
        };
        worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
            if (handle == consumed_target && consumed_freed) {
                ADD_FAILURE() << "notified an already consumed untracked handle";
            }
            notified_handles.push_back(handle);
        };

        EXPECT_THROW(worker.comm_destroy(reinterpret_cast<uint64_t>(&consumed_handle)), std::runtime_error);
        EXPECT_TRUE(consumed_freed);
        EXPECT_EQ(notified_handles, (std::vector<void *>{&retained_handle}));

        notified_handles.clear();
        worker.notify_comm_cleanup_failed();
        EXPECT_EQ(notified_handles, (std::vector<void *>{&retained_handle}));
    }

    notified_handles.clear();
    {
        ChipWorker worker;
        prime(worker);
        ASSERT_NE(worker.create_comm_session(&retained_handle, nullptr, true), nullptr);
        worker.base_comm_handle_ = reinterpret_cast<uint64_t>(&retained_handle);
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *, uint64_t) {
            return 0;
        };
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *, uint64_t, int) {
            return 0;
        };
        worker.comm_destroy_fn_ = [](void *) -> int {
            return COMM_RECLAMATION_UNCONFIRMED;
        };
        worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
            notified_handles.push_back(handle);
        };

        EXPECT_THROW(worker.comm_destroy(reinterpret_cast<uint64_t>(&unconsumed_handle)), std::runtime_error);
        EXPECT_EQ(notified_handles, (std::vector<void *>{&retained_handle, &unconsumed_handle}));
    }
}

TEST(NativeRunOperationLeaseTest, PoisonedLaneWithRecoverableCcuRunStillBlocksCommReclamationWithoutNotifying) {
    static std::vector<void *> notified_handles;
    notified_handles.clear();

    ChipWorker worker;
    prime(worker);
    int comm_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
    worker.base_comm_handle_ = comm;
    worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
        notified_handles.push_back(handle);
    };
    worker.comm_release_domain_windows_fn_ = stub_release_domain;
    worker.comm_destroy_fn_ = stub_destroy_comm;
    worker.comm_control_ccu_run_fn_ = [](void *, uint64_t, uint32_t, uint64_t) {
        return 0;
    };
    worker.finalize_device_fn_ = stub_finalize_device;

    ASSERT_EQ(worker.control_ccu_run(comm, 2, 1, 3), 0);
    worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
    ChipStorageTaskArgs args{};
    ChipRun run = worker.run_lane_->submit(1, args, CallConfig{});
    g_wait_rc = -5;
    EXPECT_THROW(run.wait_until(ChipRun::Deadline::max()), std::runtime_error);
    ASSERT_TRUE(worker.run_lane_->poisoned());
    ASSERT_EQ(worker.unproven_native_run_count(), 0u);

    EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), std::runtime_error);
    EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
    EXPECT_EQ(g_comm_free_calls, 0);
    EXPECT_TRUE(notified_handles.empty());

    worker.control_ccu_terminal(ChipWorker::kCcuConfirmProducersStopped);
    worker.control_ccu_terminal(ChipWorker::kCcuStopMissions);
    worker.reclaim_stopped_ccu_owners();

    EXPECT_NO_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0));
    EXPECT_NO_THROW(worker.comm_destroy(comm));
    EXPECT_EQ(g_comm_free_calls, 2);
    EXPECT_TRUE(notified_handles.empty());
}

TEST(NativeRunOperationLeaseTest, EnrolledReleaseAllowsDestroyOnMarkerCleanupFailureWhileGenericErrorStaysUnconfirmed) {
    static std::vector<void *> notified_handles;
    static int finish_confirmed = -1;

    // Case 1: COMM_RECLAMATION_MARKER_CLEANUP_FAILED settles confirmed=1,
    // does not poison or notify peers, and permits subsequent comm_destroy.
    {
        notified_handles.clear();
        finish_confirmed = -1;
        ChipWorker worker;
        prime(worker);
        int comm_placeholder = 0;
        const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
        ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
        worker.base_comm_handle_ = comm;
        worker.device_domain_owner_registered_ctx_fn_ = [](void *, uint64_t, uint64_t) {
            return 1;
        };
        worker.device_begin_domain_release_ctx_fn_ = [](void *, uint64_t, uint64_t) {
            return 0;
        };
        worker.device_finish_domain_release_ctx_fn_ = [](void *, uint64_t, uint64_t, int confirmed) {
            finish_confirmed = confirmed;
            return 0;
        };
        int session_confirmed = -1;
        static int *session_confirmed_ptr = nullptr;
        session_confirmed_ptr = &session_confirmed;
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *, uint64_t) {
            return 0;
        };
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *, uint64_t, int confirmed) {
            *session_confirmed_ptr = confirmed;
            return 0;
        };
        worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
            notified_handles.push_back(handle);
        };
        worker.comm_release_domain_windows_fn_ = stub_release_domain;
        worker.comm_destroy_fn_ = stub_destroy_comm;

        g_comm_rc = COMM_RECLAMATION_MARKER_CLEANUP_FAILED;
        EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), CommMarkerCleanupError);
        EXPECT_EQ(finish_confirmed, 1);
        EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
        EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
        EXPECT_TRUE(notified_handles.empty());

        EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
        EXPECT_EQ(session_confirmed, 1);
        EXPECT_EQ(g_comm_free_calls, 2);
        EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
        EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
        EXPECT_TRUE(notified_handles.empty());
    }

    // Cases 2 and 3: generic -1 and COMM_RECLAMATION_UNCONFIRMED stay fail-closed
    // on an enrolled allocation (confirmed=0, poisoned, peer notified).
    for (int failure_rc : {-1, static_cast<int>(COMM_RECLAMATION_UNCONFIRMED)}) {
        notified_handles.clear();
        finish_confirmed = -1;
        ChipWorker worker;
        prime(worker);
        int comm_placeholder = 0;
        const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
        ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
        worker.base_comm_handle_ = comm;
        worker.device_domain_owner_registered_ctx_fn_ = [](void *, uint64_t, uint64_t) {
            return 1;
        };
        worker.device_begin_domain_release_ctx_fn_ = [](void *, uint64_t, uint64_t) {
            return 0;
        };
        worker.device_finish_domain_release_ctx_fn_ = [](void *, uint64_t, uint64_t, int confirmed) {
            finish_confirmed = confirmed;
            return 0;
        };
        worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
            notified_handles.push_back(handle);
        };
        worker.comm_release_domain_windows_fn_ = stub_release_domain;
        worker.comm_destroy_fn_ = stub_destroy_comm;

        g_comm_rc = failure_rc;
        EXPECT_THROW(worker.comm_release_domain_windows(comm, 1, 2, 0), std::runtime_error);
        EXPECT_EQ(finish_confirmed, 0);
        EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
        EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
        EXPECT_EQ(
            notified_handles,
            (std::vector<void *>(failure_rc == COMM_RECLAMATION_UNCONFIRMED ? 2 : 1, &comm_placeholder))
        );
        EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
        EXPECT_EQ(g_comm_free_calls, 1);
    }
}

TEST(NativeRunOperationLeaseTest, FinalizeSurfacesSessionMarkerCleanupErrorAfterDisposingAllSessions) {
    static std::vector<void *> notified_handles;
    static std::vector<void *> destroyed_order;
    static std::vector<int> session_confirmed;
    notified_handles.clear();
    destroyed_order.clear();
    session_confirmed.clear();

    int comm0 = 0;
    int comm1 = 0;
    const uint64_t handle0 = reinterpret_cast<uint64_t>(&comm0);
    const uint64_t handle1 = reinterpret_cast<uint64_t>(&comm1);
    {
        ChipWorker worker;
        prime(worker);
        ASSERT_NE(worker.create_comm_session(&comm0, nullptr, true), nullptr);
        ASSERT_NE(worker.create_comm_session(&comm1, nullptr, false), nullptr);
        worker.base_comm_handle_ = handle0;
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *, uint64_t) {
            return 0;
        };
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *, uint64_t, int confirmed) {
            session_confirmed.push_back(confirmed);
            return 0;
        };
        worker.comm_notify_cleanup_failed_fn_ = [](void *handle) {
            notified_handles.push_back(handle);
        };
        worker.comm_destroy_fn_ = [](void *handle) -> int {
            destroyed_order.push_back(handle);
            // Reverse iteration destroys comm1 first; return -9 on it so comm0 must still run.
            return destroyed_order.size() == 1 ? COMM_RECLAMATION_MARKER_CLEANUP_FAILED : 0;
        };
        worker.finalize_device_fn_ = stub_finalize_device;

        try {
            worker.finalize();
            FAIL() << "expected finalize() to surface comm marker cleanup failure";
        } catch (const std::runtime_error &err) {
            const std::string msg = err.what();
            EXPECT_NE(msg.find(std::to_string(COMM_RECLAMATION_MARKER_CLEANUP_FAILED)), std::string::npos) << msg;
            EXPECT_EQ(msg.find("unconfirmed"), std::string::npos) << msg;
        }
        EXPECT_TRUE(worker.finalized_);
        EXPECT_TRUE(worker.comm_sessions_.empty());
        EXPECT_EQ(destroyed_order, (std::vector<void *>{&comm1, &comm0}));
        EXPECT_EQ(session_confirmed, (std::vector<int>{1, 1}));
        EXPECT_EQ(g_device_finalize_calls, 1);
        EXPECT_EQ(g_destroy_context_calls, 1);
        EXPECT_TRUE(notified_handles.empty());
        EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
        EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
    }
    // Destructor after finalized_ = true must not re-destroy or notify peers.
    EXPECT_EQ(destroyed_order.size(), 2U);
    EXPECT_TRUE(notified_handles.empty());
}

TEST(NativeRunOperationLeaseTest, SessionReleaseConfirmsOnlyKnownReclamationAfterHandleConsumption) {
    for (const bool reclaimed : {true, false}) {
        ChipWorker worker;
        prime(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        worker.comm_destroy_fn_ = stub_destroy_comm;
        worker.destroy_comm_stream_fn_ = stub_destroy_comm_stream;
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *, uint64_t) {
            return 0;
        };
        static int outcome;
        outcome = -1;
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *, uint64_t, int status) {
            outcome = status;
            return 0;
        };
        int comm_placeholder = 0;
        int stream_placeholder = 0;
        const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
        ASSERT_NE(worker.create_comm_session(&comm_placeholder, &stream_placeholder, true), nullptr);
        worker.base_comm_handle_ = comm;
        g_comm_rc = reclaimed ? COMM_RECLAMATION_MARKER_CLEANUP_FAILED : -1;
        EXPECT_THROW(worker.comm_destroy(comm), std::runtime_error);
        EXPECT_EQ(worker.find_comm_session(comm), nullptr);
        EXPECT_EQ(worker.base_comm_handle_, 0u);
        EXPECT_EQ(outcome, reclaimed ? SIMPLER_DOMAIN_RELEASE_CONFIRMED : SIMPLER_DOMAIN_RELEASE_UNCONFIRMED);
        EXPECT_EQ(g_comm_stream_free_calls, reclaimed ? 1 : 0);
        EXPECT_EQ(worker.communication_cleanup_confirmed(), reclaimed);
        if (reclaimed) {
            EXPECT_NO_THROW(worker.finalize());
        } else {
            EXPECT_THROW(worker.finalize(), std::runtime_error);
        }
        EXPECT_EQ(g_comm_free_calls, 1);
        EXPECT_EQ(g_device_finalize_calls, reclaimed ? 1 : 0);
        EXPECT_EQ(g_destroy_context_calls, reclaimed ? 1 : 0);
    }
}

TEST(NativeRunOperationLeaseTest, SerialDomainAllocationWorksWithoutOwnerHooks) {
    ChipWorker worker;
    prime(worker);
    worker.comm_alloc_domain_windows_fn_ = stub_alloc_domain;
    uint64_t ownership = 0;
    const auto allocation_query = worker.comm_query_domain_allocation_fn_;
    worker.comm_query_domain_allocation_fn_ = nullptr;
    EXPECT_THROW(worker.comm_alloc_domain_windows(1, 1, {0}, 0, 4096, 0, &ownership), UnsupportedRuntimeOperation);
    EXPECT_EQ(g_comm_alloc_calls, 0);
    EXPECT_EQ(ownership, 0u);
    worker.comm_query_domain_allocation_fn_ = allocation_query;
    worker.device_register_domain_owner_ctx_fn_ = nullptr;
    worker.comm_alloc_domain_windows_fn_ = [](void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t bytes,
                                              uint32_t, uint64_t *ctx, uint64_t *base, size_t *actual,
                                              const CommWorkspaceConfig *) {
        *ctx = 0x100;
        *base = 0x200;
        *actual = bytes;
        return g_comm_rc;
    };
    worker.comm_release_domain_windows_fn_ = stub_release_domain;
    int comm_placeholder = 0;
    const uint64_t comm = reinterpret_cast<uint64_t>(&comm_placeholder);
    ASSERT_NE(worker.create_comm_session(&comm_placeholder, nullptr, true), nullptr);
    g_comm_rc = -1;
    EXPECT_THROW(worker.comm_alloc_domain_windows(comm, 1, {0}, 0, 4096, 0, &ownership), std::runtime_error);
    EXPECT_EQ(ownership, COMM_DOMAIN_REJECTED);
    EXPECT_TRUE(worker.joined_domain_spans_.empty());
    g_comm_rc = 0;
    EXPECT_NO_THROW(worker.comm_alloc_domain_windows(comm, 2, {0}, 0, 4096, 0, &ownership));
    EXPECT_EQ(ownership, COMM_DOMAIN_OWNED);
    EXPECT_EQ(worker.joined_comm_generation(), 0u);
    EXPECT_NO_THROW(worker.comm_release_domain_windows(comm, 2, 1, 0));
    EXPECT_TRUE(worker.joined_domain_spans_.empty());
}

TEST(NativeRunOperationLeaseTest, DomainRankArgumentErrorsLeaveReleaseAndAbortRetryable) {
    for (bool abort : {false, true}) {
        ChipWorker worker;
        prime(worker);
        worker.comm_alloc_domain_windows_fn_ = [](void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t bytes,
                                                  uint32_t, uint64_t *ctx, uint64_t *base, size_t *actual,
                                                  const CommWorkspaceConfig *) {
            *ctx = 0x100;
            *base = 0x200;
            *actual = bytes;
            return 0;
        };
        worker.device_domain_owner_registered_ctx_fn_ = [](void *, uint64_t, uint64_t) {
            return 1;
        };
        worker.device_begin_domain_release_ctx_fn_ = [](void *, uint64_t, uint64_t) {
            return 0;
        };
        worker.device_finish_domain_release_ctx_fn_ = [](void *, uint64_t, uint64_t, int reclaimed) {
            return reclaimed ? 0 : -1;
        };
        const auto release = [](void *, uint64_t, size_t count, uint32_t rank) {
            ++g_comm_free_calls;
            return count == 1 && rank == 0 ? 0 : -1;
        };
        worker.comm_release_domain_windows_fn_ = release;
        worker.comm_abort_domain_windows_fn_ = release;
        ASSERT_NO_THROW(worker.comm_alloc_domain_windows(1, 7, {0}, 0, 4096, 0));
        const auto dispose = [&](size_t count, uint32_t rank) {
            if (abort) worker.comm_abort_domain_windows(1, 7, count, rank);
            else worker.comm_release_domain_windows(1, 7, count, rank);
        };
        EXPECT_THROW(dispose(2, 0), std::invalid_argument);
        EXPECT_THROW(dispose(1, 1), std::invalid_argument);
        EXPECT_EQ(g_comm_free_calls, 0);
        EXPECT_NO_THROW(dispose(1, 0));
        EXPECT_EQ(g_comm_free_calls, 1);
    }
}

TEST(NativeRunOperationLeaseTest, HeapControlLeaseSerializesWithFinalizeAndSupportsQuery) {
    // Part 1a: Active probe_heap_bytes_fn_ holds ChipRunLane::state_->mu and HeapControlLease,
    // blocking finalize() until released (synchronized deterministically via CV, no wall-clock sleep).
    {
        struct ProbeGate {
            std::mutex mu;
            std::condition_variable cv;
            bool probe_entered{false};
            bool probe_release{false};
            bool finalize_entered_validate{false};
            std::thread::id probe_tid{};
            int finalize_calls_seen{-1};
        };
        static ProbeGate *g_gate_a = nullptr;
        ProbeGate gate;
        g_gate_a = &gate;

        ChipWorker worker;
        prime(worker);
        worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        worker.heap_sizing_supported_ = true;
        worker.validate_execution_context_fn_ = [](void *) -> int {
            if (g_gate_a != nullptr) {
                std::lock_guard<std::mutex> lk(g_gate_a->mu);
                if (g_gate_a->probe_entered && std::this_thread::get_id() != g_gate_a->probe_tid) {
                    g_gate_a->finalize_entered_validate = true;
                    g_gate_a->cv.notify_all();
                }
            }
            return 0;
        };
        worker.probe_heap_bytes_fn_ = [](void *, int32_t, const void *, SimplerHeapProbeReport *out,
                                         size_t size) -> int {
            if (size < sizeof(SimplerHeapProbeReport)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            {
                std::unique_lock<std::mutex> lk(g_gate_a->mu);
                g_gate_a->probe_tid = std::this_thread::get_id();
                g_gate_a->probe_entered = true;
                g_gate_a->cv.notify_all();
                g_gate_a->cv.wait(lk, [] {
                    return g_gate_a->probe_release;
                });
            }
            {
                std::lock_guard<std::mutex> lk(g_mu);
                g_gate_a->finalize_calls_seen = g_device_finalize_calls;
            }
            *out = {};
            out->schema = HEAP_PROBE_REPORT_SCHEMA;
            out->required_heap_bytes = 4096;
            out->configured_heap_bytes = 8192;
            return 0;
        };
        worker.set_heap_capacity_fn_ = [](void *, uint64_t) {
            return 0;
        };

        ASSERT_TRUE(worker.supports_heap_sizing());
        ChipStorageTaskArgs args;
        std::atomic<bool> probe_ok{false};
        std::thread probe_thread;
        std::thread finalize_thread;
        struct CleanupA {
            ProbeGate *gate;
            std::thread *t1;
            std::thread *t2;
            ProbeGate **slot;
            ~CleanupA() {
                {
                    std::lock_guard<std::mutex> lk(gate->mu);
                    gate->probe_release = true;
                    gate->cv.notify_all();
                }
                if (t1->joinable()) t1->join();
                if (t2->joinable()) t2->join();
                *slot = nullptr;
            }
        } cleanup{&gate, &probe_thread, &finalize_thread, &g_gate_a};

        probe_thread = std::thread([&]() {
            const SimplerHeapProbeReport rep = worker.probe_heap(1, &args);
            probe_ok.store(
                rep.required_heap_bytes == 4096 && rep.configured_heap_bytes == 8192, std::memory_order_release
            );
        });
        {
            std::unique_lock<std::mutex> lk(gate.mu);
            gate.cv.wait(lk, [&]() {
                return gate.probe_entered;
            });
        }

        std::atomic<bool> finalize_done{false};
        finalize_thread = std::thread([&]() {
            worker.finalize();
            finalize_done.store(true, std::memory_order_release);
        });
        {
            std::unique_lock<std::mutex> lk(gate.mu);
            gate.cv.wait(lk, [&]() {
                return gate.finalize_entered_validate;
            });
        }

        EXPECT_FALSE(finalize_done.load(std::memory_order_acquire));
        {
            std::lock_guard<std::mutex> lk(g_mu);
            EXPECT_EQ(g_device_finalize_calls, 0);
        }

        {
            std::lock_guard<std::mutex> lk(gate.mu);
            gate.probe_release = true;
            gate.cv.notify_all();
        }
        probe_thread.join();
        finalize_thread.join();
        g_gate_a = nullptr;

        EXPECT_TRUE(probe_ok.load(std::memory_order_acquire));
        EXPECT_TRUE(finalize_done.load(std::memory_order_acquire));
        EXPECT_EQ(gate.finalize_calls_seen, 0);
        EXPECT_EQ(g_device_finalize_calls, 1);
        EXPECT_EQ(g_destroy_context_calls, 1);
        EXPECT_FALSE(worker.supports_heap_sizing());
        EXPECT_THROW((void)worker.probe_heap(1, &args), std::runtime_error);
        EXPECT_THROW(worker.set_heap_capacity(4096), std::runtime_error);
    }

    // Part 1b: Pause probe_thread inside validate_execution_context_fn_ AFTER ++active_heap_controls_
    // and BEFORE with_idle_control() locks ChipRunLane::state_->mu, proving finalize() completes
    // run_lane_->close(), publishes native_runs_closing_ = true, and blocks specifically on
    // active_heap_controls_ == 0 before resetting run_lane_ or tearing down the device.
    {
        struct ValidateGate {
            std::mutex mu;
            std::condition_variable cv;
            bool probe_in_validate{false};
            bool probe_release{false};
            std::thread::id probe_tid{};
        };
        static ValidateGate *g_gate_b = nullptr;
        ValidateGate gate;
        g_gate_b = &gate;

        ChipWorker worker;
        prime(worker);
        worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        worker.heap_sizing_supported_ = true;
        worker.probe_heap_bytes_fn_ = [](void *, int32_t, const void *, SimplerHeapProbeReport *out,
                                         size_t size) -> int {
            if (size < sizeof(SimplerHeapProbeReport)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            *out = {};
            out->schema = HEAP_PROBE_REPORT_SCHEMA;
            return 0;
        };
        worker.set_heap_capacity_fn_ = [](void *, uint64_t) {
            return 0;
        };
        worker.validate_execution_context_fn_ = [](void *) -> int {
            if (g_gate_b != nullptr) {
                std::unique_lock<std::mutex> lk(g_gate_b->mu);
                if (std::this_thread::get_id() == g_gate_b->probe_tid) {
                    g_gate_b->probe_in_validate = true;
                    g_gate_b->cv.notify_all();
                    g_gate_b->cv.wait(lk, [] {
                        return g_gate_b->probe_release;
                    });
                }
            }
            return 0;
        };

        ChipStorageTaskArgs args;
        std::atomic<bool> probe_refused_closed_lane{false};
        std::atomic<bool> finalize_done{false};
        std::thread probe_thread;
        std::thread finalize_thread;
        struct CleanupB {
            ValidateGate *gate;
            std::thread *t1;
            std::thread *t2;
            ValidateGate **slot;
            ~CleanupB() {
                {
                    std::lock_guard<std::mutex> lk(gate->mu);
                    gate->probe_release = true;
                    gate->cv.notify_all();
                }
                if (t1->joinable()) t1->join();
                if (t2->joinable()) t2->join();
                *slot = nullptr;
            }
        } cleanup{&gate, &probe_thread, &finalize_thread, &g_gate_b};

        probe_thread = std::thread([&]() {
            {
                std::lock_guard<std::mutex> lk(gate.mu);
                gate.probe_tid = std::this_thread::get_id();
                gate.cv.notify_all();
            }
            try {
                (void)worker.probe_heap(1, &args);
            } catch (const std::runtime_error &) {
                probe_refused_closed_lane.store(true, std::memory_order_release);
            }
        });
        {
            std::unique_lock<std::mutex> lk(gate.mu);
            gate.cv.wait(lk, [&]() {
                return gate.probe_in_validate;
            });
        }

        finalize_thread = std::thread([&]() {
            worker.finalize();
            finalize_done.store(true, std::memory_order_release);
        });

        // Wait on the production condition variable until stop_and_cleanup_native_runs() has
        // closed run_lane_, set native_runs_closing_ = true, and parked on active_heap_controls_ == 0.
        {
            std::unique_lock<std::mutex> lk(worker.native_run_mu_);
            worker.native_run_ops_done_.wait(lk, [&]() {
                return worker.native_runs_closing_;
            });
            EXPECT_EQ(worker.active_heap_controls_, 1u);
            EXPECT_NE(worker.run_lane_, nullptr);
        }
        EXPECT_FALSE(finalize_done.load(std::memory_order_acquire));
        {
            std::lock_guard<std::mutex> lk(g_mu);
            EXPECT_EQ(g_device_finalize_calls, 0);
        }

        {
            std::lock_guard<std::mutex> lk(gate.mu);
            gate.probe_release = true;
            gate.cv.notify_all();
        }
        probe_thread.join();
        finalize_thread.join();
        g_gate_b = nullptr;

        EXPECT_TRUE(probe_refused_closed_lane.load(std::memory_order_acquire));
        EXPECT_TRUE(finalize_done.load(std::memory_order_acquire));
        EXPECT_EQ(g_device_finalize_calls, 1);
        EXPECT_EQ(g_destroy_context_calls, 1);
    }

    // Part 1c: require_heap_sizing_supported preserves ExecutionContextRefused / RuntimeError
    // over UnsupportedRuntimeOperation across quiesced, foreign-process, and foreign-context states.
    {
        ChipWorker worker;
        prime(worker);
        worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
        worker.heap_sizing_supported_ = true;
        worker.probe_heap_bytes_fn_ = [](void *, int32_t, const void *, SimplerHeapProbeReport *, size_t) -> int {
            return 0;
        };
        worker.set_heap_capacity_fn_ = [](void *, uint64_t) {
            return 0;
        };

        // After quiesce_host_uses(), initialized_ stays true while native_runs_closing_ becomes true.
        EXPECT_FALSE(worker.quiesce_host_uses());
        EXPECT_TRUE(worker.initialized_);
        EXPECT_FALSE(worker.supports_heap_sizing());
        auto expect_runtime_not_unsupported = [](const auto &fn) {
            try {
                fn();
                FAIL() << "expected std::runtime_error";
            } catch (const UnsupportedRuntimeOperation &) {
                FAIL() << "must not misclassify closing/quiesced worker as UnsupportedRuntimeOperation";
            } catch (const std::runtime_error &) {
                SUCCEED();
            }
        };
        ChipStorageTaskArgs args;
        expect_runtime_not_unsupported([&]() {
            worker.require_heap_sizing_supported("probe_heap");
        });
        expect_runtime_not_unsupported([&]() {
            (void)worker.probe_heap(1, &args);
        });
        expect_runtime_not_unsupported([&]() {
            worker.set_heap_capacity(4096);
        });

        // Foreign process must throw ExecutionContextRefused (never UnsupportedRuntimeOperation).
        ChipWorker foreign_worker;
        prime(foreign_worker);
        foreign_worker.run_lane_ = std::make_unique<ChipRunLane>(foreign_worker);
        foreign_worker.heap_sizing_supported_ = true;
        foreign_worker.probe_heap_bytes_fn_ = worker.probe_heap_bytes_fn_;
        foreign_worker.set_heap_capacity_fn_ = worker.set_heap_capacity_fn_;
        const uint64_t foreign_pid = static_cast<uint64_t>(getpid()) + 1u;
        foreign_worker.execution_environment_ = ChipWorker::ExecutionEnvironment{foreign_pid, 1, 1, 0, false};
        foreign_worker.execution_process_id_.store(foreign_pid, std::memory_order_release);
        EXPECT_FALSE(foreign_worker.supports_heap_sizing());
        EXPECT_THROW(foreign_worker.require_heap_sizing_supported("probe_heap"), ExecutionContextRefused);
        EXPECT_THROW((void)foreign_worker.probe_heap(1, &args), ExecutionContextRefused);
        EXPECT_THROW(foreign_worker.set_heap_capacity(4096), ExecutionContextRefused);
        // Prevent destructor from trying to close a foreign-process lane/worker.
        foreign_worker.run_lane_.reset();
        foreign_worker.initialized_ = false;
        foreign_worker.device_ctx_ = nullptr;
        foreign_worker.execution_environment_.reset();
        foreign_worker.execution_process_id_.store(0, std::memory_order_release);

        // Foreign execution context must throw ExecutionContextRefused even when heap_sizing_supported_ is false.
        ChipWorker bad_ctx_worker;
        prime(bad_ctx_worker);
        bad_ctx_worker.run_lane_ = std::make_unique<ChipRunLane>(bad_ctx_worker);
        bad_ctx_worker.heap_sizing_supported_ = false;
        g_context_rc = -1;
        EXPECT_THROW(bad_ctx_worker.require_heap_sizing_supported("probe_heap"), ExecutionContextRefused);
        g_context_rc = 0;
    }

    // Part 2: Concurrent race between probe_heap, set_heap_capacity, supports_heap_sizing,
    // and finalize() across teardown -> clear_runtime_binding() must remain TSan-clean.
    for (int iter = 0; iter < 10; ++iter) {
        ChipWorker worker;
        prime(worker);
        worker.execution_environment_ =
            ChipWorker::ExecutionEnvironment{static_cast<uint64_t>(getpid()), 1, 1, 0, false};
        worker.execution_process_id_.store(static_cast<uint64_t>(getpid()), std::memory_order_release);
        worker.run_lane_ = std::make_unique<ChipRunLane>(worker);
        worker.finalize_device_fn_ = stub_finalize_device;
        worker.heap_sizing_supported_ = true;
        worker.probe_heap_bytes_fn_ = [](void *, int32_t, const void *, SimplerHeapProbeReport *out,
                                         size_t size) -> int {
            if (size < sizeof(SimplerHeapProbeReport)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
            *out = {};
            out->schema = HEAP_PROBE_REPORT_SCHEMA;
            out->required_heap_bytes = 2048;
            return 0;
        };
        worker.set_heap_capacity_fn_ = [](void *, uint64_t) {
            return 0;
        };

        std::mutex ready_mu;
        std::condition_variable ready_cv;
        bool probe_ready = false;
        bool sizing_ready = false;
        std::atomic<bool> stop{false};
        std::atomic<bool> unexpected_error{false};
        ChipStorageTaskArgs args;
        std::thread probe_racer([&]() {
            bool notified = false;
            while (!stop.load(std::memory_order_acquire)) {
                try {
                    const SimplerHeapProbeReport rep = worker.probe_heap(1, &args);
                    if (rep.required_heap_bytes != 2048) unexpected_error.store(true, std::memory_order_release);
                } catch (const std::runtime_error &) {
                    // Expected once finalize() begins closing the lane / worker.
                } catch (...) {
                    unexpected_error.store(true, std::memory_order_release);
                }
                if (!notified) {
                    notified = true;
                    std::lock_guard<std::mutex> lk(ready_mu);
                    probe_ready = true;
                    ready_cv.notify_all();
                }
            }
        });
        std::thread sizing_racer([&]() {
            bool notified = false;
            while (!stop.load(std::memory_order_acquire)) {
                (void)worker.supports_heap_sizing();
                try {
                    worker.set_heap_capacity(4096);
                } catch (const std::runtime_error &) {
                    // Expected once finalize() begins closing the lane / worker.
                } catch (...) {
                    unexpected_error.store(true, std::memory_order_release);
                }
                if (!notified) {
                    notified = true;
                    std::lock_guard<std::mutex> lk(ready_mu);
                    sizing_ready = true;
                    ready_cv.notify_all();
                }
            }
        });

        {
            std::unique_lock<std::mutex> lk(ready_mu);
            ready_cv.wait(lk, [&]() {
                return probe_ready && sizing_ready;
            });
        }
        worker.finalize();
        stop.store(true, std::memory_order_release);
        probe_racer.join();
        sizing_racer.join();

        EXPECT_FALSE(unexpected_error.load(std::memory_order_acquire));
        EXPECT_FALSE(worker.supports_heap_sizing());
    }
}
