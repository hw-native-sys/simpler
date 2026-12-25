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
#include <algorithm>
#include <chrono>
#include <utility>
#include <vector>
#include <future>
#include <memory>
#include <thread>
#include "host/raii_scope_guard.h"
#include "aicpu/native_invocation_completion.h"

// Include the implementation to exercise the private executor, without a
// production test hook or an alternative teardown implementation.
// NOLINTNEXTLINE(bugprone-suspicious-include)
#include "aicpu/aicpu_executor.cpp"
#include "platform_comm/async/backends/sdma/completion.h"
#include "platform_comm/async/io.h"

namespace {
std::vector<std::pair<const void *, size_t>> invalidations;
struct RetirementBatch {
    std::vector<const void *> lines;
    std::vector<bool> fail_mask;
    std::promise<void> *started = nullptr;
    std::shared_future<void> resume;
};
thread_local RetirementBatch *current_batch = nullptr;
thread_local std::promise<void> *pending_poll = nullptr;
thread_local std::shared_future<void> release_pending;
NativeInvocationCompletion *native_completion = nullptr;
NativeInvocationResultStorage *cancel_storage = nullptr;
}  // namespace
// A clock read in drain follows a real PENDING poll of a completion condition.
uint64_t get_sys_cnt_aicpu() {
    if (pending_poll != nullptr) {
        auto *signal = pending_poll;
        pending_poll = nullptr;
        signal->set_value();
        release_pending.wait();
    }
    return 1;
}
uint64_t platform_aicore_exit_deadline() { return UINT64_MAX; }
extern "C" const uint32_t *aicpu_peer_cancel_flag() {
    return cancel_storage ? &cancel_storage->peer_cancel_requested : nullptr;
}
uint64_t read_reg(uint64_t, RegId) {
    if (current_batch == nullptr) ADD_FAILURE() << "cancel selection must not read core registers";
    return 0;
}
int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t, bool *released, AicoreExitReadiness
) {
    if (current_batch != nullptr) {
        bool any_failed = false;
        for (size_t i = 0; i < count; ++i) {
            const bool fail = i < current_batch->fail_mask.size() && current_batch->fail_mask[i];
            if (fail) {
                released[i] = false;
                any_failed = true;
            } else {
                targets[i].teardown->post_close_release = AICORE_POST_CLOSE_RELEASE;
                released[i] = true;
            }
        }
        return any_failed ? -1 : 0;
    }
    ADD_FAILURE() << "cancel selection must not retire a device core";
    return -1;
}
void AsyncWaitList::log_diagnostics(AICoreCompletionMailbox *, const char *) {
    ADD_FAILURE() << "cancel selection must not enter the device stall dump";
}
extern "C" bool aicpu_accept_runtime_terminal(RunTerminalSelection selection, const void *payload, size_t bytes) {
    return native_completion != nullptr && native_completion->accept_runtime_terminal(selection, payload, bytes);
}

class SchedulerContextTestPeer {
public:
    static void report_local_failure(SharedMemoryHeader &header) {
        latch_scheduler_error(&header, 1, SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    }
    static LoopAction check_cancel(SchedulerContext &context, SharedMemoryHeader &header) {
        context.completed_.store(false);
        // Exercise fatal selection without requiring a device core in this test.
        context.fatal_shutdown_started_.store(true);
        return context.check_idle_fatal_error(0, &header, nullptr);
    }
    static int32_t idle_deadline(SchedulerContext &context, SharedMemoryHeader &header, SchedulerState &scheduler) {
        context.sched_ = &scheduler;
        // Isolate error selection from device shutdown and its diagnostic dump.
        context.fatal_shutdown_started_.store(true);
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r)
            scheduler.ring_sched_states[r].ring = &header.rings[r];
        return context.handle_timeout_exit(0, &header, nullptr, 1, 0);
    }
    static DeferredCompletionSlab &prepare(SchedulerContext &context, RuntimeContext &runtime, TaskId task) {
        context.rt_ = &runtime;
        context.sched_ = &runtime.scheduler;
        context.cores_total_num_ = 1;
        context.core_exec_states_[0].retirement_state = SchedulerContext::RETIREMENT_RELEASED;
        context.completed_.store(true);
        context.payload_per_core_[0][0].local_context.async_ctx.task_token = task;
        return context.deferred_slab_per_core_[0][0];
    }

    static void dirty(SchedulerContext &context, ChipTaskSlotState &running, ChipTaskSlotState &pending) {
        for (auto &state : context.core_exec_states_) {
            state.reg_addr = 0x1234;
            state.running_slot_state = &running;
            state.pending_slot_state = &pending;
            state.running_reg_task_id = 17;
            state.pending_reg_task_id = 19;
            state.retirement_state = SchedulerContext::RETIREMENT_STATE_MASK;
        }
        context.released_clean_count_.store(17, std::memory_order_relaxed);
        context.sched_retire_ready_mask_.store(0x7u, std::memory_order_relaxed);
        context.orch_retire_assist_ = true;
    }
    static void publish_workers(SchedulerContext &context, Runtime &runtime, int32_t count) {
        context.cores_total_num_ = count;
        runtime.set_worker_count(count);
        for (int32_t i = 0; i < count; ++i) {
            context.core_exec_states_[i].retirement_state = 0;
            context.core_exec_states_[i].reg_addr = i + 1;
            context.publish_retirement_cores(&runtime, &i, 1);
        }
    }
    static int32_t retire(SchedulerContext &context, Runtime &runtime, int32_t first, RetirementBatch &batch) {
        std::vector<int32_t> ids;
        for (int32_t i = first; i < context.cores_total_num_; i += 2)
            ids.push_back(i);
        current_batch = &batch;
        auto clear = RAIIScopeGuard([] {
            current_batch = nullptr;
        });
        return context.retire_cores(&runtime, ids.data(), static_cast<int32_t>(ids.size()));
    }
    static int32_t retire_ids(
        SchedulerContext &context, Runtime &runtime, const std::vector<int32_t> &ids,
        const std::vector<bool> &fail_mask = {}
    ) {
        RetirementBatch batch;
        batch.fail_mask = fail_mask;
        current_batch = &batch;
        auto clear = RAIIScopeGuard([] {
            current_batch = nullptr;
        });
        return context.retire_cores(&runtime, ids.data(), static_cast<int32_t>(ids.size()));
    }
    static int32_t released_clean_count(const SchedulerContext &context) {
        return context.released_clean_count_.load(std::memory_order_acquire);
    }
    static void set_fatal_shutdown(SchedulerContext &context, bool value) {
        context.fatal_shutdown_started_.store(value, std::memory_order_release);
    }
    static void set_retirement_state(
        SchedulerContext &context, int32_t core_count, uint8_t state_mask, int32_t error = 0,
        int32_t incomplete_core = -1, uint8_t incomplete_mask = 0, bool fatal_shutdown = false,
        bool handshake_failed = false
    ) {
        context.cores_total_num_ = core_count;
        context.retirement_error_.store(error, std::memory_order_release);
        context.fatal_shutdown_started_.store(fatal_shutdown, std::memory_order_release);
        context.handshake_failed_.store(handshake_failed, std::memory_order_release);
        int32_t clean_count = 0;
        for (int32_t i = 0; i < RUNTIME_MAX_WORKER; ++i) {
            if (i < core_count) {
                const uint8_t s = (i == incomplete_core) ? incomplete_mask : state_mask;
                context.core_exec_states_[i].retirement_state = s;
                if (s == SchedulerContext::RETIREMENT_STATE_MASK) ++clean_count;
            } else {
                context.core_exec_states_[i].retirement_state = 0;
            }
        }
        context.released_clean_count_.store(clean_count, std::memory_order_release);
    }
    static uint8_t full_retirement_mask() { return SchedulerContext::RETIREMENT_STATE_MASK; }
    static uint8_t claimed_without_release_mask() {
        return SchedulerContext::RETIREMENT_READY | SchedulerContext::RETIREMENT_REQUESTED;
    }
    static uint8_t released_only_mask() { return SchedulerContext::RETIREMENT_RELEASED; }
    static void expect_entry_reset(const SchedulerContext &context) {
        for (const auto &state : context.core_exec_states_) {
            EXPECT_EQ(state.reg_addr, 0u);
            EXPECT_EQ(state.running_slot_state, nullptr);
            EXPECT_EQ(state.pending_slot_state, nullptr);
            EXPECT_EQ(state.running_reg_task_id, 0);
            EXPECT_EQ(state.pending_reg_task_id, 0);
            EXPECT_EQ(state.retirement_state, 0u);
        }
        EXPECT_EQ(context.released_clean_count_.load(std::memory_order_acquire), 0);
        EXPECT_EQ(context.sched_retire_ready_mask_.load(std::memory_order_acquire), 0u);
        EXPECT_FALSE(context.orch_retire_assist_);
    }
    static void dirty_all_coordination_state(SchedulerContext &context, ChipTaskSlotState &slot) {
        context.drain_state_.sync_start_pending.store(2, std::memory_order_relaxed);
        context.drain_state_.drain_attempt.store(9, std::memory_order_relaxed);
        for (auto &tok : context.drain_ack_tokens_) {
            tok.store(123, std::memory_order_relaxed);
        }
        context.drain_state_.drain_stage_go.store(1, std::memory_order_relaxed);
        context.drain_state_.drain_stage_done_mask.store(0x7u, std::memory_order_relaxed);
        context.drain_state_.drain_running_staged.store(5, std::memory_order_relaxed);
        context.drain_state_.pending_task.store(&slot, std::memory_order_relaxed);
        context.completed_tasks_.store(42, std::memory_order_relaxed);
        context.orchestrator_done_.store(true, std::memory_order_relaxed);
        context.completed_.store(true, std::memory_order_relaxed);
        context.clean_dispatch_completed_.store(true, std::memory_order_relaxed);
        context.shutdown_path_.store(SchedulerContext::ShutdownPath::Retiring, std::memory_order_relaxed);
        context.fatal_shutdown_started_.store(true, std::memory_order_relaxed);
        context.retirement_error_.store(-1, std::memory_order_relaxed);
        context.released_clean_count_.store(72, std::memory_order_relaxed);
        context.sched_retire_ready_mask_.store(0x7u, std::memory_order_relaxed);
        context.orch_retire_assist_ = true;
        context.aic_count_ = 24;
        context.aiv_count_ = 48;
        context.cores_total_num_ = 72;
        context.aicpu_thread_num_ = 4;
        context.sched_thread_num_ = 3;
        context.active_sched_threads_ = 3;
        context.regs_ = 0xdeadbeefULL;
        context.runtime_bound_.store(true, std::memory_order_relaxed);
        for (int t = 0; t < MAX_AICPU_THREADS; ++t) {
            context.core_trackers_[t].set_cluster(0, 10 + t, 20 + t, 30 + t);
            context.core_trackers_[t].set_cluster(1, 40 + t, 50 + t, 60 + t);
            context.core_trackers_[t].init(2);
            context.core_trackers_[t].change_core_state(0);
            context.core_trackers_[t].set_pending_occupied(1);
        }
    }
    static void expect_all_coordination_reset(const SchedulerContext &context) {
        EXPECT_EQ(context.drain_state_.sync_start_pending.load(std::memory_order_acquire), 0);
        EXPECT_EQ(context.drain_state_.drain_attempt.load(std::memory_order_acquire), 0u);
        for (const auto &tok : context.drain_ack_tokens_) {
            EXPECT_EQ(tok.load(std::memory_order_acquire), 0u);
        }
        EXPECT_EQ(context.drain_state_.drain_stage_go.load(std::memory_order_acquire), 0);
        EXPECT_EQ(context.drain_state_.drain_stage_done_mask.load(std::memory_order_acquire), 0u);
        EXPECT_EQ(context.drain_state_.drain_running_staged.load(std::memory_order_acquire), 0);
        EXPECT_EQ(context.drain_state_.pending_task.load(std::memory_order_acquire), nullptr);
        EXPECT_EQ(context.completed_tasks_.load(std::memory_order_acquire), 0);
        EXPECT_FALSE(context.orchestrator_done_.load(std::memory_order_acquire));
        EXPECT_FALSE(context.completed_.load(std::memory_order_acquire));
        EXPECT_FALSE(context.clean_dispatch_completed_.load(std::memory_order_acquire));
        EXPECT_EQ(context.shutdown_path_.load(std::memory_order_acquire), SchedulerContext::ShutdownPath::Open);
        EXPECT_FALSE(context.fatal_shutdown_started_.load(std::memory_order_acquire));
        EXPECT_EQ(context.retirement_error_.load(std::memory_order_acquire), 0);
        EXPECT_EQ(context.released_clean_count_.load(std::memory_order_acquire), 0);
        EXPECT_EQ(context.sched_retire_ready_mask_.load(std::memory_order_acquire), 0u);
        EXPECT_FALSE(context.orch_retire_assist_);
        EXPECT_EQ(context.aic_count_, 0);
        EXPECT_EQ(context.aiv_count_, 0);
        EXPECT_EQ(context.cores_total_num_, 0);
        EXPECT_EQ(context.aicpu_thread_num_, 0);
        EXPECT_EQ(context.sched_thread_num_, 0);
        EXPECT_EQ(context.active_sched_threads_, 0);
        EXPECT_EQ(context.regs_, 0u);
        EXPECT_FALSE(context.runtime_bound_.load(std::memory_order_acquire));
        for (int t = 0; t < MAX_AICPU_THREADS; ++t) {
            const auto &tracker = context.core_trackers_[t];
            EXPECT_EQ(tracker.get_cluster_count(), 0);
            EXPECT_EQ(tracker.core_num(), 0);
            EXPECT_FALSE(tracker.has_any_running_cores());
            EXPECT_FALSE(tracker.has_any_free_slot());
            EXPECT_EQ(tracker.count_available_blocks(ResourceShape::AIC, LaneMask::all(), true), 0);
            EXPECT_EQ(tracker.count_available_blocks(ResourceShape::AIV, LaneMask::all(), true), 0);
            EXPECT_EQ(tracker.count_available_blocks(ResourceShape::MIX, LaneMask::all(), true), 0);
        }
    }
    static void check_core_exec_state_cache_line_isolation(const SchedulerContext &context) {
        const auto addr0 = reinterpret_cast<uintptr_t>(&context.core_exec_states_[0].retirement_state);
        const auto addr1 = reinterpret_cast<uintptr_t>(&context.core_exec_states_[1].retirement_state);
        EXPECT_EQ(addr1 - addr0, 64u);
    }
    static void check_scheduler_context_hot_cache_lines(const SchedulerContext &context) {
        static_assert(alignof(SchedulerContext) >= 128, "SchedulerContext must be 128B L2-line aligned");
        const auto cache_line_of = [](const void *ptr) {
            return reinterpret_cast<uintptr_t>(ptr) >> 6;
        };
        EXPECT_EQ(reinterpret_cast<uintptr_t>(&context.core_exec_states_[0]) % 128u, 0u);
        for (int t = 0; t < MAX_AICPU_THREADS; ++t) {
            EXPECT_EQ(reinterpret_cast<uintptr_t>(&context.core_trackers_[t]) % 128u, 0u);
            EXPECT_EQ(reinterpret_cast<uintptr_t>(&context.early_staging_[t]) % 128u, 0u);
        }
        for (int c = 0; c < RUNTIME_MAX_WORKER; ++c) {
            for (int b = 0; b < 2; ++b) {
                EXPECT_EQ(reinterpret_cast<uintptr_t>(&context.payload_per_core_[c][b]) % 128u, 0u);
            }
        }
        EXPECT_EQ(reinterpret_cast<uintptr_t>(&context.completed_tasks_) % 64u, 0u);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(&context.total_tasks_) % 64u, 0u);
        const auto completed_tasks_cl = cache_line_of(&context.completed_tasks_);
        for (int t = 0; t < MAX_AICPU_THREADS; ++t) {
            EXPECT_NE(completed_tasks_cl, cache_line_of(&context.drain_ack_tokens_[t]));
        }
        const auto read_mostly_cl = cache_line_of(&context.total_tasks_);
        EXPECT_NE(completed_tasks_cl, read_mostly_cl);
        EXPECT_EQ(cache_line_of(&context.orchestrator_done_), read_mostly_cl);
        EXPECT_EQ(cache_line_of(&context.completed_), read_mostly_cl);
        EXPECT_EQ(cache_line_of(&context.clean_dispatch_completed_), read_mostly_cl);
        EXPECT_EQ(cache_line_of(&context.fatal_shutdown_started_), read_mostly_cl);
        EXPECT_EQ(cache_line_of(&context.shutdown_path_), read_mostly_cl);
    }
};
namespace aicpu_cache_maintenance {
void invalidate_range_impl(const void *address, size_t bytes) { invalidations.emplace_back(address, bytes); }
void invalidate_ranges_impl(const void *const *ranges, size_t count, size_t bytes) {
    if (current_batch == nullptr) {
        for (size_t i = 0; i < count; ++i)
            invalidations.emplace_back(ranges[i], bytes);
        return;
    }
    EXPECT_EQ(bytes, sizeof(Handshake));
    current_batch->lines.insert(current_batch->lines.end(), ranges, ranges + count);
    if (current_batch->started != nullptr) {
        current_batch->started->set_value();
        current_batch->resume.wait();
    }
}
void flush_range_impl(const void *, size_t) {}
void flush_ranges_impl(const void *const *, size_t, size_t) {}
}  // namespace aicpu_cache_maintenance

TEST(EntryCacheDeinit, CancellationPayloadCarriesOnlyRetirementDetails) {
    EXPECT_EQ(offsetof(KernelErrorCleanup, task_token), 0u);
    EXPECT_EQ(sizeof(KernelErrorCleanup), 40u);
}

TEST(EntryCacheDeinit, PeerCancellationPreservesPriorError) {
    NativeInvocationResultStorage storage;
    cancel_storage = &storage;
    auto unbind = RAIIScopeGuard([] {
        cancel_storage = nullptr;
    });
    for (bool requested : {false, true}) {
        for (const int prior_orch : std::initializer_list<int>{0, SIMPLER_ERROR_EXPLICIT_ORCH_FATAL}) {
            for (const int prior_sched : std::initializer_list<int>{0, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE}) {
                auto executor = std::make_unique<AicpuExecutor>();
                SharedMemoryHeader header;
                header.orch_error_code.store(prior_orch);
                header.sched_error_code.store(prior_sched);
                storage.peer_cancel_requested = requested;
                const auto action = SchedulerContextTestPeer::check_cancel(executor->sched_ctx_, header);
                EXPECT_EQ(
                    header.orch_error_code.load(),
                    prior_orch != 0 ? prior_orch :
                                      (requested ? (prior_sched != 0 ? prior_sched : SIMPLER_ERROR_PEER_RUN_FAILED) : 0)
                );
                EXPECT_EQ(
                    header.sched_error_code.load(),
                    prior_sched != 0 ? prior_sched : (requested ? SIMPLER_ERROR_PEER_RUN_FAILED : 0)
                );
                EXPECT_EQ(action, requested || prior_orch || prior_sched ? LoopAction::BREAK_LOOP : LoopAction::NONE);
            }
        }
    }
}

TEST(EntryCacheDeinit, IdleDeadlineHonorsPeerCancellation) {
    NativeInvocationResultStorage storage{};
    cancel_storage = &storage;
    auto unbind = RAIIScopeGuard([] {
        cancel_storage = nullptr;
    });
    for (bool requested : {false, true}) {
        auto executor = std::make_unique<AicpuExecutor>();
        auto scheduler = std::make_unique<SchedulerState>();
        SharedMemoryHeader header{};
        storage.peer_cancel_requested = requested;
        const int32_t expected = requested ? SIMPLER_ERROR_PEER_RUN_FAILED : SIMPLER_ERROR_SCHEDULER_TIMEOUT;
        EXPECT_EQ(SchedulerContextTestPeer::idle_deadline(executor->sched_ctx_, header, *scheduler), -expected);
        EXPECT_EQ(header.sched_error_code.load(), expected);
        EXPECT_EQ(header.orch_error_code.load(), requested ? SIMPLER_ERROR_PEER_RUN_FAILED : SIMPLER_ERROR_NONE);
    }
}

TEST(EntryCacheDeinit, RacingPeerAndLocalFailureKeepTheWinningSchedulerCode) {
    NativeInvocationResultStorage storage;
    storage.peer_cancel_requested = 1;
    cancel_storage = &storage;
    auto unbind = RAIIScopeGuard([] {
        cancel_storage = nullptr;
    });
    auto executor = std::make_unique<AicpuExecutor>();
    SharedMemoryHeader header;
    std::atomic<int> round{0};
    std::atomic<int> finished{0};
    constexpr int rounds = 20000;
    auto racer = [&](bool peer) {
        for (int iteration = 1; iteration <= rounds; ++iteration) {
            while (round.load(std::memory_order_acquire) < iteration) {}
            if (peer) SchedulerContextTestPeer::check_cancel(executor->sched_ctx_, header);
            else SchedulerContextTestPeer::report_local_failure(header);
            finished.fetch_add(1, std::memory_order_release);
        }
    };
    std::thread peer(racer, true);
    std::thread local(racer, false);
    int overwritten = 0;
    for (int iteration = 1; iteration <= rounds; ++iteration) {
        header.orch_error_code.store(0);
        header.sched_error_code.store(0);
        finished.store(0);
        round.store(iteration, std::memory_order_release);
        while (finished.load(std::memory_order_acquire) != 2) {}
        if (header.orch_error_code.load() != header.sched_error_code.load()) ++overwritten;
    }
    peer.join();
    local.join();
    EXPECT_EQ(overwritten, 0);
}

TEST(EntryCacheDeinit, OnboardControlIsLocalAndSimResidentDescriptorIsMaintained) {
    Runtime runtime;
    int32_t affinity_index = 0;
    ASSERT_EQ(platform_aicpu_affinity_bind_thread(&affinity_index), 0);
    auto unbind = RAIIScopeGuard([] {
        platform_aicpu_affinity_bind_thread(nullptr);
    });
    AicpuExecutor executor;
    for (bool onboard : {false, true}) {
        PlatformEntryArgs view{};
        view.source = static_cast<uint32_t>(onboard ? EntryArgsSource::RuntimeLaunch : EntryArgsSource::Descriptor);
        if (onboard) view.runtime_descriptor_bytes = RUNTIME_LAUNCH_DESCRIPTOR_BYTES;
        set_platform_entry_args(0, view);
        for (auto verdict : {DeviceRunVerdict::Ok, DeviceRunVerdict::Error, DeviceRunVerdict::None}) {
            const bool success = verdict == DeviceRunVerdict::Ok;
            executor.terminal_publisher_.take(
                RunTerminalSelection{
                    verdict, success ? 0 : -7, success ? DeviceRunCodeSource::None : DeviceRunCodeSource::ThreadRc
                },
                nullptr, 0
            );
            invalidations.clear();
            executor.deinit(&runtime);
            ASSERT_EQ(invalidations.size(), onboard ? 1u : 2u);
            if (!onboard) {
                EXPECT_EQ(invalidations.front().first, &runtime);
                EXPECT_EQ(invalidations.front().second, sizeof(runtime.dev));
            }
            EXPECT_EQ(invalidations.back().first, runtime.get_workers());
            EXPECT_EQ(invalidations.back().second, sizeof(RuntimeSharedState));
            EXPECT_EQ(executor.terminal_publisher_.snapshot_is_ok(), success);
        }
    }
    set_platform_entry_args(0, {});
}

TEST(EntryCacheDeinit, ParallelRetirementCleansActiveWorkersAndDeinitOnlyCleansUnusedSlots) {
    Runtime runtime;
    int32_t affinity_index = 0;
    ASSERT_EQ(platform_aicpu_affinity_bind_thread(&affinity_index), 0);
    auto unbind = RAIIScopeGuard([] {
        platform_aicpu_affinity_bind_thread(nullptr);
    });
    auto clear_args = RAIIScopeGuard([] {
        set_platform_entry_args(0, {});
    });

    PlatformEntryArgs onboard_view{};
    onboard_view.source = static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch);
    onboard_view.runtime_descriptor_bytes = RUNTIME_LAUNCH_DESCRIPTOR_BYTES;
    set_platform_entry_args(0, onboard_view);

    for (const int32_t active : {RUNTIME_MAX_WORKER, RUNTIME_MAX_WORKER - 12, 6}) {
        SCOPED_TRACE(active);
        AicpuExecutor executor;
        auto &context = executor.sched_ctx_;
        SchedulerContextTestPeer::publish_workers(context, runtime, active);
        std::promise<void> started, resume;
        auto entered = started.get_future();
        RetirementBatch even, odd;
        even.started = &started;
        even.resume = resume.get_future().share();
        auto first = std::async(std::launch::async, [&] {
            return SchedulerContextTestPeer::retire(context, runtime, 0, even);
        });
        EXPECT_EQ(entered.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(SchedulerContextTestPeer::retire(context, runtime, 1, odd), 0);
        EXPECT_FALSE(context.active_workers_clean_invalidated());
        resume.set_value();
        ASSERT_EQ(first.get(), 0);
        EXPECT_EQ(even.lines.size() + odd.lines.size(), 2u * active);
        for (int32_t i = 0; i < active; ++i) {
            const auto &lines = i % 2 == 0 ? even.lines : odd.lines;
            EXPECT_EQ(std::count(lines.begin(), lines.end(), &runtime.get_workers()[i]), 1);
            EXPECT_EQ(std::count(lines.begin(), lines.end(), &runtime.get_teardown_gates()[i]), 1);
        }
        EXPECT_TRUE(context.active_workers_clean_invalidated());
        invalidations.clear();
        executor.deinit(&runtime);
        if (active == RUNTIME_MAX_WORKER) {
            EXPECT_TRUE(invalidations.empty());
        } else {
            const size_t bytes = (RUNTIME_MAX_WORKER - active) * sizeof(Handshake);
            ASSERT_EQ(invalidations.size(), 2u);
            EXPECT_EQ(invalidations[0].first, &runtime.get_workers()[active]);
            EXPECT_EQ(invalidations[1].first, &runtime.get_teardown_gates()[active]);
            EXPECT_EQ(invalidations[0].second, bytes);
            EXPECT_EQ(invalidations[1].second, bytes);
        }
        EXPECT_EQ(context.cores_total_num(), 0);
        EXPECT_FALSE(context.active_workers_clean_invalidated());
    }
}

TEST(EntryCacheDeinit, DeinitRetainsSharedStateInvalidationOnIncompleteRetirementErrorOrSim) {
    Runtime runtime;
    int32_t affinity_index = 0;
    ASSERT_EQ(platform_aicpu_affinity_bind_thread(&affinity_index), 0);
    auto unbind = RAIIScopeGuard([] {
        platform_aicpu_affinity_bind_thread(nullptr);
    });
    auto clear_args = RAIIScopeGuard([] {
        set_platform_entry_args(0, {});
    });

    PlatformEntryArgs onboard_view{};
    onboard_view.source = static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch);
    onboard_view.runtime_descriptor_bytes = RUNTIME_LAUNCH_DESCRIPTOR_BYTES;
    set_platform_entry_args(0, onboard_view);

    AicpuExecutor executor;
    auto expect_full_shared_state_invalidation = [&] {
        EXPECT_FALSE(executor.sched_ctx_.active_workers_clean_invalidated());
        invalidations.clear();
        executor.deinit(&runtime);
        ASSERT_EQ(invalidations.size(), 1u);
        EXPECT_EQ(invalidations[0].first, runtime.get_workers());
        EXPECT_EQ(invalidations[0].second, sizeof(RuntimeSharedState));
    };

    // One missing release invalidates the entire active prefix, even for a partial launch.
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, 6, SchedulerContextTestPeer::full_retirement_mask(), 0, 5,
        SchedulerContextTestPeer::claimed_without_release_mask()
    );
    expect_full_shared_state_invalidation();

    // Fatal emergency shutdown retains full invalidation even if every worker released.
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, RUNTIME_MAX_WORKER, SchedulerContextTestPeer::full_retirement_mask(), 0, -1, 0, true, false
    );
    expect_full_shared_state_invalidation();

    // Handshake failure retains full invalidation even if every worker released.
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, RUNTIME_MAX_WORKER, SchedulerContextTestPeer::full_retirement_mask(), 0, -1, 0, false, true
    );
    expect_full_shared_state_invalidation();

    // Missing RETIREMENT_RELEASED on one worker.
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, RUNTIME_MAX_WORKER, SchedulerContextTestPeer::full_retirement_mask(), 0, 1,
        SchedulerContextTestPeer::claimed_without_release_mask()
    );
    expect_full_shared_state_invalidation();

    // Missing READY/REQUESTED claim bits on one worker.
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, RUNTIME_MAX_WORKER, SchedulerContextTestPeer::full_retirement_mask(), 0, 0,
        SchedulerContextTestPeer::released_only_mask()
    );
    expect_full_shared_state_invalidation();

    // Non-zero retirement error even when all worker states carry the full mask.
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, RUNTIME_MAX_WORKER, SchedulerContextTestPeer::full_retirement_mask(), -1
    );
    expect_full_shared_state_invalidation();

    // Out-of-bounds worker count guard.
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, RUNTIME_MAX_WORKER + 1, SchedulerContextTestPeer::full_retirement_mask()
    );
    expect_full_shared_state_invalidation();

    // Simulator path always retains both dev and RuntimeSharedState invalidations.
    PlatformEntryArgs sim_view{};
    sim_view.source = static_cast<uint32_t>(EntryArgsSource::Descriptor);
    set_platform_entry_args(0, sim_view);
    SchedulerContextTestPeer::set_retirement_state(
        executor.sched_ctx_, RUNTIME_MAX_WORKER, SchedulerContextTestPeer::full_retirement_mask()
    );
    EXPECT_TRUE(executor.sched_ctx_.active_workers_clean_invalidated());
    invalidations.clear();
    executor.deinit(&runtime);
    ASSERT_EQ(invalidations.size(), 2u);
    EXPECT_EQ(invalidations[0].first, &runtime);
    EXPECT_EQ(invalidations[0].second, sizeof(runtime.dev));
    EXPECT_EQ(invalidations[1].first, runtime.get_workers());
    EXPECT_EQ(invalidations[1].second, sizeof(RuntimeSharedState));
}

TEST(EntryCacheDeinit, AsyncSubmissionFailureDrainsPendingRecordsAndReturnsOriginalError) {
    for (const int code : {SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW}) {
        for (const int primary : std::initializer_list<int>{code, SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT}) {
            SCOPED_TRACE(primary);
            for (const bool failed_with_records : {false, true}) {
                if (code == SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW && failed_with_records) continue;
                auto executor = std::make_unique<AicpuExecutor>();

                auto rt_context = std::make_unique<RuntimeContext>();
                auto header = std::make_unique<SharedMemoryHeader>();
                rt_context->orchestrator.sm_header = header.get();
                rt_context->scheduler.sm_header = header.get();
                const auto task = TaskId::make(0, 19);
                auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *rt_context, task);
                alignas(CHIP_ALIGN_SIZE) uint64_t record = 0;
                // Replace the device submit boundary; consume its real slab wire
                // format through the production scheduler and terminal publisher.
                slab.entries[0] = {reinterpret_cast<uint64_t>(&record), 7, 0, COMPLETION_ENGINE_SDMA,
                                   COMPLETION_TYPE_SDMA_EVENT_RECORD,   0};
                slab.count = 1;
                ASSERT_EQ(slab.count, 1u);
                simpler::comm::async::HostAtomicIo io;
                const auto pending = simpler::comm::async::sdma::poll(
                    simpler::comm::async::sdma::post_done_token(slab.entries[0].addr, 7), io
                );
                ASSERT_EQ(pending.state, CompletionPollState::PENDING);
                // The post boundary has accepted A; B fails while A is provably pending.
                if (failed_with_records) {
                    slab.entries[1] = slab.entries[0];
                    slab.count = 2;
                }
                slab.error_code = code;
                ASSERT_EQ(slab.error_code, code);
                header->orch_error_code.store(primary);
                header->sched_error_code.store(code);
                std::promise<void> polled, release;
                auto polled_future = polled.get_future();
                auto release_future = release.get_future().share();
                auto snapshot = std::async(std::launch::async, [&] {
                    pending_poll = &polled;
                    release_pending = release_future;
                    executor->snapshot_run_terminal(rt_context.get());
                    pending_poll = nullptr;
                });
                EXPECT_EQ(polled_future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
                EXPECT_EQ(snapshot.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
                __atomic_store_n(&record, 7, __ATOMIC_RELEASE);
                release.set_value();
                snapshot.get();
                NativeInvocationCompletion completion;
                ASSERT_TRUE(completion.begin(1));
                native_completion = &completion;
                ASSERT_TRUE(executor->terminal_publisher_.handoff());
                native_completion = nullptr;
                EXPECT_EQ(
                    completion.finish(
                        0, 0,
                        [&](RunTerminalSelection selection, const void *, size_t) {
                            EXPECT_EQ(selection.code, -primary);
                            return NativeTerminalPublication::Published;
                        }
                    ),
                    -primary
                );
                KernelErrorCleanup cleanup{};
                executor->sched_ctx_.drain_cancelled_run(UINT64_MAX, cleanup);
                EXPECT_EQ(cleanup.drained_conditions, failed_with_records ? 2u : 1u);
                // A submission failure can leave unknown request identities even
                // after its valid prefix has drained. It never grants reuse.
                EXPECT_EQ(cleanup.complete, 0u);
                EXPECT_EQ(slab.error_code, code);
                EXPECT_EQ(slab.count, failed_with_records ? 2u : 1u);
            }
        }
    }
}

TEST(EntryCacheDeinit, FailedResetCannotPublishThePreviousRunsHeader) {
    auto executor = std::make_unique<AicpuExecutor>();
    auto previous = std::make_unique<RuntimeContext>();
    auto header = std::make_unique<SharedMemoryHeader>();
    previous->orchestrator.sm_header = header.get();
    header->orch_error_code.store(SIMPLER_ERROR_SCOPE_DEADLOCK);
    executor->snapshot_run_terminal(previous.get());
    executor->reset_entry_state();
    RuntimeContext *active = previous.get();
    const int reset_rc = runtime_reset_instance(nullptr, 0, header.get(), active);
    ASSERT_EQ(reset_rc, -300205);
    ASSERT_EQ(active, nullptr);
    executor->terminal_.record_participant(reset_rc, 0);
    executor->snapshot_run_terminal(active);
    NativeInvocationCompletion completion;
    ASSERT_TRUE(completion.begin(1));
    native_completion = &completion;
    auto reset = RAIIScopeGuard([] {
        native_completion = nullptr;
    });
    ASSERT_TRUE(executor->terminal_publisher_.handoff());
    EXPECT_EQ(
        completion.finish(
            0, reset_rc,
            [](RunTerminalSelection selection, const void *, size_t bytes) {
                EXPECT_EQ(selection.source, DeviceRunCodeSource::ThreadRc);
                EXPECT_EQ(bytes, 0u);
                return NativeTerminalPublication::Published;
            }
        ),
        -300205
    );
}

TEST(EntryCacheDeinit, PublicAndInternalOrchestrationErrorsRetainTheirDiagnostics) {
    auto context = std::make_unique<RuntimeContext>();
    for (const int code : {5, 9, 100801, 101001}) {
        SharedMemoryHeader header{};
        context->orchestrator.sm_header = &header;
        rt_report_fatal(context.get(), code, __func__, nullptr);
        EXPECT_EQ(header.orch_error_code.load(), code);
        EXPECT_FALSE(header.is_application_error(code));
    }
    SharedMemoryHeader header{};
    context->orchestrator.sm_header = &header;
    context->orchestrator.report_fatal(SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, __func__, nullptr);
    EXPECT_EQ(header.orch_error_code.load(), SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT);
    EXPECT_FALSE(header.is_application_error(SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT));
}

TEST(EntryCacheDeinit, OnlyFirstExplicitFatalPublishesRegionDetail) {
    for (const int code : {9, 101001}) {
        auto context = std::make_unique<RuntimeContext>();
        SharedMemoryHeader header{};
        context->orchestrator.sm_header = &header;
        rt_report_fatal(context.get(), code, __func__, "endpoint region=%d", 7);
        rt_report_fatal(context.get(), code, __func__, "endpoint region=%d", 8);
        EXPECT_STREQ(header.orch_error_detail, "endpoint region=7");
        EXPECT_FALSE(header.is_application_error(code));
    }
}

TEST(EntryCacheDeinit, TensorDeadlineFollowsFirstSourceBeforeTerminalPublication) {
    for (const int code : {8, 100901}) {
        for (const bool application_first : {false, true}) {
            SCOPED_TRACE(code);
            SCOPED_TRACE(application_first);
            auto context = std::make_unique<RuntimeContext>();
            SharedMemoryHeader header{};
            context->orchestrator.sm_header = &header;
            if (application_first) rt_report_fatal(context.get(), code, __func__, "application");
            context->orchestrator.report_fatal(code, __func__, "tensor wait");
            if (!application_first) rt_report_fatal(context.get(), code, __func__, "application");
            EXPECT_EQ(header.orch_error_code.load(), code);
            rt_report_fatal(context.get(), SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, __func__, "late error");
            EXPECT_EQ(header.orch_error_detail[0], 0);
            EXPECT_EQ(header.has_tensor_wait_timeout(), !application_first);
        }
    }
}

TEST(EntryCacheDeinit, TerminalDrainsRuntimeErrorsButPreservesExplicitApplicationCodes) {
    using Cancelled = TmrCancelledRunResult<SHARED_MEMORY_ERROR_TAIL_BYTES>;
    struct Case {
        int code;
        bool application_first;
        int scheduler;
        bool drain;
        bool complete;
    };
    const Case cases[] = {
        {101, false, 0, true, false},
        {102, false, 0, true, false},
        {105, false, 0, true, true},
        {106, false, 0, true, true},
        {107, false, 0, true, true},
        {108, false, 0, true, true},
        {200501, false, 0, true, false},
        {200502, false, 0, true, false},
        {101, true, 0, false, false},
        {200501, true, 0, false, false},
        {200502, true, 0, false, false},
        {200302, true, 0, false, false},
        {400101, true, 0, false, false},
        {200501, true, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE, true, true},
        {200501, true, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, true, false},
    };
    for (const auto &test : cases) {
        SCOPED_TRACE(test.code);
        SCOPED_TRACE(test.application_first);
        SCOPED_TRACE(test.scheduler);
        auto executor = std::make_unique<AicpuExecutor>();

        auto context = std::make_unique<RuntimeContext>();
        auto header = std::make_unique<SharedMemoryHeader>();
        context->orchestrator.sm_header = header.get();
        context->scheduler.sm_header = header.get();
        // The very same value can be published by a runtime completion and
        // reported explicitly. A losing report must not change the source.
        if (!test.application_first) header->orch_error_code.store(test.code);
        rt_report_fatal(context.get(), test.code, __func__, "business check");
        ASSERT_EQ(header->is_application_error(test.code), test.application_first);
        header->sched_error_code.store(test.scheduler);
        auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *context, TaskId::make(0, 19));
        uint32_t counter = 1;
        slab.entries[0] = {
            reinterpret_cast<uint64_t>(&counter), 0, 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0
        };
        slab.count = 1;
        executor->snapshot_run_terminal(context.get());
        NativeInvocationCompletion completion;
        ASSERT_TRUE(completion.begin(1));
        native_completion = &completion;
        auto reset = RAIIScopeGuard([] {
            native_completion = nullptr;
        });
        ASSERT_TRUE(executor->terminal_publisher_.handoff());
        EXPECT_EQ(
            completion.finish(
                0, 0,
                [&](RunTerminalSelection selection, const void *payload, size_t bytes) {
                    EXPECT_EQ(selection.code, -test.code);
                    EXPECT_EQ(bytes, test.drain ? sizeof(Cancelled) : SHARED_MEMORY_ERROR_TAIL_BYTES);
                    if (bytes == SHARED_MEMORY_ERROR_TAIL_BYTES) {
                        SharedMemoryHeader host{};
                        memcpy(reinterpret_cast<uint8_t *>(&host) + SHARED_MEMORY_ERROR_TAIL_OFFSET, payload, bytes);
                        EXPECT_TRUE(host.is_application_error(host.orch_error_code.load()));
                    } else if (bytes == sizeof(Cancelled)) {
                        Cancelled result;
                        memcpy(&result, payload, sizeof(result));
                        EXPECT_EQ(result.retirement.drained_conditions, 1u);
                        EXPECT_EQ(result.retirement.complete, test.complete ? 1u : 0u);
                        EXPECT_EQ(
                            result.retirement.async_error, test.complete ? 0 : SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED
                        );
                    }
                    return NativeTerminalPublication::Published;
                }
            ),
            -test.code
        );
    }
}

TEST(EntryCacheDeinit, DetailedKernelFailureDrainsItsPendingRecord) {
    auto executor = std::make_unique<AicpuExecutor>();
    auto runtime = std::make_unique<RuntimeContext>();
    auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *runtime, TaskId::make(0, 19));
    alignas(CHIP_ALIGN_SIZE) uint64_t record = 0;
    slab.count = 1;
    slab.error_code = static_cast<int32_t>(KernelErrorCode::INDEX_OUT_OF_RANGE) | kernel_validation::detail_bit;
    slab.entries[0] = {reinterpret_cast<uint64_t>(&record), 7, 0, COMPLETION_ENGINE_SDMA,
                       COMPLETION_TYPE_SDMA_EVENT_RECORD,   0};
    KernelErrorCleanup cleanup{};
    executor->sched_ctx_.drain_cancelled_run(0, cleanup);
    EXPECT_EQ(cleanup.async_error, SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(cleanup.complete, 0u);
    __atomic_store_n(&record, 7, __ATOMIC_RELEASE);
    executor->sched_ctx_.drain_cancelled_run(UINT64_MAX, cleanup);
    EXPECT_EQ(cleanup.async_error, 0);
    EXPECT_EQ(cleanup.drained_conditions, 1u);
    EXPECT_EQ(cleanup.complete, 1u);
}

TEST(EntryCacheDeinit, AsyncFailureRetainsPendingAndInvalidRecords) {
    for (const int code : {SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW}) {
        auto executor = std::make_unique<AicpuExecutor>();
        auto runtime = std::make_unique<RuntimeContext>();
        auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *runtime, TaskId::make(0, 19));
        alignas(CHIP_ALIGN_SIZE) uint64_t record = 0;
        slab.count = 1;
        slab.error_code = code;
        slab.entries[0] = {reinterpret_cast<uint64_t>(&record), 7, 0, COMPLETION_ENGINE_SDMA,
                           COMPLETION_TYPE_SDMA_EVENT_RECORD,   0};
        KernelErrorCleanup cleanup{};
        executor->sched_ctx_.drain_cancelled_run(0, cleanup);
        EXPECT_EQ(cleanup.complete, 0u);
        EXPECT_EQ(cleanup.async_error, SIMPLER_ERROR_SCHEDULER_TIMEOUT);
        EXPECT_EQ(slab.count, 1u);
        EXPECT_EQ(slab.entries[0].backend_cookie, 7u);
        slab.entries[0].addr = 0;
        executor->sched_ctx_.drain_cancelled_run(UINT64_MAX, cleanup);
        EXPECT_EQ(cleanup.async_error, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_EQ(cleanup.complete, 0u);
        EXPECT_EQ(cleanup.drained_conditions, 0u);
        EXPECT_EQ(slab.error_code, code);
    }
}

TEST(EntryCacheDeinit, RdmaCancellationReclaimsOnlySuccessfulCqes) {
    for (const bool failed : {false, true}) {
        using pto::comm::rdma::RdmaInfo;
        using pto::comm::rdma::in_die::Queue;
        struct Workspace {
            RdmaInfo info{};
            Queue queues[2]{};
        } workspace;
        uint32_t cqe[2][8]{};
        alignas(128) uint32_t head = 1;
        alignas(128) uint32_t tail = 0;
        alignas(128) uint32_t sq_tail = 0;
        uint64_t doorbell = 0;
        workspace.info.magic = pto::comm::rdma::kRdmaWorkspaceMagic;
        workspace.info.version = pto::comm::rdma::kRdmaWorkspaceVersion;
        workspace.info.backend = pto::comm::RdmaBackend::IN_DIE;
        workspace.info.rankCount = 2;
        workspace.info.qpNum = 1;
        workspace.info.sqPtr = reinterpret_cast<uint64_t>(workspace.queues);
        workspace.info.scqPtr = workspace.info.sqPtr;
        workspace.info.memPtr = workspace.info.sqPtr + sizeof(workspace.queues);
        auto &queue = workspace.queues[1];
        queue.cq.buffer = reinterpret_cast<uint64_t>(cqe);
        queue.cq.depth = 2;
        queue.cq.stride = 32;
        queue.cq.tail = reinterpret_cast<uint64_t>(&tail);
        queue.cq.doorbell = reinterpret_cast<uint64_t>(&doorbell);
        queue.sq.head = reinterpret_cast<uint64_t>(&head);
        queue.sq.tail = reinterpret_cast<uint64_t>(&sq_tail);
        auto executor = std::make_unique<AicpuExecutor>();
        auto runtime = std::make_unique<RuntimeContext>();
        auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *runtime, TaskId::make(0, 19));
        slab.count = 1;
        slab.entries[0] = {(uint64_t{1} << 32) | 1, reinterpret_cast<uint64_t>(&workspace),   0,
                           COMPLETION_ENGINE_ROCE,  COMPLETION_TYPE_RDMA_IN_DIE_EVENT_HANDLE, 0};
        KernelErrorCleanup cleanup{};
        executor->sched_ctx_.drain_cancelled_run(0, cleanup);
        EXPECT_EQ(cleanup.complete, 0U);
        EXPECT_EQ(cleanup.async_error, SIMPLER_ERROR_SCHEDULER_TIMEOUT);
        cqe[0][0] = failed ? 0x380 : 0x80;
        cleanup = {};
        executor->sched_ctx_.drain_cancelled_run(UINT64_MAX, cleanup);
        EXPECT_EQ(cleanup.complete, failed ? 0U : 1U);
        EXPECT_EQ(cleanup.async_error, failed ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_NONE);
        EXPECT_EQ(cleanup.drained_conditions, failed ? 0U : 1U);
        EXPECT_EQ(tail, failed ? 0U : 1U);
        EXPECT_EQ(slab.count, 1U);
    }
}

TEST(EntryCacheDeinit, WaitListTrackingFailureCannotCertifyCompleteRetirement) {
    for (const int code : {SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW}) {
        auto executor = std::make_unique<AicpuExecutor>();
        auto runtime = std::make_unique<RuntimeContext>();
        auto header = std::make_unique<SharedMemoryHeader>();
        header->sched_error_code.store(code);
        runtime->scheduler.sm_header = header.get();
        auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *runtime, TaskId::make(0, 19));
        alignas(CHIP_ALIGN_SIZE) uint64_t record = 7;
        slab.count = 1;
        slab.entries[0] = {reinterpret_cast<uint64_t>(&record), 7, 0, COMPLETION_ENGINE_SDMA,
                           COMPLETION_TYPE_SDMA_EVENT_RECORD,   0};
        KernelErrorCleanup cleanup{};
        executor->sched_ctx_.drain_cancelled_run(UINT64_MAX, cleanup);
        EXPECT_EQ(cleanup.drained_conditions, 1u);
        EXPECT_EQ(cleanup.complete, 0u);
        EXPECT_EQ(cleanup.async_error, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        EXPECT_EQ(header->sched_error_code.load(), code);
    }
}

TEST(EntryCacheDeinit, SchedulerEntryResetsPreviousRunStateBeforeValidation) {
    SchedulerContext context;
    ChipTaskSlotState running{};
    ChipTaskSlotState pending{};
    Runtime runtime;
    runtime.dev.gm_sm_ptr_ = nullptr;
    runtime.dev.callable_table_addr_ = 0;
    runtime.dev.callable_table_len_ = 0;
    for (int workers : {3, 0, RUNTIME_MAX_WORKER, 4, 3}) {
        SCOPED_TRACE(workers);
        SchedulerContextTestPeer::dirty(context, running, pending);
        context.deinit();
        runtime.dev.worker_count = workers;
        EXPECT_EQ(context.pre_handshake_init(&runtime, 2, 1, 0), workers > 0 && workers % 3 == 0 ? 0 : -1);
        SchedulerContextTestPeer::expect_entry_reset(context);
    }
}

TEST(EntryCacheDeinit, PeerCounterMustArriveBeforeFailedRunFinishes) {
    for (const bool in_wait_list : {false, true}) {
        SCOPED_TRACE(in_wait_list);
        auto executor = std::make_unique<AicpuExecutor>();

        auto context = std::make_unique<RuntimeContext>();
        auto header = std::make_unique<SharedMemoryHeader>();
        context->orchestrator.sm_header = header.get();
        context->scheduler.sm_header = header.get();
        header->sched_error_code.store(SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
        const auto task = TaskId::make(0, 23);
        auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *context, task);
        alignas(CHIP_ALIGN_SIZE) uint32_t counter = 0;
        auto &waits = context->scheduler.async_wait_list;
        if (in_wait_list) {
            waits.count.store(1);
            auto &entry = waits.entries[0];
            entry.task_token = task;
            entry.condition_count = 1;
            entry.waiting_completion_count = 1;
            entry.conditions[0].counter_addr = &counter;
            entry.conditions[0].addr = reinterpret_cast<uint64_t>(&counter);
            entry.conditions[0].expected_value = 1;
        } else {
            slab.count = 1;
            slab.error_code = SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE;
            slab.entries[0] = {
                reinterpret_cast<uint64_t>(&counter), 0, 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0
            };
        }
        std::promise<void> polled, release;
        auto polled_future = polled.get_future();
        auto release_future = release.get_future().share();
        auto snapshot = std::async(std::launch::async, [&] {
            pending_poll = &polled;
            release_pending = release_future;
            executor->snapshot_run_terminal(context.get());
            pending_poll = nullptr;
        });
        EXPECT_EQ(polled_future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_EQ(snapshot.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
        __atomic_store_n(&counter, 1, __ATOMIC_RELEASE);
        release.set_value();
        snapshot.get();
        NativeInvocationCompletion completion;
        ASSERT_TRUE(completion.begin(1));
        native_completion = &completion;
        auto clear_completion = RAIIScopeGuard([] {
            native_completion = nullptr;
        });
        ASSERT_TRUE(executor->terminal_publisher_.handoff());
        native_completion = nullptr;
        EXPECT_EQ(
            completion.finish(
                0, 0,
                [](RunTerminalSelection selection, const void *, size_t) {
                    EXPECT_EQ(selection.code, -SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
                    return NativeTerminalPublication::Published;
                }
            ),
            -SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE
        );
        KernelErrorCleanup cleanup{};
        executor->sched_ctx_.drain_cancelled_run(UINT64_MAX, cleanup);
        EXPECT_EQ(cleanup.complete, 1u);
        EXPECT_EQ(cleanup.drained_conditions, 1u);
        EXPECT_EQ(counter, 1u);
        if (in_wait_list) {
            EXPECT_EQ(waits.count.load(), 1);
            EXPECT_EQ(waits.entries[0].waiting_completion_count, 1);
            EXPECT_TRUE(waits.entries[0].conditions[0].retired);
        } else {
            EXPECT_EQ(slab.count, 1u);
            EXPECT_EQ(slab.error_code, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
        }
    }
}

TEST(EntryCacheDeinit, MissingPeerCounterRetainsIdentityAndOriginalError) {
    auto executor = std::make_unique<AicpuExecutor>();
    auto context = std::make_unique<RuntimeContext>();
    auto header = std::make_unique<SharedMemoryHeader>();
    context->scheduler.sm_header = header.get();
    header->sched_error_code.store(SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    const auto task = TaskId::make(0, 23);
    auto &slab = SchedulerContextTestPeer::prepare(executor->sched_ctx_, *context, task);
    alignas(CHIP_ALIGN_SIZE) uint32_t counter = 0;
    slab.count = 1;
    slab.error_code = SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE;
    slab.entries[0] = {reinterpret_cast<uint64_t>(&counter), 0, 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0};
    KernelErrorCleanup cleanup{};
    executor->sched_ctx_.drain_cancelled_run(0, cleanup);
    EXPECT_EQ(cleanup.complete, 0u);
    EXPECT_EQ(cleanup.drained_conditions, 0u);
    EXPECT_EQ(cleanup.async_error, SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(cleanup.task_token, TaskId::to_uint64(task));
    EXPECT_EQ(counter, 0u);
    EXPECT_EQ(slab.count, 1u);
    EXPECT_EQ(slab.entries[0].addr, reinterpret_cast<uint64_t>(&counter));
    EXPECT_EQ(slab.entries[0].expected_value, 1u);
    EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    counter = 1;
    executor->sched_ctx_.drain_cancelled_run(UINT64_MAX, cleanup);
    EXPECT_EQ(cleanup.complete, 1u);
    EXPECT_EQ(cleanup.drained_conditions, 1u);
    EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
}

TEST(EntryCacheDeinit, CoreExecStateLayoutPlacesRetirementStateInDedicatedCacheLine) {
    EXPECT_EQ(sizeof(CoreExecState), 64u);
    EXPECT_EQ(alignof(CoreExecState), 64u);
    EXPECT_EQ(offsetof(CoreExecState, retirement_state), 38u);
    EXPECT_TRUE(std::is_trivially_copyable_v<CoreExecState>);
    auto executor = std::make_unique<AicpuExecutor>();
    SchedulerContextTestPeer::check_core_exec_state_cache_line_isolation(executor->sched_ctx_);
}

TEST(EntryCacheDeinit, DeinitAndResetEntryStateResetAllCoordinationAtomicsAndTrackers) {
    auto runtime = std::make_unique<Runtime>();
    int32_t affinity_index = 0;
    ASSERT_EQ(platform_aicpu_affinity_bind_thread(&affinity_index), 0);
    auto unbind = RAIIScopeGuard([] {
        platform_aicpu_affinity_bind_thread(nullptr);
    });
    auto executor = std::make_unique<AicpuExecutor>();
    ChipTaskSlotState slot{};
    SchedulerContextTestPeer::dirty_all_coordination_state(executor->sched_ctx_, slot);
    executor->runtime_init_ready_.store(true, std::memory_order_relaxed);
    executor->normal_path_claims_.store(4, std::memory_order_relaxed);
    executor->aicpu_thread_num_ = 4;
    executor->sched_thread_num_ = 3;
    executor->serial_orch_sched_ = true;
    executor->init_done_.store(true, std::memory_order_relaxed);
    executor->init_failed_.store(true, std::memory_order_relaxed);
    executor->hs_setup_done_.store(true, std::memory_order_relaxed);
    executor->hs_arrived_.store(3, std::memory_order_relaxed);
    executor->hs_thread_seq_.store(4, std::memory_order_relaxed);
    executor->thread_idx_.store(4, std::memory_order_relaxed);

    executor->deinit(runtime.get());

    SchedulerContextTestPeer::expect_all_coordination_reset(executor->sched_ctx_);
    EXPECT_FALSE(executor->runtime_init_ready_.load(std::memory_order_acquire));
    EXPECT_EQ(executor->normal_path_claims_.load(std::memory_order_acquire), 0);
    EXPECT_EQ(executor->aicpu_thread_num_, 0);
    EXPECT_EQ(executor->sched_thread_num_, 0);
    EXPECT_FALSE(executor->serial_orch_sched_);
    EXPECT_FALSE(executor->init_done_.load(std::memory_order_acquire));
    EXPECT_FALSE(executor->init_failed_.load(std::memory_order_acquire));
    EXPECT_FALSE(executor->hs_setup_done_.load(std::memory_order_acquire));
    EXPECT_EQ(executor->hs_arrived_.load(std::memory_order_acquire), 0);
    EXPECT_EQ(executor->hs_thread_seq_.load(std::memory_order_acquire), 0);
    EXPECT_EQ(executor->thread_idx_.load(std::memory_order_acquire), 0);

    runtime->dev.worker_count = 6;
    runtime->dev.gm_sm_ptr_ = nullptr;
    runtime->dev.callable_table_addr_ = 0;
    runtime->dev.callable_table_len_ = 0;
    EXPECT_EQ(executor->sched_ctx_.pre_handshake_init(runtime.get(), 2, 1, 0), 0);
}

TEST(EntryCacheDeinit, ReleasedCleanCountTracksUniqueReleasesWithoutDoubleCount) {
    auto runtime = std::make_unique<Runtime>();
    int32_t affinity_index = 0;
    ASSERT_EQ(platform_aicpu_affinity_bind_thread(&affinity_index), 0);
    auto unbind = RAIIScopeGuard([] {
        platform_aicpu_affinity_bind_thread(nullptr);
    });
    auto executor = std::make_unique<AicpuExecutor>();
    auto &context = executor->sched_ctx_;
    SchedulerContextTestPeer::publish_workers(context, *runtime, 6);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 0);

    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {0, 1, 1, 4}), 0);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 3);
    EXPECT_FALSE(context.active_workers_clean_invalidated());

    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {0, 1, 4}), 0);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 3);
    EXPECT_FALSE(context.active_workers_clean_invalidated());

    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {2, 3, 5}), 0);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 6);
    EXPECT_TRUE(context.active_workers_clean_invalidated());

    executor->deinit(runtime.get());
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 0);
}

TEST(EntryCacheDeinit, ReleasedCleanCountExcludesFailedReleasesAndEmergencyOverlap) {
    auto runtime = std::make_unique<Runtime>();
    int32_t affinity_index = 0;
    ASSERT_EQ(platform_aicpu_affinity_bind_thread(&affinity_index), 0);
    auto unbind = RAIIScopeGuard([] {
        platform_aicpu_affinity_bind_thread(nullptr);
    });
    auto executor = std::make_unique<AicpuExecutor>();
    auto &context = executor->sched_ctx_;

    // Partial failure: released[i] == false must not increment released_clean_count_.
    SchedulerContextTestPeer::publish_workers(context, *runtime, 6);
    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {0, 1}), 0);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 2);
    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {2, 3}, {false, true}), -1);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 3);
    EXPECT_FALSE(context.active_workers_clean_invalidated());
    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {4, 5}), 0);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 5);
    EXPECT_FALSE(context.active_workers_clean_invalidated());

    executor->deinit(runtime.get());
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 0);

    // Emergency overlap: even when every worker reaches released_clean_count_ == 6,
    // fatal_shutdown_started_ keeps active_workers_clean_invalidated() false.
    SchedulerContextTestPeer::publish_workers(context, *runtime, 6);
    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {0, 1, 2}), 0);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 3);
    SchedulerContextTestPeer::set_fatal_shutdown(context, true);
    EXPECT_EQ(SchedulerContextTestPeer::retire_ids(context, *runtime, {3, 4, 5}), 0);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 6);
    EXPECT_FALSE(context.active_workers_clean_invalidated());

    executor->deinit(runtime.get());
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(context), 0);
}

TEST(EntryCacheDeinit, SchedulerContextIsolatesEarlyStagingAndCompletedTasksCacheLines) {
    auto context = std::make_unique<SchedulerContext>();
    SchedulerContextTestPeer::check_scheduler_context_hot_cache_lines(*context);
}
