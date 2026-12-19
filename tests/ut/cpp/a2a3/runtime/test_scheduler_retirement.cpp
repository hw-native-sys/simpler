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
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "runtime.h"
#include "scheduler/scheduler_context.h"
#ifdef PTO_ASYNC_WAIT_H
#include "aicpu/aicpu_device_config.h"
#include "aicpu/cache_maintenance.h"
#include "runtime_core.h"
#else
#include "common/host_build_graph/hbg_graph_image_test_support.h"
#include "common/native_invocation_evidence.h"
// Exercise the private HBG executor that snapshots the scheduler header.
// NOLINTNEXTLINE(bugprone-suspicious-include)
#include "aicpu/aicpu_executor.cpp"
#endif

namespace {
constexpr int kCores = 6;
int active_test_cores = kCores;
std::array<std::atomic<int>, PLATFORM_MAX_CORES> opened{};
std::array<std::atomic<int>, PLATFORM_MAX_CORES> retired{};
std::array<uint32_t, PLATFORM_MAX_CORES> conditions{};
std::array<Handshake *, PLATFORM_MAX_CORES> expected_reports{};
std::atomic<int> batches{0};
std::atomic<int> deadlines{0};
std::mutex init_mutex;
std::condition_variable init_cv;
bool pause_open = false;
bool open_paused = false;
bool resume_open = false;
bool silent_first_core = false;
int silent_core_id = -1;
#ifdef PTO_ASYNC_WAIT_H
std::function<void(const void *const *, size_t, size_t)> on_report_flush;
std::function<void(const void *const *, size_t, size_t)> on_report_invalidate;
std::function<void(const AicoreExitTarget *, size_t, const bool *, bool)> on_retire_batch;
std::function<void(AicoreExitTarget *, size_t &, const AicoreExitReadiness &)> on_retire_poll;
std::function<void(uint64_t)> on_retire_deadline;
std::function<void(AicoreExitTarget *, size_t &, const AicoreExitReadiness &)> on_after_retire_poll;
bool mock_enroll_closing = false;
#endif
std::shared_future<void> peer_dispatch_exits;
#ifndef PTO_ASYNC_WAIT_H
struct ExitProbe {
    alignas(8) uint64_t data_main = AICPU_IDLE_TASK_ID;
    bool pause_doorbell = false;
    std::promise<void> doorbell_entered;
    std::promise<void> resume_doorbell;
    std::promise<void> first_sweep;
    std::promise<void> resume_ack;
    bool ack = false;
};
ExitProbe *exit_probe = nullptr;
#endif

template <typename Context>
auto initialize(Context &context, Runtime *runtime, uint64_t regs, int)
    -> decltype(context.pre_handshake_init(runtime, 3, 2, regs)) {
    return context.pre_handshake_init(runtime, 3, 2, regs);
}
template <typename Context>
auto initialize(Context &context, Runtime *runtime, uint64_t regs, long)
    -> decltype(context.pre_handshake_init(runtime, 3, regs)) {
    return context.pre_handshake_init(runtime, 3, regs);
}

template <typename Context>
auto handshake_owned(Context &context, Runtime *runtime, int owner, int)
    -> decltype(context.handshake_owned_clusters(runtime, owner, 2), bool()) {
    context.handshake_owned_clusters(runtime, owner, 2);
    context.assign_own_clusters(runtime, owner);
    return true;
}
template <typename Context>
bool handshake_owned(Context &, Runtime *, int, long) {
    return false;
}

template <typename Context>
auto handshake_owned_only(Context &context, Runtime *runtime, int owner, int)
    -> decltype(context.handshake_owned_clusters(runtime, owner, 2), bool()) {
    context.handshake_owned_clusters(runtime, owner, 2);
    return true;
}

template <typename Context>
bool handshake_owned_only(Context &, Runtime *, int, long) {
    return false;
}

template <typename Context>
auto assign_owned(Context &context, Runtime *runtime, int owner, int)
    -> decltype(context.assign_own_clusters(runtime, owner), bool()) {
    context.assign_own_clusters(runtime, owner);
    return true;
}

template <typename Context>
bool assign_owned(Context &, Runtime *, int, long) {
    return false;
}
}  // namespace

uint32_t platform_get_physical_cores_count() { return static_cast<uint32_t>(active_test_cores); }
uint64_t platform_aicore_exit_deadline() { return ++deadlines; }
uint64_t read_reg(uint64_t, RegId) { return AICORE_IDLE_VALUE; }
volatile uint32_t *get_reg_ptr(uint64_t address, RegId reg) {
#ifndef PTO_ASYNC_WAIT_H
    if (exit_probe && reg == RegId::DATA_MAIN_BASE && address == 2) {
        if (exit_probe->pause_doorbell) {
            exit_probe->doorbell_entered.set_value();
            EXPECT_EQ(
                exit_probe->resume_doorbell.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready
            );
        }
        return reinterpret_cast<volatile uint32_t *>(&exit_probe->data_main);
    }
#endif
    return &conditions.at(address - 1);
}

#ifdef PTO_ASYNC_WAIT_H
void AsyncWaitList::log_diagnostics(AICoreCompletionMailbox *, const char *) {}

namespace aicpu_cache_maintenance {
void invalidate_range_impl(const void *, size_t) {}
void invalidate_ranges_impl(const void *const *reports, size_t count, size_t bytes_per_range) {
    if (on_report_invalidate) on_report_invalidate(reports, count, bytes_per_range);
}
void flush_range_impl(const void *, size_t) {}
void flush_ranges_impl(const void *const *reports, size_t count, size_t bytes_per_range) {
    if (on_report_flush) on_report_flush(reports, count, bytes_per_range);
}
}  // namespace aicpu_cache_maintenance
#endif

void platform_init_aicore_regs(uint64_t address) {
    ++opened.at(address - 1);
    std::unique_lock<std::mutex> lock(init_mutex);
    if (pause_open && address == static_cast<uint64_t>(active_test_cores)) {
        open_paused = true;
        init_cv.notify_all();
        init_cv.wait(lock, [] {
            return resume_open;
        });
    }
}

int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t deadline, bool *released, AicoreExitReadiness readiness
) {
    ++batches;
#ifdef PTO_ASYNC_WAIT_H
    if (on_retire_deadline) on_retire_deadline(deadline);
#endif
    if (readiness.enroll.poll != nullptr && readiness.enroll.final_count != nullptr) {
        *readiness.enroll.final_count = count;
    }
    if (peer_dispatch_exits.valid()) {
        EXPECT_EQ(peer_dispatch_exits.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    }
    // Mirror one platform sweep. The test controls when the ACK deadline expires.
    bool sent[PLATFORM_MAX_CORES]{};

    for (size_t i = 0; i < count; ++i) {
        const auto core = targets[i].reg_addr - 1;
        EXPECT_LT(core, static_cast<uint64_t>(active_test_cores));
        if (core >= static_cast<uint64_t>(active_test_cores)) continue;
        EXPECT_EQ(opened[core].load(), 1);
        EXPECT_NE(targets[i].teardown, nullptr);
#ifdef PTO_ASYNC_WAIT_H
        EXPECT_EQ(targets[i].exit_ack, &expected_reports[core]->exit_ack);
#else
        EXPECT_EQ(targets[i].exit_ack, nullptr);
#endif
        sent[i] = !readiness.ready || readiness.ready(readiness.context, i);
        if (!sent[i]) continue;
        ++retired[core];
#ifndef PTO_ASYNC_WAIT_H
        if (exit_probe && core == 1) exit_probe->data_main = AICORE_EXIT_SIGNAL;
#endif
    }
    bool effective_wave_close = readiness.wave_close;
#ifdef PTO_ASYNC_WAIT_H
    if (readiness.enroll.poll != nullptr && on_retire_poll) {
        on_retire_poll(readiness.enroll.targets, count, readiness);
        for (int poll_iter = 0; poll_iter < 4; ++poll_iter) {
            AicoreExitEnrollOut out{deadline, false, false};
            const size_t max_add = readiness.enroll.capacity > count ? (readiness.enroll.capacity - count) : 0;
            const size_t added = readiness.enroll.poll(
                readiness.enroll.context, readiness.enroll.targets, count, max_add, mock_enroll_closing, &out
            );
            if (added > 0 && on_retire_deadline) on_retire_deadline(out.added_deadline);
            if (out.stop_wave_close) effective_wave_close = false;
            for (size_t k = 0; k < added; ++k) {
                const size_t idx = count + k;
                const auto core = targets[idx].reg_addr - 1;
                EXPECT_LT(core, static_cast<uint64_t>(active_test_cores));
                if (core < static_cast<uint64_t>(active_test_cores)) {
                    EXPECT_EQ(opened[core].load(), 1);
                    sent[idx] = true;
                    ++retired[core];
                }
            }
            count += added;
            if (added == 0 || out.stop_enroll) break;
        }
        if (on_after_retire_poll) on_after_retire_poll(readiness.enroll.targets, count, readiness);
        if (readiness.enroll.final_count != nullptr) *readiness.enroll.final_count = count;
    }
#endif
    bool timed_out = false;
    for (size_t i = 0; i < count; ++i) {
        const auto core = targets[i].reg_addr - 1;
        if (core >= static_cast<uint64_t>(active_test_cores)) continue;
        bool success = sent[i] && !(silent_first_core && core == 0) && static_cast<int>(core) != silent_core_id;
#ifndef PTO_ASYNC_WAIT_H
        if (exit_probe && core == 1) {
            exit_probe->first_sweep.set_value();
            EXPECT_EQ(exit_probe->resume_ack.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready);
            exit_probe->ack = sent[i] && exit_probe->data_main == AICORE_EXIT_SIGNAL;
            success = exit_probe->ack;
        }
#endif
        if (released != nullptr) released[i] = success;
        if (success && targets[i].teardown != nullptr) {
            if (targets[i].exit_ack != nullptr)
                __atomic_store_n(targets[i].exit_ack, AICORE_EXIT_ACKNOWLEDGED, __ATOMIC_RELEASE);
            __atomic_store_n(&targets[i].teardown->post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELEASE);
        }
        timed_out |= !success;
    }
#ifdef PTO_ASYNC_WAIT_H
    if (on_retire_batch) on_retire_batch(targets, count, released, effective_wave_close);
#endif
    return timed_out ? -1 : 0;
}

class SchedulerContextTestPeer {
public:
#ifdef PTO_ASYNC_WAIT_H
    static void bind_async(SchedulerContext &context, RuntimeContext &runtime) {
        context.rt_ = &runtime;
        context.sched_ = &runtime.scheduler;
        context.runtime_bound_.store(true, std::memory_order_release);
    }
    static DeferredCompletionSlab &slab(SchedulerContext &context, TaskId task) {
        context.payload_per_core_[0][0].local_context.async_ctx.task_token = task;
        return context.deferred_slab_per_core_[0][0];
    }
    static void set_handshake_failed(SchedulerContext &context, bool v) {
        context.handshake_failed_.store(v, std::memory_order_release);
    }
    static void set_clean_dispatch_completed(SchedulerContext &context, bool v) {
        context.clean_dispatch_completed_.store(v, std::memory_order_release);
    }
    static void set_runtime_bound(SchedulerContext &context, bool v) {
        context.runtime_bound_.store(v, std::memory_order_release);
    }
    static int32_t released_clean_count(const SchedulerContext &context) {
        return context.released_clean_count_.load(std::memory_order_acquire);
    }
    static uint8_t retirement_state(const SchedulerContext &context, int32_t core_id) {
        return __atomic_load_n(&context.core_exec_states_[core_id].retirement_state, __ATOMIC_ACQUIRE);
    }
    static constexpr uint8_t kReleasedStateMask = SchedulerContext::RETIREMENT_READY |
                                                  SchedulerContext::RETIREMENT_REQUESTED |
                                                  SchedulerContext::RETIREMENT_RELEASED;
    static constexpr uint8_t kClaimedNotReleasedMask =
        SchedulerContext::RETIREMENT_READY | SchedulerContext::RETIREMENT_REQUESTED;
    static void set_completed(SchedulerContext &context, bool v) {
        context.completed_.store(v, std::memory_order_release);
    }
    static void bind_header(SchedulerContext &context, SchedulerState &sched, SharedMemoryHeader &header) {
        context.sched_ = &sched;
        sched.sm_header = &header;
        context.runtime_bound_.store(true, std::memory_order_release);
    }
    static int32_t retire_cores_wave(SchedulerContext &context, Runtime *runtime, const int32_t *ids, int32_t count) {
        return context.retire_cores(runtime, ids, count, true);
    }
    static bool orch_retire_assist(const SchedulerContext &context) { return context.orch_retire_assist_; }
    static uint32_t sched_retire_ready_mask(const SchedulerContext &context) {
        return context.sched_retire_ready_mask_.load(std::memory_order_acquire);
    }
    static uint32_t aborted_bit() { return SchedulerContext::kOrchAssistAbortedBit; }
    static void set_aborted_bit(SchedulerContext &context) {
        context.sched_retire_ready_mask_.fetch_or(SchedulerContext::kOrchAssistAbortedBit, std::memory_order_acq_rel);
    }
    static void set_sched_ready_bit(SchedulerContext &context, int32_t thread_idx) {
        context.sched_retire_ready_mask_.fetch_or(1u << static_cast<uint32_t>(thread_idx), std::memory_order_acq_rel);
    }
    static void
    handle_assist_abort_call(SchedulerContext &context, Runtime *runtime, uint32_t &adopted_mask, int32_t &rc) {
        context.handle_assist_abort(runtime, adopted_mask, rc);
    }
    static void set_tracker_ready(SchedulerContext &context, int32_t t, bool v) {
        context.tracker_ready_[t].store(v, std::memory_order_release);
    }
    static const int32_t *tracker_core_ids(const SchedulerContext &context, int thread) {
        return context.core_trackers_[thread].core_ids();
    }
    static int32_t tracker_core_num(const SchedulerContext &context, int thread) {
        return context.core_trackers_[thread].core_num();
    }
    static void
    handshake_owned_clusters_call(SchedulerContext &context, Runtime *runtime, int32_t tidx, int32_t active_threads) {
        context.handshake_owned_clusters(runtime, tidx, active_threads);
    }
    static void assign_own_clusters_call(SchedulerContext &context, Runtime *runtime, int32_t tidx) {
        context.assign_own_clusters(runtime, tidx);
    }
    static LoopAction handle_orchestrator_exit_call(
        SchedulerContext &context, int32_t thread_idx, SharedMemoryHeader *header, Runtime *runtime, int32_t &task_count
    ) {
        return context.handle_orchestrator_exit(thread_idx, header, runtime, task_count);
    }
#else
    static void fail_requeue(SchedulerContext &ctx, Runtime *runtime) {
        ctx.fail_scheduler(runtime, 0, SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    }
    static auto prepared_token(uint64_t &data_main) {
        return SchedulerContext::PublishHandle{
            reinterpret_cast<uint64_t>(&data_main) - reg_offset(RegId::DATA_MAIN_BASE), 17, 1, nullptr,
            TASK_TIMING_SLOT_NONE
        };
    }
    static void publish_prepared(SchedulerContext &ctx, const SchedulerContext::PublishHandle &handle) {
        RegisterPublications::CoreMask cores{};
        ctx.publish_task_batch(1, &handle, 1, cores, [&] {
            ctx.publish_subtask_to_core(handle, 0, 1);
        });
    }
    static DeferredCompletionSlab &finish_first_core(SchedulerContext &context, int thread, ChipTaskSlotState &slot) {
        auto &tracker = context.core_trackers_[thread];
        const int core_id = tracker.get_core_id_by_offset(0);
        auto &core = context.core_exec_states_[core_id];
        core.running_slot_state = &slot;
        core.running_reg_task_id = 0;
        core.running_subslot = SubtaskSlot::AIC;
        tracker.change_core_state(0);
        conditions[core_id] = MAKE_FIN_VALUE(0);
        return context.deferred_slab_per_core_[core_id][0];
    }

    static CompletedTaskQueue &completion_queue(SchedulerContext &context, int thread) {
        return context.sp_queues_[thread];
    }

    // Production retains the buffers on its static executor for the next attach.
    static void release_completed_queues(SchedulerContext &context) {
        for (auto &queue : context.sp_queues_)
            queue.destroy();
    }
#endif
    static int32_t request_all(SchedulerContext &context, Runtime *runtime) {
        return context.retire_all_cores(runtime);
    }
    static void emergency(SchedulerContext &context, Runtime *runtime) { context.emergency_shutdown(runtime); }
    static bool handshake_failed(const SchedulerContext &context) {
        return context.handshake_failed_.load(std::memory_order_acquire);
    }
    static int32_t request(SchedulerContext &context, Runtime *runtime, const int32_t *ids, int count) {
        return context.retire_cores(runtime, ids, count);
    }
    static void clear_register_address(SchedulerContext &context, int core) {
        context.core_exec_states_[core].reg_addr = 0;
    }
    static void clear_ownership(SchedulerContext &context) {
        context.core_trackers_[0].init(0);
        context.core_trackers_[1].init(0);
    }
    static void force_assignment_failure(SchedulerContext &context) {
        // Fault-injected discovery geometry stays within the allocated tables.
        context.cores_total_num_ = PLATFORM_MAX_CORES;
#ifdef PTO_ASYNC_WAIT_H
        context.aicpu_thread_num_ = 2;
#else
        context.thread_plan_ = {2, false};
#endif
        for (int i = 0; i < PLATFORM_MAX_CORES; ++i)
            context.core_type_compact_[i] = static_cast<uint8_t>(CoreType::AIC);
    }
    static void assign(SchedulerContext &context) {
        context.core_trackers_[0].init(1);
        context.core_trackers_[0].set_cluster(0, 0, 2, 3);
        context.core_trackers_[1].init(1);
        context.core_trackers_[1].set_cluster(0, 1, 4, 5);
#ifdef PTO_ASYNC_WAIT_H
        set_tracker_ready(context, 0, true);
        set_tracker_ready(context, 1, true);
#endif
    }
#ifndef PTO_ASYNC_WAIT_H
    static void enable_graphs(SchedulerContext &context) {
        context.thread_plan_ = {4, true};
        context.materializer_.reset(true);
    }
#endif
};

class SchedulerRetirement : public testing::Test {
protected:
#ifdef PTO_ASYNC_WAIT_H
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
#else
    std::unique_ptr<AicpuExecutor> executor = std::make_unique<AicpuExecutor>();
    SchedulerContext *context = &executor->sched_ctx_;
#endif
    std::unique_ptr<Runtime> runtime = std::make_unique<Runtime>();
    std::array<uint64_t, kCores> regs{};

    void SetUp() override {
        active_test_cores = kCores;
        batches = 0;
        deadlines = 0;
        pause_open = false;
        open_paused = false;
        resume_open = false;
        silent_first_core = false;
        for (int i = 0; i < PLATFORM_MAX_CORES; ++i) {
            opened[i] = 0;
            retired[i] = 0;
            conditions[i] = 0;
            expected_reports[i] = nullptr;
        }
        for (int i = 0; i < kCores; ++i) {
            regs[i] = i + 1;
        }
        runtime->set_worker_count(kCores);
        ASSERT_EQ(initialize(*context, runtime.get(), reinterpret_cast<uint64_t>(regs.data()), 0), 0);
        for (int i = 0; i < kCores; ++i) {
            auto &handshake = runtime->get_workers()[i];
            expected_reports[i] = &handshake;
            handshake.physical_core_id = i;
            handshake.core_type = i < 2 ? CoreType::AIC : CoreType::AIV;
            handshake.aicore_done = 1;
        }
        SchedulerContextTestPeer::assign(*context);
    }
#ifdef PTO_ASYNC_WAIT_H
    void TearDown() override {
        on_retire_batch = nullptr;
        on_retire_poll = nullptr;
        on_retire_deadline = nullptr;
        on_after_retire_poll = nullptr;
        silent_core_id = -1;
        mock_enroll_closing = false;
        active_test_cores = kCores;
    }
#else
    void TearDown() override {
        exit_probe = nullptr;
        peer_dispatch_exits = {};
        SchedulerContextTestPeer::release_completed_queues(*context);
    }
#endif
    void handshake() {
        context->handshake_partition(runtime.get(), 0, 1);
        const bool failed = SchedulerContextTestPeer::handshake_failed(*context);
        EXPECT_EQ(context->post_handshake_init(runtime.get()), failed ? -1 : 0);
    }
    int32_t request_all() { return SchedulerContextTestPeer::request_all(*context, runtime.get()); }
    void emergency() { SchedulerContextTestPeer::emergency(*context, runtime.get()); }
    void expect_once(int unacknowledged_core = -1) {
        for (int i = 0; i < kCores; ++i) {
            EXPECT_EQ(retired[i].load(), 1) << "core " << i;
            EXPECT_EQ(
                runtime->get_teardown_gates()[i].post_close_release,
                ((silent_first_core && i == 0) || i == unacknowledged_core) ? 0U : AICORE_POST_CLOSE_RELEASE
            ) << "core "
              << i;
        }
    }
};

#ifndef PTO_ASYNC_WAIT_H
namespace {
void seed_two_slots(ChipReadyQueue &queue, ChipReadyQueueSlot (&slots)[2]) {
    queue.slots = slots;
    queue.capacity = 2;
    queue.mask = 1;
    queue.seed_slots();
}
}  // namespace

class HbgDispatchFailure : public SchedulerRetirement {
protected:
    NativeInvocationResultStorage storage{};
    SharedMemoryHeader header{};
    SchedulerState scheduler{};
    RuntimeContext rt{};
    ChipReadyQueueSlot ready_slots[NUM_RESOURCE_SHAPES][2]{}, sync_slots[NUM_RESOURCE_SHAPES][2]{};
    ChipReadyQueueSlot early_slots[NUM_RESOURCE_SHAPES][2]{}, early_sync_slots[2]{}, dummy_slots[2]{};

    void SetUp() override {
        SchedulerRetirement::SetUp();
        ASSERT_EQ(aicpu_begin_native_invocation(3, reinterpret_cast<uint64_t>(&storage)), 0);
        handshake();
        runtime->set_gm_sm_ptr(&header);
        scheduler.sm_header = &header;
        rt.scheduler = &scheduler;
        context->bind_runtime(&rt);
        seed_two_slots(scheduler.early_sync_start_queue, early_sync_slots);
        seed_two_slots(scheduler.dummy_ready_queue, dummy_slots);
        for (int shape = 0; shape < NUM_RESOURCE_SHAPES; ++shape) {
            seed_two_slots(scheduler.ready_queues[shape], ready_slots[shape]);
            seed_two_slots(scheduler.ready_sync_queues[shape], sync_slots[shape]);
            seed_two_slots(scheduler.early_dispatch_queues[shape], early_slots[shape]);
        }
    }

    void attach_tasks(int32_t count) {
        header.tasks.total_tasks = count;
        context->on_graph_attached(&rt, 0, header.tasks.total_tasks);
    }

    void expect_header_terminal(int32_t code) {
        executor->snapshot_run_terminal(runtime.get());
        executor->handoff_run_terminal();
        EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
        EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
        EXPECT_EQ(aicpu_finish_native_invocation(2, 0), -code);
        auto terminal = device_run_result_terminal(storage.result);
        EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
        EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
        EXPECT_EQ(terminal.code, -code);
    }
};

class HbgSlabFailure : public HbgDispatchFailure,
                       public testing::WithParamInterface<int32_t> {};

TEST_P(HbgSlabFailure, FailedFinPreservesReporterRetiresCoresAndReturnsNoCompletion) {
    attach_tasks(1);
    ChipTaskStorage task{};
    auto &slab = SchedulerContextTestPeer::finish_first_core(*context, 1, task.slot);
    const int32_t expected = GetParam();
    if (expected == SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED) {
        slab.count = MAX_COMPLETIONS_PER_TASK + 1;
    } else {
        slab.error_code = expected;
    }

    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 1), 0);
    EXPECT_EQ(header.sched_error_code.load(), expected);
    EXPECT_EQ(header.sched_error_thread.load(), 1);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 1);
    EXPECT_EQ(task.slot.completed_subtasks.load(), 0);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
    expect_header_terminal(expected);
}
INSTANTIATE_TEST_SUITE_P(
    DeferredSlab, HbgSlabFailure,
    testing::Values(
        SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW,
        SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED
    )
);

class HbgWakeStop : public HbgDispatchFailure,
                    public testing::WithParamInterface<bool> {};

TEST_P(HbgWakeStop, FailedFirstWaiterLeavesSecondWaiterUnrouted) {
    std::array<ChipTaskStorage, 3> tasks{};
    std::array<std::atomic<ChipTaskState>, 3> states{};
    header.tasks.task_storage = tasks.data();
    header.tasks.task_states = states.data();
    header.tasks.total_tasks = 3;
    scheduler.task_view.tasks = &header.tasks;
    GraphExecution graph{};
    int32_t offsets[] = {0, 0, 1, 2};
    graph.fanin_offsets = offsets;
    graph.graph_image_offset = GRAPH_IMAGE_OBJECT_ALIGN;
    graph.task_storage = tasks.data();
    graph.task_states = states.data();
    graph.task_count = 3;
    graph.remaining_tasks.store(3);
    graph_execution_set_phase(graph, GraphExecutionPhase::MATERIALIZED);
    for (int i = 0; i < 3; ++i) {
        header.tasks.reset_task_state(i);
        tasks[i].task.task_id = TaskId::make_global(i);
        tasks[i].slot.sub_task_local_id = i;
        tasks[i].slot.graph_context = GetParam() ? &graph : nullptr;
    }
    tasks[0].slot.wake_list_head.store(&tasks[1].slot);
    tasks[1].slot.next_in_wake_list = &tasks[2].slot;
    tasks[1].payload.fanin_count = tasks[2].payload.fanin_count = 1;
    tasks[1].slot.active_mask = LaneMask::aic();
    // The first waiter's AIC queue is full. The second waiter's DUMMY queue has room.
    auto &full = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    ASSERT_TRUE(full.push(&tasks[0].slot));
    ASSERT_TRUE(full.push(&tasks[0].slot));
    const auto outcome = scheduler.complete_task(tasks[0].slot, 1);
    EXPECT_EQ(outcome.error_code, SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(outcome.stream_tasks_completed, 0);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 1);
    EXPECT_EQ(scheduler.dummy_ready_queue.size(), 0u);
}
INSTANTIATE_TEST_SUITE_P(OrdinaryAndGraph, HbgWakeStop, testing::Bool());

TEST_F(HbgDispatchFailure, NormalFinWaitsForSpaceOnFullCompletionQueue) {
    attach_tasks(1);
    auto &queue = SchedulerContextTestPeer::completion_queue(*context, 0);
    ChipTaskStorage queued{}, next{};
    const std::atomic<bool> stopped{false};
    ASSERT_EQ(queue.cap, 256u);
    for (uint64_t i = 0; i < queue.cap; ++i)
        ASSERT_TRUE(queue.push(&queued.slot, stopped));
    auto producer = std::async(std::launch::async, [&] {
        return queue.push(&next.slot, stopped);
    });
    EXPECT_EQ(producer.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    EXPECT_EQ(queue.pop(), &queued.slot);
    EXPECT_TRUE(producer.get());
    for (uint64_t i = 1; i < queue.cap; ++i)
        EXPECT_EQ(queue.pop(), &queued.slot);
    EXPECT_EQ(queue.pop(), &next.slot);
}

TEST_F(HbgDispatchFailure, FullCompletionQueueReleasesOrdinaryFinProducerOnStop) {
    attach_tasks(2);
    ChipTaskStorage queued{}, blocked{};
    blocked.task.task_id = TaskId::make_global(0);
    blocked.slot.total_required_subtasks = 1;
    SchedulerContextTestPeer::finish_first_core(*context, 0, blocked.slot);
    auto &queue = SchedulerContextTestPeer::completion_queue(*context, 0);
    const std::atomic<bool> stopped{false};
    for (uint64_t i = 0; i < queue.cap; ++i)
        ASSERT_TRUE(queue.push(&queued.slot, stopped));
    auto producer = std::async(std::launch::async, [&] {
        return context->resolve_and_dispatch(runtime.get(), 0);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!blocked.slot.completed_subtasks.load() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_EQ(blocked.slot.completed_subtasks.load(), 1);
    SchedulerContextTestPeer::fail_requeue(*context, runtime.get());
    if (producer.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        ADD_FAILURE() << "ordinary FIN waited for a stopped completion consumer";
        queue.pop();  // Unblock a regressed producer so the suite can finish.
    }
    EXPECT_EQ(producer.get(), 0);
    EXPECT_EQ(queue.tail.load(), queue.cap);
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

class HbgMailboxStop : public HbgDispatchFailure,
                       public testing::WithParamInterface<uint32_t> {};

TEST_P(HbgMailboxStop, BlockedFinExitsWhenAnotherSchedulerStopsTheRun) {
    auto mailbox = std::make_unique<AICoreCompletionMailbox>();
    mailbox->init_empty();
    rt.aicore_mailbox = mailbox.get();
    attach_tasks(2);
    ChipTaskStorage blocked{}, failed{};
    blocked.task.task_id = TaskId::make_global(0);
    blocked.slot.total_required_subtasks = 1;
    auto &slab = SchedulerContextTestPeer::finish_first_core(*context, 0, blocked.slot);
    if (GetParam() == MSG_KIND_CONDITION) {
        slab.count = 1;  // The CONDITION cannot be published.
    } else {
        blocked.slot.mark_any_subtask_deferred();  // The last subtask must publish NORMAL_DONE.
    }
    SchedulerContextTestPeer::finish_first_core(*context, 1, failed.slot).error_code =
        SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;
    for (uint64_t i = 0; i < AICORE_COMPLETION_MAILBOX_CAPACITY; ++i)
        ASSERT_TRUE(mailbox->try_push_normal_done(blocked.task.task_id, 0));

    auto producer = std::async(std::launch::async, [&] {
        return context->resolve_and_dispatch(runtime.get(), 0);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (scheduler.async_wait_list.mpsc_skipped_count.load() == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_GT(scheduler.async_wait_list.mpsc_skipped_count.load(), 0u);
    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 1), 0);
    if (producer.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        ADD_FAILURE() << "FIN producer still waits on a stopped mailbox consumer";
        // Unblock the old producer so a regression fails instead of hanging the suite.
        AICoreCompletionMsgView msg{};
        mailbox->try_pop(msg);
        mailbox->try_pop(msg);
    }
    EXPECT_EQ(producer.get(), 0);
    EXPECT_EQ(mailbox->head.load(), AICORE_COMPLETION_MAILBOX_CAPACITY);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(header.sched_error_thread.load(), 1);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 1);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}
INSTANTIATE_TEST_SUITE_P(FullMailbox, HbgMailboxStop, testing::Values(MSG_KIND_CONDITION, MSG_KIND_TASK_NORMAL_DONE));

TEST_F(HbgDispatchFailure, GraphBodyReadyOverflowStopsBeforeDispatchingQueuedTask) {
    auto recorded_image = make_test_graph_image(42, 0, 1, TestRoot::ORDINARY, TestEdDefect::NONE, TestBoundary::NONE);
    TestGraphImageObject image(recorded_image);
    const auto view = image.view();
    runtime->publish_graph_section(
        GraphSectionSource::HostSnapshot, reinterpret_cast<uint64_t>(view.section), view.bytes
    );
    OuterHeap heap(recorded_image);
    ChipTaskStorage graph{};
    std::atomic<ChipTaskState> state{};
    attach_tasks(1);
    header.tasks.task_storage = &graph;
    header.tasks.task_states = &state;
    scheduler.task_view.tasks = &header.tasks;
    uint64_t boundary_scalar = 17;
    graph.payload.scalar_count = 1;
    graph.payload.bind_regions(nullptr, &boundary_scalar, nullptr);
    graph.slot.task_kind = TaskKind::GRAPH;
    graph.task.task_id = TaskId::make_global(0);
    graph.task.graph_image_offset = image.image_offset();
    graph.task.packed_buffer_base = heap.base();
    graph.task.packed_buffer_end = heap.end();
    header.tasks.reset_task_state(0);
    SchedulerContextTestPeer::enable_graphs(*context);
    context->intake_tasks(0);
    ASSERT_EQ(graph.slot.graph_context.load(), nullptr);
    ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);

    // A second ready task still has blocks to dispatch when the Graph root finds the AIC queue full.
    ChipTaskStorage waiting{};
    waiting.slot.active_mask = LaneMask::aic();
    waiting.slot.logical_block_num = 2;
    auto &queue = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    ChipTaskStorage other{};
    other.slot.active_mask = LaneMask::aic();
    ASSERT_TRUE(queue.push(&other.slot));
    ASSERT_TRUE(queue.push(&waiting.slot));
    // A consumer has claimed the first cell but has not freed it. Dispatch can still take the second.
    queue.dequeue_pos.store(1);
    EXPECT_GT(context->run_materialization_thread(runtime.get(), 1), 0);
    context->intake_tasks(0);
    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 1), 0);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 0);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 0);
    EXPECT_EQ(queue.dequeue_pos.load(), 1u);
    EXPECT_EQ(waiting.slot.next_block_idx.load(), 0);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(SchedulerRetirement, ClassifyPartitionReportsOrdinaryReadyQueueOverflowWithThreadIdentity) {
    SharedMemoryHeader header{};
    SchedulerState scheduler{};
    scheduler.sm_header = &header;
    RuntimeContext rt{};
    rt.scheduler = &scheduler;
    context->bind_runtime(&rt);
    context->on_graph_attached(&rt, 0, 3);
    std::array<ChipTaskStorage, 3> tasks{};
    std::array<std::atomic<ChipTaskState>, 3> states{};
    header.tasks.total_tasks = 3;
    header.tasks.task_storage = tasks.data();
    header.tasks.task_states = states.data();
    scheduler.task_view.tasks = &header.tasks;
    ChipReadyQueueSlot slots[2]{};
    auto &queue = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    seed_two_slots(queue, slots);
    for (int i = 0; i < 3; ++i) {
        tasks[i].slot.active_mask = {true, false, false};
        tasks[i].task.task_id = TaskId::make_global(i);
        header.tasks.reset_task_state(i);
        context->classify_task(i, i);
        if (i < 2) ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
    }
    EXPECT_EQ(queue.size(), 2u);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 2);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 2);
}

class HbgEarlySyncCancel : public HbgDispatchFailure,
                           public testing::WithParamInterface<bool> {};

TEST_P(HbgEarlySyncCancel, ReadyCohortReentersTheSyncQueueExactlyOnceOrReportsOverflow) {
    ChipTaskStorage task{}, first{}, second{};
    task.slot.active_mask = LaneMask::aic();
    task.slot.logical_block_num = 2;
    task.slot.ed_flags = ED_FLAG_CANDIDATE;
    task.slot.task_attrs.set_sync_start();
    task.task.task_id = TaskId::make_global(7);
    auto &ready = scheduler.ready_sync_queues[static_cast<int>(ResourceShape::AIC)];
    if (GetParam()) {
        ASSERT_TRUE(ready.push_sync_start(&first.slot, TaskId::make_global(1)));
        ASSERT_TRUE(ready.push_sync_start(&second.slot, TaskId::make_global(2)));
    }
    scheduler.enqueue_early_dispatch_candidate(task.slot);
    TaskId id;
    auto captured = scheduler.early_sync_start_queue.pop_sync_start(&id);
    ASSERT_EQ(captured.ptr(), &task.slot);
    ASSERT_TRUE(SchedulerState::try_claim_early_sync_drain(task.payload));
    ASSERT_TRUE(scheduler.push_ready_routed(&task.slot, 0));
    EXPECT_EQ(scheduler.cancel_early_sync_drain(task.slot, captured, id, 1), !GetParam());
    EXPECT_TRUE(scheduler.cancel_early_sync_drain(task.slot, captured, id, 1));
    EXPECT_EQ(ready.size(), GetParam() ? 2u : 1u);
    EXPECT_EQ(header.sched_error_code.load(), GetParam() ? SIMPLER_ERROR_READY_QUEUE_OVERFLOW : SIMPLER_ERROR_NONE);
    if (GetParam()) EXPECT_EQ(header.sched_error_thread.load(), 1);
    else EXPECT_EQ(ready.pop_sync_start(&id).ptr(), &task.slot);
}

INSTANTIATE_TEST_SUITE_P(ReadyQueueFull, HbgEarlySyncCancel, testing::Bool());

TEST_F(HbgDispatchFailure, FullDispatchRequeueElectsOneGlobalRetirementAndReleasesObserver) {
    attach_tasks(2);
    auto &queue = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    ChipTaskStorage first{}, second{};
    second.slot.active_mask = {true, false, false};
    second.slot.logical_block_num = 2;  // The reporter owns one AIC, so it must requeue the remaining block.
    ASSERT_TRUE(queue.push(&first.slot));
    ASSERT_TRUE(queue.push(&second.slot));
    // Pause a competing dequeue after it has claimed cell 0 and before it
    // releases the sequence. The reporter can pop cell 1, but cannot refill cell 0.
    queue.dequeue_pos.store(1);
    std::promise<void> observer_left;
    peer_dispatch_exits = observer_left.get_future().share();
    std::thread observer([&] {
        while (!context->is_completed())
            std::this_thread::yield();
        EXPECT_EQ(context->run_resolution_thread(runtime.get(), 2), 0);
        observer_left.set_value();
    });
    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 0), 0);
    observer.join();
    EXPECT_EQ(second.slot.next_block_idx.load(), 1);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 0);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u);
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(HbgDispatchFailure, RetirementWaitsForBothWritersOfAnUpperMaskCore) {
    auto &publications = scheduler.register_publications;
    const int core = 70;
    RegisterPublications::CoreMask upper{0, 1ULL << (core - 64)};
    RegisterPublications::CoreMask peer{1, 0};
    // Keep both logical writers inside publication while the retiree closes
    // their shared target. Completing either one alone cannot permit EXIT.
    EXPECT_TRUE(publications.publish(0, upper, [&] {
        EXPECT_TRUE(publications.publish(1, upper, [&] {
            EXPECT_TRUE(publications.close_and_check_writers(upper));
            EXPECT_FALSE(publications.idle(core));
        }));
        EXPECT_FALSE(publications.idle(core));
        EXPECT_FALSE(publications.publish(2, upper, [] {
            ADD_FAILURE() << "write to retiring core";
        }));
        EXPECT_TRUE(publications.publish(2, peer, [] {}));
    }));
    EXPECT_TRUE(publications.idle(core));
}

TEST_F(HbgDispatchFailure, PreparedTokenAndDoorbellCannotOverwriteExit) {
    attach_tasks(2);
    ExitProbe probe;
    exit_probe = &probe;
    auto first_sweep = probe.first_sweep.get_future();
    auto handle = SchedulerContextTestPeer::prepared_token(probe.data_main);
    auto shutdown = std::async(std::launch::async, [&] {
        SchedulerContextTestPeer::fail_requeue(*context, runtime.get());
    });
    ASSERT_EQ(first_sweep.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    SchedulerContextTestPeer::publish_prepared(*context, handle);
    scheduler.early_dispatch_doorbell_table[1] = {2, 19};
    scheduler.ring_staged_doorbells({1ULL << 1}, 2);
    EXPECT_EQ(probe.data_main, AICORE_EXIT_SIGNAL);
    probe.resume_ack.set_value();
    shutdown.get();
    ASSERT_TRUE(probe.ack);
    ASSERT_EQ(runtime->get_teardown_gates()[1].post_close_release, AICORE_POST_CLOSE_RELEASE);
    SchedulerContextTestPeer::publish_prepared(*context, handle);
    EXPECT_FALSE(scheduler.ring_staged_doorbells({1ULL << 1}, 2));
    EXPECT_EQ(probe.data_main, AICORE_EXIT_SIGNAL);
    EXPECT_EQ(context->retirement_error(), 0);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(HbgDispatchFailure, RetirementFinishesWhileDoorbellWriterIsPaused) {
    attach_tasks(2);
    ExitProbe probe;
    exit_probe = &probe;
    probe.pause_doorbell = true;
    scheduler.early_dispatch_doorbell_table[1] = {2, 19};
    auto writer = std::async(std::launch::async, [&] {
        scheduler.ring_staged_doorbells({1ULL << 1}, 2);
    });
    ASSERT_EQ(probe.doorbell_entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    auto shutdown = std::async(std::launch::async, [&] {
        SchedulerContextTestPeer::fail_requeue(*context, runtime.get());
    });
    EXPECT_EQ(probe.first_sweep.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_EQ(deadlines.load(), 1);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(retired[i].load(), i == 1 ? 0 : 1);
    probe.resume_ack.set_value();
    // Five peers can release while the sixth writer is still parked.
    EXPECT_EQ(shutdown.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    probe.resume_doorbell.set_value();
    writer.get();
    shutdown.get();
    EXPECT_FALSE(probe.ack);
    EXPECT_EQ(context->retirement_error(), -1);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, i == 1 ? 0U : AICORE_POST_CLOSE_RELEASE);
        EXPECT_EQ(runtime->get_workers()[i].aicore_done != 0, i == 1);
    }
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(HbgDispatchFailure, LastArrivalRetainsMissingAckAlongsideQueueFailure) {
    attach_tasks(2);
    ExitProbe probe;
    exit_probe = &probe;
    silent_first_core = true;
    auto first_sweep = probe.first_sweep.get_future();
    auto arrive = [&] {
        executor->completion_gate_.arrive_and_finalize_if_last(2, [&] {
            executor->snapshot_run_terminal(runtime.get());
        });
    };
    auto reporter = std::async(std::launch::async, [&] {
        SchedulerContextTestPeer::fail_requeue(*context, runtime.get());
        arrive();
    });
    ASSERT_EQ(first_sweep.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    arrive();
    probe.resume_ack.set_value();
    reporter.get();
    executor->handoff_run_terminal();
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(2, 0), -SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    const auto terminal = device_run_result_terminal(storage.result);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    ASSERT_EQ(storage.result.payload_bytes, sizeof(int32_t));
    int32_t retirement_rc = 0;
    std::memcpy(&retirement_rc, storage.result.payload, sizeof(retirement_rc));
    EXPECT_EQ(retirement_rc, -1);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
}

TEST_F(SchedulerRetirement, DeferredHandshakeRetirementFailureSurvivesSuccessfulPeerShutdown) {
    // Request retirement before any core is READY. The handshake publisher
    // owns the eventual return code, and the peer's shutdown claims no core.
    silent_first_core = true;
    EXPECT_EQ(request_all(), 0);
    handshake();
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->retirement_error(), -1);
    executor->snapshot_run_terminal(runtime.get());
    EXPECT_TRUE(executor->terminal_.has_failure());
    EXPECT_EQ(executor->terminal_.source(), DeviceRunCodeSource::ShutdownRc);
    ASSERT_EQ(initialize(*context, runtime.get(), reinterpret_cast<uint64_t>(regs.data()), 0), 0);
    EXPECT_EQ(context->retirement_error(), 0);
}

TEST_F(SchedulerRetirement, GraphShellFailureStopsSchedulersAndPublishesHeaderError) {
    NativeInvocationResultStorage storage{};
    ASSERT_EQ(aicpu_begin_native_invocation(3, reinterpret_cast<uint64_t>(&storage)), 0);
    ASSERT_EQ(initialize(*context, runtime.get(), reinterpret_cast<uint64_t>(regs.data()), 0), 0);
    SchedulerContextTestPeer::assign(*context);
    handshake();

    SharedMemoryHeader header{};
    runtime->set_gm_sm_ptr(&header);
    SchedulerState scheduler{};
    scheduler.sm_header = &header;
    RuntimeContext rt_context{};
    rt_context.scheduler = &scheduler;
    context->bind_runtime(&rt_context);
    context->on_graph_attached(&rt_context, 0, 3);
    // Each graph has independent execution storage; M rejects the first shell.
    auto recorded_image = make_test_graph_image(42, 0, 0, TestRoot::ORDINARY, TestEdDefect::NONE, TestBoundary::NONE);
    TestGraphImageObject image(recorded_image);
    std::array<OuterHeap, 3> heaps{OuterHeap(recorded_image), OuterHeap(recorded_image), OuterHeap(recorded_image)};
    std::array<ChipTaskStorage, 3> graphs{};
    std::array<std::atomic<ChipTaskState>, 3> states{};
    header.tasks.total_tasks = 3;
    header.tasks.task_storage = graphs.data();
    header.tasks.task_states = states.data();
    scheduler.task_view.tasks = &header.tasks;
    SchedulerContextTestPeer::enable_graphs(*context);
    for (int i = 0; i < 3; ++i) {
        auto &graph = graphs[i];
        graph.slot.task_kind = TaskKind::GRAPH;
        graph.task.task_id = TaskId::make_global(i);
        graph.task.graph_image_offset = image.image_offset();
        graph.task.packed_buffer_base = heaps[i].base();
        graph.task.packed_buffer_end = heaps[i].end();
        header.tasks.reset_task_state(i);
        context->classify_task(i, i);
        ASSERT_EQ(graph.slot.graph_context.load(), nullptr);
        ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
    }
    // M rejects a malformed first shell; peers see its terminal header error.
    graphs[0].task.packed_buffer_base = nullptr;
    EXPECT_LT(context->run_materialization_thread(runtime.get(), 2), 0);
    ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    ASSERT_TRUE(context->is_completed());
    ASSERT_EQ(batches.load(), 1);

    // Release both dispatchers and the resolution thread on the same fatal header.
    std::array<int32_t, 3> counts{};
    std::atomic<int> arrived{0};
    std::atomic<int> returned{0};
    // Keep the EXIT owner inside the platform call until its two peers have left
    // their scheduler loops. A serialized second shutdown cannot pass this gate.
    std::promise<void> two_peers_returned;
    peer_dispatch_exits = two_peers_returned.get_future().share();
    std::array<std::thread, 3> workers;
    for (int i = 0; i < 3; ++i) {
        workers[i] = std::thread([&, i] {
            ++arrived;
            while (arrived.load() != 3)
                std::this_thread::yield();
            counts[i] = i == 2 ? context->run_resolution_thread(runtime.get(), i) :
                                 context->resolve_and_dispatch(runtime.get(), i);
            if (++returned == 2) two_peers_returned.set_value();
        });
    }
    for (auto &worker : workers)
        worker.join();
    EXPECT_TRUE(context->is_completed());
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(header.sched_error_thread.load(), 2);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 2);
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    expect_once();

    // A thread can return a successful completion count even though the run failed.
    for (int32_t count : counts)
        EXPECT_EQ(count, 0);
    executor->snapshot_run_terminal(runtime.get());
    executor->handoff_run_terminal();
    EXPECT_EQ(aicpu_finish_native_invocation(0, counts[0]), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, counts[1]), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(2, counts[2]), -SIMPLER_ERROR_INVALID_ARGS);
    auto terminal = device_run_result_terminal(storage.result);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_INVALID_ARGS);
}
#endif

TEST_F(SchedulerRetirement, RequestBeforeHandshakeIsServicedByPublisher) {
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    handshake();
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, RequestAfterHandshakeUsesOneBatchAndDeadline) {
    handshake();
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
}

TEST_F(SchedulerRetirement, RequestAfterHandshakeWaitsForInitialization) {
    SchedulerContextTestPeer::clear_ownership(*context);
    context->handshake_partition(runtime.get(), 0, 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(opened[i].load(), 1);
        EXPECT_EQ(retired[i].load(), 0);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    }
    EXPECT_EQ(context->post_handshake_init(runtime.get()), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, OwnedHandshakeWaitsForAssignment) {
    SchedulerContextTestPeer::clear_ownership(*context);
    if (!handshake_owned_only(*context, runtime.get(), 0, 0)) {
        GTEST_SKIP() << "HBG has only the partition handshake";
    }
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    ASSERT_TRUE(assign_owned(*context, runtime.get(), 0, 0));
    const std::array<int, 3> owned = {0, 2, 3};
    for (int core : owned)
        EXPECT_EQ(retired[core].load(), 1);
    EXPECT_EQ(retired[1].load(), 0);
    EXPECT_EQ(retired[4].load(), 0);
    EXPECT_EQ(retired[5].load(), 0);
    EXPECT_EQ(batches.load(), 1);
    ASSERT_TRUE(handshake_owned(*context, runtime.get(), 1, 0));
    expect_once();
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, AssignmentFailurePublishesOpenedWindows) {
    SchedulerContextTestPeer::clear_ownership(*context);
    context->handshake_partition(runtime.get(), 0, 1);
    SchedulerContextTestPeer::force_assignment_failure(*context);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(context->post_handshake_init(runtime.get()), -1);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, EmergencyBeforeHandshakeIsServicedByPublisher) {
    emergency();
    EXPECT_EQ(batches.load(), 0);
    handshake();
    expect_once();
    emergency();
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, RequestWhileWindowsOpenBeforeStatePublicationIsRetained) {
    pause_open = true;
    std::thread publisher([&] {
        handshake();
    });
    bool reached;
    {
        std::unique_lock<std::mutex> lock(init_mutex);
        reached = init_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return open_paused;
        });
    }
    EXPECT_TRUE(reached);
    if (reached) {
        EXPECT_EQ(request_all(), 0);
        EXPECT_EQ(batches.load(), 0);
    }
    {
        std::scoped_lock lock(init_mutex);
        resume_open = true;
    }
    init_cv.notify_all();
    publisher.join();
    expect_once();
}

TEST_F(SchedulerRetirement, OwnedClusterPublishersServiceEarlyRequest) {
    EXPECT_EQ(request_all(), 0);
    if (!handshake_owned(*context, runtime.get(), 0, 0)) {
        GTEST_SKIP() << "HBG has only the partition handshake";
    }
    ASSERT_TRUE(handshake_owned(*context, runtime.get(), 1, 0));
    expect_once();
    EXPECT_EQ(batches.load(), 2);
    EXPECT_EQ(deadlines.load(), 2);
}

TEST_F(SchedulerRetirement, OverlappingSetsAndDuplicateIdsRetireOnlyOnce) {
    handshake();
    const int32_t subset[] = {-1, 0, 3, 0, kCores};
    EXPECT_EQ(SchedulerContextTestPeer::request(*context, runtime.get(), subset, 5), 0);
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 2);
}

TEST_F(SchedulerRetirement, NormalAndEmergencyRetireReadyCoresOnce) {
    handshake();
    std::thread normal([&] {
        context->shutdown(0, runtime.get());
    });
    std::thread fatal([&] {
        emergency();
    });
    context->shutdown(1, runtime.get());
    normal.join();
    fatal.join();
    expect_once();
}

TEST_F(SchedulerRetirement, PublicationAndEmergencyCanRace) {
    std::thread publisher([&] {
        handshake();
    });
    std::thread fatal([&] {
        emergency();
    });
    publisher.join();
    fatal.join();
    expect_once();
}

TEST_F(SchedulerRetirement, PartialTimeoutDoesNotReleaseSilentCoreOrRetryClaim) {
    handshake();
    silent_first_core = true;
    EXPECT_EQ(request_all(), -1);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, EarlyRequestPreservesPartialTimeout) {
    silent_first_core = true;
    EXPECT_EQ(request_all(), 0);
    handshake();
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

#ifdef PTO_ASYNC_WAIT_H
TEST_F(SchedulerRetirement, ShutdownPreservesEmergencyRetirementFailure) {
    handshake();
    silent_first_core = true;
    emergency();
    EXPECT_EQ(context->shutdown(0, runtime.get()), -1);
    EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, ShutdownPreservesPublisherRetirementFailure) {
    silent_first_core = true;
    EXPECT_EQ(request_all(), 0);
    handshake();
    EXPECT_EQ(context->shutdown(0, runtime.get()), -1);
    EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, NewRunClearsRetirementFailure) {
    handshake();
    silent_first_core = true;
    emergency();
    EXPECT_EQ(context->retirement_error(), -1);
    ASSERT_EQ(initialize(*context, runtime.get(), reinterpret_cast<uint64_t>(regs.data()), 0), 0);
    EXPECT_EQ(context->retirement_error(), 0);
}

TEST_F(SchedulerRetirement, CancelledDrainCoversAllOwnersWithoutCompletingTasks) {
    handshake();
    ASSERT_EQ(request_all(), 0);
    auto rt = std::make_unique<RuntimeContext>();
    auto mailbox = std::make_unique<AICoreCompletionMailbox>();
    rt->aicore_mailbox = mailbox.get();
    SchedulerContextTestPeer::bind_async(*context, *rt);
    const TaskId task = TaskId::make(0, 19);
    uint32_t counter = 3;
    uint64_t sdma_record = 9;
    auto &waits = rt->scheduler.async_wait_list;
    waits.count.store(1);
    waits.entries[0].task_token = task;
    waits.entries[0].normal_done = true;
    // Any accidental success callback would dereference this invalid slot.
    waits.entries[0].slot_state = reinterpret_cast<ChipTaskSlotState *>(1);
    int32_t error = 0;
    ASSERT_TRUE(waits.append_condition_locked(
        waits.entries[0], reinterpret_cast<uint64_t>(&counter), 0, 3, ASYNC_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, error
    ));
    ASSERT_TRUE(mailbox->try_push_condition(
        task, reinterpret_cast<uint64_t>(&sdma_record), 9, 0, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_SDMA_EVENT_RECORD
    ));
    ASSERT_TRUE(mailbox->try_push_normal_done(task, 1));
    auto &slab = SchedulerContextTestPeer::slab(*context, task);
    slab.count = 1;
    slab.entries[0] = {reinterpret_cast<uint64_t>(&counter), 0, 3, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0};
    KernelErrorCleanup result{};
    context->drain_cancelled_run(UINT64_MAX, result);
    EXPECT_EQ(result.complete, 1u);
    EXPECT_EQ(result.released_cores, kCores);
    EXPECT_EQ(result.drained_conditions, 3u);
    EXPECT_TRUE(waits.entries[0].conditions[0].retired);
    EXPECT_EQ(waits.count.load(), 1);
    EXPECT_EQ(sdma_record, 9u);
}

TEST_F(SchedulerRetirement, CancelledDrainRejectsPendingSlabAndPreservesIdentity) {
    handshake();
    ASSERT_EQ(request_all(), 0);
    auto rt = std::make_unique<RuntimeContext>();
    SchedulerContextTestPeer::bind_async(*context, *rt);
    const TaskId task = TaskId::make(1, 20);
    uint32_t counter = 0;
    auto &slab = SchedulerContextTestPeer::slab(*context, task);
    slab.count = 1;
    slab.entries[0] = {reinterpret_cast<uint64_t>(&counter), 0, 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0};
    KernelErrorCleanup result{};
    context->drain_cancelled_run(0, result);
    EXPECT_EQ(result.complete, 0u);
    EXPECT_EQ(result.async_error, SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(result.source, 4u);
    EXPECT_EQ(result.task_token, TaskId::to_uint64(task));
    EXPECT_EQ(slab.count, 1u);
    counter = 1;
    context->drain_cancelled_run(UINT64_MAX, result);
    EXPECT_EQ(result.complete, 1u);
}

TEST_F(SchedulerRetirement, CancelledDrainRequiresEveryCoreRelease) {
    handshake();
    silent_first_core = true;
    emergency();
    KernelErrorCleanup result{};
    context->drain_cancelled_run(UINT64_MAX, result);
    EXPECT_EQ(result.complete, 0u);
    EXPECT_EQ(result.core_error, -1);
    EXPECT_EQ(result.source, 1u);
    EXPECT_EQ(result.core, 0);
    EXPECT_EQ(result.released_cores, kCores - 1);
}

class RetirementReportBatch : public SchedulerRetirement {
protected:
    std::array<int, kCores> invalidated{};
    std::array<int, kCores> invalidated_gates{};
    std::vector<const void *> invalidated_order;
    int invalidations = 0;
    int flushes = 0;

    std::vector<const void *> expected_pair_order(const std::vector<int> &core_indices) const {
        std::vector<const void *> expected;
        for (int idx : core_indices) {
            expected.push_back(expected_reports[idx]);
            expected.push_back(&runtime->get_teardown_gates()[idx]);
        }
        return expected;
    }

    void observe_maintenance() {
        on_report_flush = [this](const void *const *, size_t, size_t) {
            ++flushes;
        };
        on_report_invalidate = [this](const void *const *lines, size_t count, size_t bytes_per_range) {
            ++invalidations;
            EXPECT_EQ(bytes_per_range, sizeof(Handshake));
            const auto *gates = runtime->get_teardown_gates();
            for (size_t i = 0; i < count; ++i) {
                invalidated_order.push_back(lines[i]);
                const auto report_it = std::find(expected_reports.begin(), expected_reports.end(), lines[i]);
                if (report_it != expected_reports.end()) {
                    const int idx = static_cast<int>(report_it - expected_reports.begin());
                    EXPECT_EQ((*report_it)->aicore_done, 0u);
                    EXPECT_EQ((*report_it)->aicpu_ready, 0u);
                    ++invalidated[idx];
                    continue;
                }
                if (lines[i] >= gates && lines[i] < gates + kCores) {
                    const int idx = static_cast<int>(static_cast<const AicoreTeardownControl *>(lines[i]) - gates);
                    if (lines[i] == &gates[idx]) {
                        ++invalidated_gates[idx];
                        continue;
                    }
                }
                ADD_FAILURE() << "Unexpected retirement maintenance line";
            }
            KernelErrorCleanup result{};
            context->drain_cancelled_run(UINT64_MAX, result);
            EXPECT_EQ(result.released_cores, 0);
        };
    }

    void TearDown() override {
        on_report_flush = nullptr;
        on_report_invalidate = nullptr;
        SchedulerRetirement::TearDown();
    }
};

TEST_F(RetirementReportBatch, InvalidatesOnlySuccessfulUniqueReportsBeforeRelease) {
    handshake();
    silent_first_core = true;
    observe_maintenance();

    const int32_t ids[] = {0, 1, 1, 4};
    EXPECT_EQ(SchedulerContextTestPeer::request(*context, runtime.get(), ids, 4), -1);
    EXPECT_EQ(invalidated, (std::array<int, kCores>{0, 1, 0, 0, 1, 0}));
    EXPECT_EQ(invalidated_gates, (std::array<int, kCores>{0, 1, 0, 0, 1, 0}));
    EXPECT_EQ(invalidated_order, expected_pair_order({1, 4}));
    EXPECT_EQ(invalidations, 1);
    EXPECT_EQ(flushes, 0);
    EXPECT_FALSE(context->active_workers_clean_invalidated());

    KernelErrorCleanup result{};
    context->drain_cancelled_run(UINT64_MAX, result);
    EXPECT_EQ(result.released_cores, 2);
    EXPECT_EQ(SchedulerContextTestPeer::request(*context, runtime.get(), ids, 4), 0);
    EXPECT_EQ(invalidations, 1);
    EXPECT_EQ(flushes, 0);
}

TEST_F(RetirementReportBatch, AllFailedReportsSkipWritebackAndRelease) {
    handshake();
    silent_first_core = true;
    observe_maintenance();

    const int32_t ids[] = {0};
    EXPECT_EQ(SchedulerContextTestPeer::request(*context, runtime.get(), ids, 1), -1);
    EXPECT_EQ(invalidations, 0);
    EXPECT_EQ(flushes, 0);
    EXPECT_FALSE(context->active_workers_clean_invalidated());
    KernelErrorCleanup result{};
    context->drain_cancelled_run(UINT64_MAX, result);
    EXPECT_EQ(result.released_cores, 0);
}

TEST_F(RetirementReportBatch, EmergencyRequestsDuringWritebackPreserveRelease) {
    handshake();
    std::promise<void> writeback_started;
    std::promise<void> finish_writeback;
    auto started = writeback_started.get_future();
    auto resume = finish_writeback.get_future();
    std::atomic<int> writebacks{0};
    on_report_flush = [&](const void *const *, size_t, size_t) {
        ++flushes;
    };
    on_report_invalidate = [&](const void *const *lines, size_t count, size_t bytes_per_range) {
        if (writebacks.fetch_add(1) != 0) return;
        EXPECT_EQ(count, static_cast<size_t>(kCores * 2));
        EXPECT_EQ(bytes_per_range, sizeof(Handshake));
        invalidated_order.assign(lines, lines + count);
        writeback_started.set_value();
        resume.wait();
    };

    auto claimant = std::async(std::launch::async, [&] {
        return request_all();
    });
    if (started.wait_for(std::chrono::seconds(3)) == std::future_status::ready) {
        // The fatal sweep adds REQUESTED again while the claimant owns the reports.
        emergency();
        KernelErrorCleanup result{};
        context->drain_cancelled_run(UINT64_MAX, result);
        EXPECT_EQ(result.released_cores, 0);
    } else {
        ADD_FAILURE() << "The claimant did not reach report writeback";
    }
    finish_writeback.set_value();
    EXPECT_EQ(claimant.get(), 0);
    EXPECT_FALSE(context->active_workers_clean_invalidated());
    EXPECT_EQ(invalidated_order, expected_pair_order({0, 1, 2, 3, 4, 5}));

    // A repeat request after publication must also preserve RELEASED.
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(writebacks.load(), 1);
    EXPECT_EQ(flushes, 0);
    EXPECT_EQ(batches.load(), 1);
    KernelErrorCleanup result{};
    context->drain_cancelled_run(UINT64_MAX, result);
    EXPECT_EQ(result.released_cores, kCores);
}
#endif

TEST_F(SchedulerRetirement, InvalidPhysicalCoreIsNotPublishedOrRetired) {
    runtime->get_workers()[0].physical_core_id = kCores;
    EXPECT_EQ(request_all(), 0);
    handshake();
    EXPECT_TRUE(SchedulerContextTestPeer::handshake_failed(*context));
    EXPECT_EQ(retired[0].load(), 0);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0U);
    for (int i = 1; i < kCores; ++i)
        EXPECT_EQ(retired[i].load(), 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(retired[0].load(), 0);
}

TEST_F(SchedulerRetirement, UnmappedWindowIsNotOpenedOrPublished) {
    regs[0] = 0;
    EXPECT_EQ(request_all(), 0);
    handshake();
    EXPECT_TRUE(SchedulerContextTestPeer::handshake_failed(*context));
    EXPECT_EQ(opened[0].load(), 0);
    EXPECT_EQ(retired[0].load(), 0);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0U);
    for (int i = 1; i < kCores; ++i)
        EXPECT_EQ(retired[i].load(), 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(retired[0].load(), 0);
}

TEST_F(SchedulerRetirement, OwnedClusterPublishersExcludeUnmappedWindow) {
    regs[0] = 0;
    EXPECT_EQ(request_all(), 0);
    if (!handshake_owned(*context, runtime.get(), 0, 0)) {
        GTEST_SKIP() << "HBG has only the partition handshake";
    }
    ASSERT_TRUE(handshake_owned(*context, runtime.get(), 1, 0));
    EXPECT_TRUE(SchedulerContextTestPeer::handshake_failed(*context));
    EXPECT_EQ(opened[0].load(), 0);
    EXPECT_EQ(retired[0].load(), 0);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0U);
    for (int i = 1; i < kCores; ++i)
        EXPECT_EQ(retired[i].load(), 1);
    EXPECT_EQ(batches.load(), 2);
    EXPECT_EQ(request_all(), 0);
}

TEST_F(SchedulerRetirement, PublishedZeroAddressDoesNotRetireOrReleaseTarget) {
    handshake();
    // Fault injection after READY exercises the retirement boundary guard.
    SchedulerContextTestPeer::clear_register_address(*context, 3);
    silent_first_core = true;
    EXPECT_EQ(request_all(), -1);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(retired[i].load(), i == 3 ? 0 : 1);
        EXPECT_EQ(
            runtime->get_teardown_gates()[i].post_close_release, i == 0 || i == 3 ? 0U : AICORE_POST_CLOSE_RELEASE
        );
    }
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, EmptyValidatedBatchDoesNotAllocateDeadline) {
    handshake();
    for (int i = 0; i < kCores; ++i)
        SchedulerContextTestPeer::clear_register_address(*context, i);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(deadlines.load(), 0);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(retired[i].load(), 0);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    }
}

TEST_F(SchedulerRetirement, NewGenerationClearsPendingRequestsAndReturnGates) {
    EXPECT_EQ(request_all(), 0);
    for (int i = 0; i < kCores; ++i)
        runtime->get_teardown_gates()[i].post_close_release = AICORE_POST_CLOSE_RELEASE;
    ASSERT_EQ(initialize(*context, runtime.get(), reinterpret_cast<uint64_t>(regs.data()), 0), 0);
    handshake();
    EXPECT_EQ(batches.load(), 0);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, InitializationClearsRequestAndReleaseForEveryCore) {
    for (int i = 0; i < kCores; ++i) {
        auto &control = runtime->get_teardown_gates()[i];
        control.post_close_release = AICORE_POST_CLOSE_RELEASE;
        control.exit_request = 9;
    }
    ASSERT_EQ(initialize(*context, runtime.get(), reinterpret_cast<uint64_t>(regs.data()), 0), 0);
    for (int i = 0; i < kCores; ++i) {
        const auto &control = runtime->get_teardown_gates()[i];
        EXPECT_EQ(control.post_close_release, 0u);
        EXPECT_EQ(control.exit_request, 0u);
    }
}

TEST_F(SchedulerRetirement, OnlyReportedWorkersCanBeClaimed) {
    ASSERT_EQ(initialize(*context, runtime.get(), reinterpret_cast<uint64_t>(regs.data()), 0), 0);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(runtime->get_teardown_gates()[i].exit_request, 0U);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
    }
    SchedulerContextTestPeer::assign(*context);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    handshake();
    expect_once();
    EXPECT_EQ(batches.load(), 1);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(runtime->get_workers()[i].aicore_done, 0U);
    }
}
TEST_F(SchedulerRetirement, RetiresAfterOwnershipPublication) {
    handshake();
    EXPECT_EQ(request_all(), 0);
    expect_once();
    EXPECT_EQ(batches.load(), 1);
}

TEST_F(SchedulerRetirement, ReportsAreInvalidatedOnlyAfterTheirOwnExitAcknowledgement) {
    handshake();
    for (int i = 0; i < kCores; ++i) {
        runtime->get_workers()[i].aicpu_ready = 2;
    }
    silent_first_core = true;
    EXPECT_NE(request_all(), 0);
    for (int i = 0; i < kCores; ++i) {
        const auto &report = runtime->get_workers()[i];
        EXPECT_EQ(report.aicore_done, i == 0 ? 1u : 0u);
        EXPECT_EQ(report.aicpu_ready, i == 0 ? 2u : 0u);
        EXPECT_EQ(aicore_report_accepted(&report), i == 0);
    }
    const int previous_batches = batches.load();
    emergency();
    EXPECT_EQ(batches.load(), previous_batches);
    EXPECT_EQ(runtime->get_workers()[0].aicore_done, 1u);
}

TEST_F(SchedulerRetirement, MissingReportDoesNotTurnAcceptedRetirementIntoExitProof) {
    EXPECT_EXIT(
        {
            SchedulerContextTestPeer::clear_ownership(*context);
            runtime->get_workers()[kCores - 1].aicore_done = 0;
            context->handshake_partition(runtime.get(), 0, 2);
            for (int i = 0; i < kCores / 2; ++i)
                if (opened[i].load() != 1) std::_Exit(1);

            std::atomic<bool> entered{false};
            std::atomic<bool> returned{false};
            std::thread missing_report([&] {
                entered.store(true, std::memory_order_release);
                context->handshake_partition(runtime.get(), 1, 2);
                returned.store(true, std::memory_order_release);
            });
            const auto startup_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!entered.load(std::memory_order_acquire)) {
                if (std::chrono::steady_clock::now() >= startup_deadline) std::_Exit(2);
            }
            if (request_all() != 0) std::_Exit(3);
            const auto observation_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            while (std::chrono::steady_clock::now() < observation_deadline) {
                if (returned.load(std::memory_order_acquire)) std::_Exit(4);
            }
            // READY is published only after the handshake join. An accepted
            // request is still pending, even for the already-open first slice.
            if (batches.load() != 0 || deadlines.load() != 0) std::_Exit(5);
            for (int i = 0; i < kCores; ++i) {
                if (retired[i].load() != 0 || runtime->get_teardown_gates()[i].post_close_release != 0) std::_Exit(6);
            }
            if (opened[kCores - 1].load() != 0) std::_Exit(7);
            // Only the fixture process ends here; no physical-exit fact is minted.
            std::_Exit(0);
        },
        testing::ExitedWithCode(0), ""
    );
}

#ifdef PTO_ASYNC_WAIT_H
TEST_F(SchedulerRetirement, EarlyRequestDuringOwnedHandshakeIsNotClobberedByCoreExecStateInit) {
    SchedulerContextTestPeer::clear_ownership(*context);
    pause_open = true;
    std::thread publisher([&] {
        ASSERT_TRUE(handshake_owned_only(*context, runtime.get(), 0, 0));
        ASSERT_TRUE(handshake_owned_only(*context, runtime.get(), 1, 0));
    });
    struct PublisherGuard {
        std::thread *t;
        ~PublisherGuard() {
            {
                std::scoped_lock lock(init_mutex);
                pause_open = false;
                resume_open = true;
            }
            init_cv.notify_all();
            if (t && t->joinable()) t->join();
        }
    } publisher_guard{&publisher};
    bool reached = false;
    {
        std::unique_lock<std::mutex> lock(init_mutex);
        reached = init_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return open_paused;
        });
    }
    ASSERT_TRUE(reached);
    EXPECT_EQ(request_all(), 0);
    {
        std::scoped_lock lock(init_mutex);
        resume_open = true;
    }
    init_cv.notify_all();
    publisher.join();

    ASSERT_TRUE(assign_owned(*context, runtime.get(), 0, 0));
    ASSERT_TRUE(assign_owned(*context, runtime.get(), 1, 0));
    expect_once();
    EXPECT_TRUE(context->active_workers_clean_invalidated());
}

class CoopRetirement72 : public testing::Test {
protected:
    static constexpr int kTotalCores = 72;
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
    std::unique_ptr<Runtime> runtime = std::make_unique<Runtime>();
    std::array<uint64_t, kTotalCores> regs{};

    void SetUp() override {
        active_test_cores = kTotalCores;
        batches = 0;
        deadlines = 0;
        pause_open = false;
        open_paused = false;
        resume_open = false;
        silent_first_core = false;
        silent_core_id = -1;
        on_report_invalidate = nullptr;
        on_retire_batch = nullptr;
        on_retire_poll = nullptr;
        on_retire_deadline = nullptr;
        on_after_retire_poll = nullptr;
        mock_enroll_closing = false;
        for (int i = 0; i < PLATFORM_MAX_CORES; ++i) {
            opened[i] = 0;
            retired[i] = 0;
            conditions[i] = 0;
            expected_reports[i] = nullptr;
        }
        setup_run(/*aicpu_threads=*/4, /*sched_threads=*/3, /*worker_count=*/kTotalCores, /*serial_orch=*/false);
    }

    void TearDown() override {
        on_report_invalidate = nullptr;
        on_retire_batch = nullptr;
        on_retire_poll = nullptr;
        on_retire_deadline = nullptr;
        on_after_retire_poll = nullptr;
        mock_enroll_closing = false;
        silent_core_id = -1;
        active_test_cores = kCores;
    }

    void setup_run(
        int32_t aicpu_threads, int32_t sched_threads, int32_t worker_count, bool serial_orch,
        bool clean_dispatch = true, bool runtime_bound = true
    ) {
        active_test_cores = worker_count;
        for (int i = 0; i < worker_count; ++i) {
            regs[i] = i + 1;
            opened[i] = 0;
            retired[i] = 0;
        }
        runtime->set_worker_count(worker_count);
        runtime->dev.serial_orch_sched = serial_orch;
        ASSERT_EQ(
            context->pre_handshake_init(
                runtime.get(), aicpu_threads, sched_threads, reinterpret_cast<uint64_t>(regs.data())
            ),
            0
        );
        SchedulerContextTestPeer::set_clean_dispatch_completed(*context, clean_dispatch);
        SchedulerContextTestPeer::set_runtime_bound(*context, runtime_bound);
        const int32_t aic_n = worker_count / 3;
        for (int i = 0; i < worker_count; ++i) {
            auto &handshake = runtime->get_workers()[i];
            expected_reports[i] = &handshake;
            handshake.physical_core_id = i;
            handshake.core_type = i < aic_n ? CoreType::AIC : CoreType::AIV;
            handshake.aicore_done = 1;
        }
    }

    void handshake_schedulers(int sched_threads) {
        for (int s = 0; s < sched_threads; ++s) {
            SchedulerContextTestPeer::handshake_owned_clusters_call(*context, runtime.get(), s, sched_threads);
            SchedulerContextTestPeer::assign_own_clusters_call(*context, runtime.get(), s);
        }
    }
};

TEST_F(CoopRetirement72, StreamsDonatedCoresAsEachSchedulerArrives) {
    handshake_schedulers(3);
    ASSERT_TRUE(SchedulerContextTestPeer::orch_retire_assist(*context));

    std::vector<int32_t> expected_s0_donated;
    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    ASSERT_EQ(SchedulerContextTestPeer::tracker_core_num(*context, 0), 24);
    for (int i = 18; i < 24; ++i)
        expected_s0_donated.push_back(s0_cores[i]);
    std::sort(expected_s0_donated.begin(), expected_s0_donated.end());

    std::mutex mu;
    std::condition_variable cv;
    std::atomic<std::thread::id> orch_tid{};
    std::vector<std::vector<int32_t>> orch_batches;
    std::vector<int32_t> sched0_cores;
    std::vector<bool> observed_wave_closes;
    bool s0_donated_done = false;

    on_retire_batch = [&](const AicoreExitTarget *targets, size_t count, const bool *, bool wave_close) {
        std::vector<int32_t> batch;
        batch.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            batch.push_back(static_cast<int32_t>(targets[i].reg_addr - 1));
        }
        std::lock_guard<std::mutex> lock(mu);
        observed_wave_closes.push_back(wave_close);
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            orch_batches.push_back(batch);
            std::vector<int32_t> sorted = batch;
            std::sort(sorted.begin(), sorted.end());
            if (sorted == expected_s0_donated) {
                s0_donated_done = true;
                cv.notify_all();
            }
        } else if (sched0_cores.empty()) {
            sched0_cores = batch;
        }
    };

    std::promise<void> orch_started;
    std::atomic<int32_t> rc3{-1};
    std::thread orch([&] {
        orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
        orch_started.set_value();
        rc3.store(context->shutdown(3, runtime.get()), std::memory_order_release);
    });
    struct OrchGuard {
        SchedulerContext *ctx;
        std::thread *t;
        ~OrchGuard() {
            if (t && t->joinable()) {
                SchedulerContextTestPeer::set_handshake_failed(*ctx, true);
                t->join();
            }
        }
    } orch_guard{context.get(), &orch};
    orch_started.get_future().wait();

    // Only scheduler 0 enters shutdown: thread 3 must adopt and retire its 6
    // donated cores immediately without waiting for schedulers 1 and 2.
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    {
        std::unique_lock<std::mutex> lock(mu);
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(3), [&] {
            return s0_donated_done;
        }));
        EXPECT_EQ(sched0_cores.size(), 18u);
        EXPECT_EQ(orch_batches.size(), 1u);
    }

    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    orch.join();
    EXPECT_EQ(rc3.load(std::memory_order_acquire), 0);

    ASSERT_FALSE(observed_wave_closes.empty());
    for (bool wc : observed_wave_closes) {
        EXPECT_TRUE(wc);
    }
    size_t orch_total = 0;
    for (const auto &b : orch_batches)
        orch_total += b.size();
    EXPECT_EQ(orch_total, 18u);
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, AICORE_POST_CLOSE_RELEASE) << "core " << i;
    }
    EXPECT_TRUE(context->active_workers_clean_invalidated());
}

TEST_F(CoopRetirement72, AbortOnFatalShutdownNoDeadlockAndNoOrphan) {
    handshake_schedulers(3);
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<std::thread::id> orch_tid{};
    bool s0_adopted = false;
    std::vector<bool> pre_abort_waves;
    std::vector<bool> post_abort_waves;
    bool in_post_abort = false;

    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
        std::lock_guard<std::mutex> lock(mu);
        if (in_post_abort) {
            post_abort_waves.push_back(wave_close);
        } else {
            pre_abort_waves.push_back(wave_close);
        }
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire) && count == 6) {
            s0_adopted = true;
            cv.notify_all();
        }
    };

    std::promise<void> orch_started;
    auto orch_future = std::async(std::launch::async, [&] {
        orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
        orch_started.set_value();
        return context->shutdown(3, runtime.get());
    });
    struct OrchFutureGuard {
        SchedulerContext *ctx;
        std::future<int32_t> *fut;
        ~OrchFutureGuard() {
            if (fut && fut->valid()) {
                SchedulerContextTestPeer::set_handshake_failed(*ctx, true);
                fut->wait();
            }
        }
    } orch_guard{context.get(), &orch_future};
    orch_started.get_future().wait();

    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    {
        std::unique_lock<std::mutex> lock(mu);
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(3), [&] {
            return s0_adopted;
        }));
        in_post_abort = true;
    }

    // Trigger emergency shutdown while schedulers 1 and 2 have not set ready bits.
    SchedulerContextTestPeer::emergency(*context, runtime.get());
    ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(orch_future.get(), 0);
    EXPECT_NE(
        SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0u
    );

    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    ASSERT_EQ(pre_abort_waves.size(), 2u);
    EXPECT_TRUE(pre_abort_waves[0]);
    EXPECT_TRUE(pre_abort_waves[1]);
    ASSERT_FALSE(post_abort_waves.empty());
    for (bool wc : post_abort_waves) {
        EXPECT_FALSE(wc);
    }
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
    }
}

TEST_F(CoopRetirement72, HandshakeFailedAndLateSchedulerKeepAllCoresCovered) {
    // Case A: orchestrator observes handshake_failed_, sets aborted bit, and
    // exits; late scheduler 0 sees aborted bit and retires all 24 of its cores.
    handshake_schedulers(3);
    SchedulerContextTestPeer::set_handshake_failed(*context, true);
    EXPECT_EQ(context->shutdown(3, runtime.get()), 0);
    EXPECT_NE(
        SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0u
    );

    std::vector<int32_t> late_batch;
    bool late_wave_close = true;
    on_retire_batch = [&](const AicoreExitTarget *targets, size_t count, const bool *, bool wave_close) {
        late_wave_close = wave_close;
        for (size_t i = 0; i < count; ++i)
            late_batch.push_back(static_cast<int32_t>(targets[i].reg_addr - 1));
    };
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(late_batch.size(), 24u);
    EXPECT_FALSE(late_wave_close);
    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    for (int i = 0; i < 24; ++i) {
        EXPECT_EQ(retired[s0_cores[i]].load(), 1);
    }

    // Case B: scheduler 0 sets its ready bit and retires 18 cores before
    // handshake_failed_ is observed; orchestrator adopts straggler bit 0.
    setup_run(4, 3, kTotalCores, false);
    handshake_schedulers(3);
    std::vector<int32_t> sched0_owned, orch_straggler;
    bool sched0_wave = false;
    bool straggler_wave = true;
    bool recording_orch = false;
    on_retire_batch = [&](const AicoreExitTarget *targets, size_t count, const bool *, bool wave_close) {
        auto &dst = recording_orch ? orch_straggler : sched0_owned;
        (recording_orch ? straggler_wave : sched0_wave) = wave_close;
        for (size_t i = 0; i < count; ++i)
            dst.push_back(static_cast<int32_t>(targets[i].reg_addr - 1));
    };
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(sched0_owned.size(), 18u);
    EXPECT_TRUE(sched0_wave);

    SchedulerContextTestPeer::set_handshake_failed(*context, true);
    recording_orch = true;
    EXPECT_EQ(context->shutdown(3, runtime.get()), 0);
    EXPECT_EQ(orch_straggler.size(), 6u);
    EXPECT_FALSE(straggler_wave);
    const int32_t *s0_cores_b = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    for (int i = 0; i < 24; ++i) {
        EXPECT_EQ(retired[s0_cores_b[i]].load(), 1);
    }

    // Case C: scheduler 0 arrives with neither fatal_shutdown_started_ nor
    // handshake_failed_ visible locally, yet observes kOrchAssistAbortedBit
    // returned from fetch_or and falls back to all 24 cores with wave_close == false.
    setup_run(4, 3, kTotalCores, false);
    handshake_schedulers(3);
    SchedulerContextTestPeer::set_aborted_bit(*context);
    std::vector<int32_t> abort_race_batch;
    bool abort_race_wave = true;
    on_retire_batch = [&](const AicoreExitTarget *targets, size_t count, const bool *, bool wave_close) {
        abort_race_wave = wave_close;
        for (size_t i = 0; i < count; ++i)
            abort_race_batch.push_back(static_cast<int32_t>(targets[i].reg_addr - 1));
    };
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(abort_race_batch.size(), 24u);
    EXPECT_FALSE(abort_race_wave);
    const int32_t *s0_cores_c = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    for (int i = 0; i < 24; ++i) {
        EXPECT_EQ(retired[s0_cores_c[i]].load(), 1);
    }
}

TEST_F(CoopRetirement72, HandleAssistAbortAdoptsStragglerBitAndSetsAbortedBit) {
    handshake_schedulers(3);
    std::vector<int32_t> straggler_cores;
    bool straggler_wave = true;
    on_retire_batch = [&](const AicoreExitTarget *targets, size_t count, const bool *, bool wave_close) {
        straggler_wave = wave_close;
        for (size_t i = 0; i < count; ++i)
            straggler_cores.push_back(static_cast<int32_t>(targets[i].reg_addr - 1));
    };

    // Scheduler 0 sets its ready bit after the assistant's empty-ready load and
    // before handle_assist_abort executes fetch_or(kOrchAssistAbortedBit).
    SchedulerContextTestPeer::set_sched_ready_bit(*context, 0);
    uint32_t adopted_mask = 0;
    int32_t rc = 0;
    SchedulerContextTestPeer::handle_assist_abort_call(*context, runtime.get(), adopted_mask, rc);
    EXPECT_EQ(rc, 0);
    EXPECT_NE(
        SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0U
    );
    EXPECT_EQ(adopted_mask, 1u);
    EXPECT_FALSE(straggler_wave);
    EXPECT_EQ(straggler_cores.size(), 6u);

    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    std::vector<int32_t> expected_s0_donated(s0_cores + 18, s0_cores + 24);
    std::sort(straggler_cores.begin(), straggler_cores.end());
    std::sort(expected_s0_donated.begin(), expected_s0_donated.end());
    EXPECT_EQ(straggler_cores, expected_s0_donated);
    for (int id : expected_s0_donated)
        EXPECT_EQ(retired[id].load(), 1);

    // Subsequent scheduler 1 arrival observes aborted bit and falls back to 24 cores.
    straggler_cores.clear();
    straggler_wave = true;
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_FALSE(straggler_wave);
    EXPECT_EQ(straggler_cores.size(), 24u);
}

TEST_F(CoopRetirement72, SchedErrorCompletedDisablesWaveCloseAndExitsAssistantWithoutDeadlock) {
    auto verify_error_precedence = [&](bool use_orch_error, int32_t err_code) {
        for (int i = 0; i < PLATFORM_MAX_CORES; ++i)
            retired[i] = 0;
        setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/true);
        handshake_schedulers(3);

        auto sched_state = std::make_unique<SchedulerState>();
        SharedMemoryHeader sm_header{};
        if (use_orch_error) {
            sm_header.orch_error_code.store(err_code, std::memory_order_release);
        } else {
            sm_header.sched_error_code.store(err_code, std::memory_order_release);
        }
        SchedulerContextTestPeer::bind_header(*context, *sched_state, sm_header);
        SchedulerContextTestPeer::set_completed(*context, true);

        std::mutex mu;
        std::vector<bool> observed_waves;
        on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool wave_close) {
            std::lock_guard<std::mutex> lock(mu);
            observed_waves.push_back(wave_close);
        };

        // Start ONLY the orchestrator assistant (withholding all 3 donors):
        // it must observe the error despite clean_dispatch_completed == true and
        // exit cleanly with kOrchAssistAbortedBit published.
        EXPECT_EQ(context->shutdown(3, runtime.get()), 0);
        EXPECT_NE(
            SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0U
        );

        // Late scheduler arrivals fall back to 24 cores each with wave_close == false.
        for (int t = 0; t < 3; ++t) {
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        }

        EXPECT_FALSE(observed_waves.empty());
        for (bool wc : observed_waves)
            EXPECT_FALSE(wc);
        for (int i = 0; i < kTotalCores; ++i)
            EXPECT_EQ(retired[i].load(), 1) << "core " << i;
        context->deinit();
    };

    verify_error_precedence(/*use_orch_error=*/false, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    verify_error_precedence(/*use_orch_error=*/true, SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT);
}

TEST_F(CoopRetirement72, PriorRetirementErrorAndPreAdmissionAbortDisableWaveClose) {
    // (a) Prior retirement_error_ forces subsequent batches to wave_close == false
    // and exits the assistant even when clean_dispatch_completed == true.
    setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/true);
    handshake_schedulers(3);
    silent_first_core = true;
    std::vector<bool> s0_waves;
    on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool wave_close) {
        s0_waves.push_back(wave_close);
    };
    EXPECT_EQ(context->shutdown(0, runtime.get()), -1);
    EXPECT_EQ(context->retirement_error(), -1);
    EXPECT_EQ(s0_waves.size(), 1u);
    EXPECT_TRUE(s0_waves[0]);

    silent_first_core = false;
    std::vector<bool> followup_waves;
    on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool wave_close) {
        followup_waves.push_back(wave_close);
    };
    EXPECT_EQ(context->shutdown(3, runtime.get()), -1);
    EXPECT_NE(
        SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0U
    );
    EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
    EXPECT_EQ(context->shutdown(2, runtime.get()), -1);
    EXPECT_EQ(followup_waves.size(), 3u);  // straggler s0 donated + s1(24) + s2(24)
    for (bool wc : followup_waves)
        EXPECT_FALSE(wc);
    context->deinit();

    // (b) Pre-admission abort revalidation in retire_claimed_cores() drops wave_close.
    setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/true);
    handshake_schedulers(3);
    SchedulerContextTestPeer::set_handshake_failed(*context, true);
    bool preadmission_wave = true;
    on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool wave_close) {
        preadmission_wave = wave_close;
    };
    const int32_t pair[2] = {0, 1};
    EXPECT_EQ(SchedulerContextTestPeer::retire_cores_wave(*context, runtime.get(), pair, 2), 0);
    EXPECT_FALSE(preadmission_wave);
    context->deinit();
}

TEST_F(CoopRetirement72, AbortDuringConcurrentCoopShutdownRetiresEveryCoreExactlyOnce) {
    for (int iter = 0; iter < 20; ++iter) {
        setup_run(4, 3, kTotalCores, false);
        handshake_schedulers(3);

        std::promise<void> first_batch_started;
        auto first_batch_future = first_batch_started.get_future();
        std::promise<void> emergency_finished;
        auto emergency_finished_future = emergency_finished.get_future().share();
        std::atomic<bool> emergency_signaled{false};
        on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool) {
            if (!emergency_signaled.exchange(true, std::memory_order_acq_rel)) {
                first_batch_started.set_value();
                EXPECT_EQ(emergency_finished_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
            }
        };

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> participants;
        participants.reserve(4);
        for (int t = 0; t < 4; ++t) {
            participants.emplace_back([&, t] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire))
                    std::this_thread::yield();
                EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
            });
        }
        std::thread aborter([&] {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire))
                std::this_thread::yield();
            EXPECT_EQ(first_batch_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
            SchedulerContextTestPeer::emergency(*context, runtime.get());
            emergency_finished.set_value();
        });

        while (ready.load(std::memory_order_acquire) < 5)
            std::this_thread::yield();
        go.store(true, std::memory_order_release);

        for (auto &th : participants)
            th.join();
        aborter.join();
        on_retire_batch = nullptr;

        for (int i = 0; i < kTotalCores; ++i) {
            EXPECT_EQ(retired[i].load(), 1) << "iter " << iter << " core " << i;
        }
        context->deinit();
    }
}

TEST_F(CoopRetirement72, DisabledForSerialSubChipAndNon4ThreadLayouts) {
    // 1. serial_orch_sched = true
    setup_run(4, 3, kTotalCores, true);
    EXPECT_FALSE(SchedulerContextTestPeer::orch_retire_assist(*context));
    EXPECT_EQ(context->shutdown(3, runtime.get()), 0);

    // 2. Sub-chip core count (36 cores < 72)
    setup_run(4, 3, 36, false);
    EXPECT_FALSE(SchedulerContextTestPeer::orch_retire_assist(*context));
    EXPECT_EQ(context->shutdown(3, runtime.get()), 0);

    // 3. Non-4-thread layout (aicpu_thread_num = 2, sched_thread_num = 1)
    setup_run(2, 1, 36, false);
    EXPECT_FALSE(SchedulerContextTestPeer::orch_retire_assist(*context));
    handshake_schedulers(1);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    for (int i = 0; i < 36; ++i) {
        EXPECT_EQ(retired[i].load(), 1);
    }
}

TEST_F(CoopRetirement72, SilentFirstBatchEnrollsLaterDonorsInSingleCall) {
    handshake_schedulers(3);
    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    ASSERT_EQ(SchedulerContextTestPeer::tracker_core_num(*context, 0), 24);
    silent_core_id = s0_cores[18];

    deadlines.store(0, std::memory_order_release);
    batches.store(0, std::memory_order_release);
    std::atomic<std::thread::id> orch_tid{};
    std::promise<void> orch_waiting;
    std::promise<void> donors_ready;
    auto donors_ready_future = donors_ready.get_future().share();
    int orch_calls = 0;
    size_t orch_final_count = 0;
    int orch_released_count = 0;

    std::mutex inv_mu;
    std::vector<const void *> invalidated_ptrs;
    on_report_invalidate = [&](const void *const *ptrs, size_t cnt, size_t bytes_per_range) {
        EXPECT_EQ(bytes_per_range, sizeof(Handshake));
        std::lock_guard<std::mutex> lock(inv_mu);
        invalidated_ptrs.insert(invalidated_ptrs.end(), ptrs, ptrs + cnt);
    };
    on_retire_poll = [&](AicoreExitTarget *, size_t &count, const AicoreExitReadiness &) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            EXPECT_EQ(count, 6u);
            orch_waiting.set_value();
            EXPECT_EQ(donors_ready_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        }
    };
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *released_arr, bool) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            ++orch_calls;
            orch_final_count = count;
            for (size_t i = 0; i < count; ++i) {
                if (released_arr[i]) ++orch_released_count;
            }
        }
    };

    std::atomic<int32_t> rc3{0};
    std::promise<void> orch_started;
    std::thread orch([&] {
        orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
        orch_started.set_value();
        rc3.store(context->shutdown(3, runtime.get()), std::memory_order_release);
    });
    orch_started.get_future().wait();

    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(orch_waiting.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    donors_ready.set_value();
    orch.join();

    EXPECT_EQ(rc3.load(std::memory_order_acquire), -1);
    EXPECT_EQ(context->retirement_error(), -1);
    EXPECT_EQ(orch_calls, 1);
    EXPECT_EQ(orch_final_count, 18u);
    EXPECT_EQ(orch_released_count, 17);
    // 3 scheduler batches + 1 initial orchestrator batch + 1 dynamic enrollment deadline.
    EXPECT_EQ(deadlines.load(std::memory_order_acquire), 5);
    EXPECT_EQ(batches.load(std::memory_order_acquire), 4);
    EXPECT_FALSE(context->active_workers_clean_invalidated());
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
    }
    EXPECT_EQ(runtime->get_teardown_gates()[silent_core_id].post_close_release, 0U);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(*context), 71);
    for (int i = 0; i < kTotalCores; ++i) {
        const void *report_ptr = &runtime->get_workers()[i];
        const void *gate_ptr = &runtime->get_teardown_gates()[i];
        const bool inv_report =
            std::find(invalidated_ptrs.begin(), invalidated_ptrs.end(), report_ptr) != invalidated_ptrs.end();
        const bool inv_gate =
            std::find(invalidated_ptrs.begin(), invalidated_ptrs.end(), gate_ptr) != invalidated_ptrs.end();
        if (i == silent_core_id) {
            EXPECT_EQ(
                SchedulerContextTestPeer::retirement_state(*context, i),
                SchedulerContextTestPeer::kClaimedNotReleasedMask
            ) << "core "
              << i;
            EXPECT_EQ(runtime->get_workers()[i].aicore_done, 1) << "core " << i;
            EXPECT_FALSE(inv_report) << "core " << i;
            EXPECT_FALSE(inv_gate) << "core " << i;
        } else {
            EXPECT_EQ(
                SchedulerContextTestPeer::retirement_state(*context, i), SchedulerContextTestPeer::kReleasedStateMask
            ) << "core "
              << i;
            EXPECT_EQ(runtime->get_workers()[i].aicore_done, 0) << "core " << i;
            EXPECT_TRUE(inv_report) << "core " << i;
            EXPECT_TRUE(inv_gate) << "core " << i;
        }
    }
}

TEST_F(CoopRetirement72, DynamicEnrollmentCleanSuccessInvalidatesAndReleasesAll72Cores) {
    handshake_schedulers(3);

    deadlines.store(0, std::memory_order_release);
    batches.store(0, std::memory_order_release);
    std::atomic<std::thread::id> orch_tid{};
    std::promise<void> orch_waiting;
    std::promise<void> donors_ready;
    auto donors_ready_future = donors_ready.get_future().share();
    int orch_calls = 0;
    size_t orch_final_count = 0;
    std::mutex inv_mu;
    std::vector<const void *> invalidated_ptrs;

    on_report_invalidate = [&](const void *const *ptrs, size_t cnt, size_t bytes_per_range) {
        EXPECT_EQ(bytes_per_range, sizeof(Handshake));
        std::lock_guard<std::mutex> lock(inv_mu);
        invalidated_ptrs.insert(invalidated_ptrs.end(), ptrs, ptrs + cnt);
    };
    on_retire_poll = [&](AicoreExitTarget *, size_t &count, const AicoreExitReadiness &) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            EXPECT_EQ(count, 6u);
            orch_waiting.set_value();
            EXPECT_EQ(donors_ready_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        }
    };
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            ++orch_calls;
            orch_final_count = count;
        }
    };

    std::atomic<int32_t> rc3{-1};
    std::promise<void> orch_started;
    std::thread orch([&] {
        orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
        orch_started.set_value();
        rc3.store(context->shutdown(3, runtime.get()), std::memory_order_release);
    });
    orch_started.get_future().wait();

    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(orch_waiting.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    donors_ready.set_value();
    orch.join();

    EXPECT_EQ(rc3.load(std::memory_order_acquire), 0);
    EXPECT_EQ(context->retirement_error(), 0);
    EXPECT_EQ(orch_calls, 1);
    EXPECT_EQ(orch_final_count, 18u);
    EXPECT_EQ(deadlines.load(std::memory_order_acquire), 5);
    EXPECT_EQ(batches.load(std::memory_order_acquire), 4);
    EXPECT_EQ(SchedulerContextTestPeer::released_clean_count(*context), 72);
    EXPECT_TRUE(context->active_workers_clean_invalidated());
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
        EXPECT_EQ(SchedulerContextTestPeer::retirement_state(*context, i), SchedulerContextTestPeer::kReleasedStateMask)
            << "core " << i;
        EXPECT_EQ(runtime->get_workers()[i].aicore_done, 0) << "core " << i;
        const void *report_ptr = &runtime->get_workers()[i];
        const void *gate_ptr = &runtime->get_teardown_gates()[i];
        EXPECT_NE(std::find(invalidated_ptrs.begin(), invalidated_ptrs.end(), report_ptr), invalidated_ptrs.end())
            << "core " << i;
        EXPECT_NE(std::find(invalidated_ptrs.begin(), invalidated_ptrs.end(), gate_ptr), invalidated_ptrs.end())
            << "core " << i;
    }
}

TEST_F(CoopRetirement72, AbortMidWaitLatchesAbortedBitAndEnrollsStragglerUnderSameCall) {
    handshake_schedulers(3);
    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    silent_core_id = s0_cores[18];

    deadlines.store(0, std::memory_order_release);
    std::atomic<std::thread::id> orch_tid{};
    std::promise<void> orch_waiting;
    std::promise<void> abort_ready;
    auto abort_ready_future = abort_ready.get_future().share();
    int orch_calls = 0;
    size_t orch_final_count = 0;
    bool orch_effective_wave = true;

    std::mutex inv_mu;
    std::vector<const void *> invalidated_ptrs;
    on_report_invalidate = [&](const void *const *ptrs, size_t cnt, size_t bytes_per_range) {
        EXPECT_EQ(bytes_per_range, sizeof(Handshake));
        std::lock_guard<std::mutex> lock(inv_mu);
        invalidated_ptrs.insert(invalidated_ptrs.end(), ptrs, ptrs + cnt);
    };
    on_retire_poll = [&](AicoreExitTarget *, size_t &count, const AicoreExitReadiness &) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            EXPECT_EQ(count, 6u);
            orch_waiting.set_value();
            EXPECT_EQ(abort_ready_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        }
    };
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool effective_wave) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            ++orch_calls;
            orch_final_count = count;
            orch_effective_wave = effective_wave;
        }
    };

    std::atomic<int32_t> rc3{0};
    std::promise<void> orch_started;
    std::thread orch([&] {
        orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
        orch_started.set_value();
        rc3.store(context->shutdown(3, runtime.get()), std::memory_order_release);
    });
    orch_started.get_future().wait();

    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(orch_waiting.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    SchedulerContextTestPeer::set_sched_ready_bit(*context, 1);
    SchedulerContextTestPeer::set_handshake_failed(*context, true);
    abort_ready.set_value();
    orch.join();

    EXPECT_EQ(rc3.load(std::memory_order_acquire), -1);
    EXPECT_EQ(orch_calls, 1);
    EXPECT_EQ(orch_final_count, 12u);
    EXPECT_FALSE(orch_effective_wave);
    EXPECT_NE(
        SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0u
    );
    // Scheduler 2 has not retired yet and must observe ABORTED_BIT, retiring all 24 cores.
    EXPECT_EQ(context->shutdown(2, runtime.get()), -1);
    EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
    }
}

TEST_F(CoopRetirement72, PostAbortReadyBitIsNotAdoptedBySubsequentEnrollmentPoll) {
    handshake_schedulers(3);
    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    silent_core_id = s0_cores[18];

    std::atomic<std::thread::id> orch_tid{};
    std::promise<void> orch_waiting;
    std::promise<void> abort_ready;
    auto abort_ready_future = abort_ready.get_future().share();
    size_t post_abort_added = 999;
    size_t orch_final_count = 0;

    on_retire_poll = [&](AicoreExitTarget *, size_t &, const AicoreExitReadiness &) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            orch_waiting.set_value();
            EXPECT_EQ(abort_ready_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        }
    };
    on_after_retire_poll = [&](AicoreExitTarget *targets_buf, size_t &count, const AicoreExitReadiness &readiness) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            // Poll 1 already latched abort and adopted Scheduler 1 (count == 12).
            // Scheduler 2 now publishes its ready bit after ABORTED_BIT was set;
            // a subsequent poll_donated_enrollment must return 0.
            SchedulerContextTestPeer::set_sched_ready_bit(*context, 2);
            AicoreExitEnrollOut post_abort_out{0, false, false};
            post_abort_added = readiness.enroll.poll(
                readiness.enroll.context, targets_buf, count, readiness.enroll.capacity - count, false, &post_abort_out
            );
            EXPECT_TRUE(post_abort_out.stop_enroll);
        }
    };
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            orch_final_count = count;
        }
    };

    std::atomic<int32_t> rc3{0};
    std::promise<void> orch_started;
    std::thread orch([&] {
        orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
        orch_started.set_value();
        rc3.store(context->shutdown(3, runtime.get()), std::memory_order_release);
    });
    orch_started.get_future().wait();

    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(orch_waiting.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    SchedulerContextTestPeer::set_sched_ready_bit(*context, 1);
    SchedulerContextTestPeer::set_handshake_failed(*context, true);
    abort_ready.set_value();
    orch.join();

    EXPECT_EQ(rc3.load(std::memory_order_acquire), -1);
    EXPECT_EQ(post_abort_added, 0u);
    EXPECT_EQ(orch_final_count, 12u);
    EXPECT_EQ(context->shutdown(2, runtime.get()), -1);
    EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
    }
}

TEST_F(CoopRetirement72, TimeoutClosingPollLatchesAbortedBitAndGivesStragglerFreshDeadline) {
    handshake_schedulers(3);
    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    const int32_t *s1_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 1);
    silent_core_id = s0_cores[18];

    deadlines.store(100, std::memory_order_release);
    std::atomic<std::thread::id> orch_tid{};
    std::vector<uint64_t> orch_deadlines;
    size_t orch_final_count = 0;
    int orch_calls = 0;
    bool orch_effective_wave = true;

    on_retire_poll = [&](AicoreExitTarget *, size_t &, const AicoreExitReadiness &) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            mock_enroll_closing = true;
            SchedulerContextTestPeer::set_sched_ready_bit(*context, 1);
        }
    };
    on_retire_deadline = [&](uint64_t d) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            orch_deadlines.push_back(d);
        }
    };
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool effective_wave) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            ++orch_calls;
            orch_final_count = count;
            orch_effective_wave = effective_wave;
        }
    };

    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
    EXPECT_EQ(context->shutdown(3, runtime.get()), -1);
    EXPECT_EQ(orch_calls, 1);
    ASSERT_EQ(orch_deadlines.size(), 2u);
    EXPECT_GT(orch_deadlines[1], orch_deadlines[0]);
    EXPECT_EQ(orch_final_count, 12u);
    EXPECT_FALSE(orch_effective_wave);
    EXPECT_NE(
        SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0U
    );
    for (int i = 18; i < 24; ++i) {
        EXPECT_EQ(runtime->get_teardown_gates()[s1_cores[i]].post_close_release, AICORE_POST_CLOSE_RELEASE);
    }
    EXPECT_EQ(runtime->get_teardown_gates()[silent_core_id].post_close_release, 0U);
    EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
    EXPECT_EQ(context->shutdown(2, runtime.get()), -1);
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
    }
}

TEST_F(CoopRetirement72, SingleSweepTimeoutFallbackGivesBoundaryStragglerFreshDeadline) {
    handshake_schedulers(3);
    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    const int32_t *s1_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 1);
    silent_core_id = s0_cores[18];
    mock_enroll_closing = false;

    deadlines.store(100, std::memory_order_release);
    std::atomic<std::thread::id> orch_tid{};
    std::vector<uint64_t> orch_deadlines;
    std::vector<size_t> orch_counts;
    bool injected_boundary_straggler = false;

    on_retire_poll = [&](AicoreExitTarget *, size_t &, const AicoreExitReadiness &) {};
    on_after_retire_poll = [&](AicoreExitTarget *, size_t &, const AicoreExitReadiness &) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire) && !injected_boundary_straggler) {
            injected_boundary_straggler = true;
            // Published after the last enrollment poll of batch 0 returned 0,
            // before batch 0 exits with timeout (-1).
            SchedulerContextTestPeer::set_sched_ready_bit(*context, 1);
        }
    };
    on_retire_deadline = [&](uint64_t d) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            orch_deadlines.push_back(d);
        }
    };
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            orch_counts.push_back(count);
        }
    };

    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
    EXPECT_EQ(context->shutdown(3, runtime.get()), -1);
    ASSERT_EQ(orch_deadlines.size(), 2u);
    EXPECT_GT(orch_deadlines[1], orch_deadlines[0]);
    EXPECT_EQ(deadlines.load(std::memory_order_acquire), 103);
    ASSERT_EQ(orch_counts.size(), 2u);
    EXPECT_EQ(orch_counts[0], 6u);
    EXPECT_EQ(orch_counts[1], 6u);
    for (int i = 18; i < 24; ++i) {
        EXPECT_EQ(runtime->get_teardown_gates()[s1_cores[i]].post_close_release, AICORE_POST_CLOSE_RELEASE);
    }
    EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
    EXPECT_EQ(context->shutdown(2, runtime.get()), -1);
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
    }
}

TEST_F(CoopRetirement72, AssistantWatchdogTimeoutFallsBackWithoutDeadlockOrError) {
    struct TimeoutResetGuard {
        ~TimeoutResetGuard() { set_scheduler_timeout_ms(0); }
    } timeout_guard;
    set_scheduler_timeout_ms(10);

    handshake_schedulers(3);
    auto sched_state = std::make_unique<SchedulerState>();
    SharedMemoryHeader sm_header{};
    SchedulerContextTestPeer::bind_header(*context, *sched_state, sm_header);

    const int32_t *s0_cores = SchedulerContextTestPeer::tracker_core_ids(*context, 0);
    ASSERT_EQ(SchedulerContextTestPeer::tracker_core_num(*context, 0), 24);
    std::vector<int32_t> expected_s0_donated(s0_cores + 18, s0_cores + 24);
    std::sort(expected_s0_donated.begin(), expected_s0_donated.end());

    std::atomic<std::thread::id> orch_tid{};
    std::vector<int32_t> sched0_counts;
    std::vector<int32_t> orch_donated_cores;
    std::vector<int32_t> late_counts;
    std::vector<bool> late_waves;
    std::atomic<bool> capture_late{false};
    const std::thread::id main_tid = std::this_thread::get_id();
    on_retire_batch = [&](const AicoreExitTarget *targets, size_t count, const bool *, bool wave_close) {
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < count; ++i)
                orch_donated_cores.push_back(static_cast<int32_t>(targets[i].reg_addr - 1));
        } else if (capture_late.load(std::memory_order_acquire) && std::this_thread::get_id() == main_tid) {
            late_counts.push_back(static_cast<int32_t>(count));
            late_waves.push_back(wave_close);
        } else if (std::this_thread::get_id() == main_tid) {
            sched0_counts.push_back(static_cast<int32_t>(count));
        }
    };

    // Scheduler 0 runs FIRST and donates its trailing 6 cores while retiring 18,
    // proving the assistant adopts and retires batch 0 before timing out while
    // waiting for schedulers 1 and 2 (with zero error flags).
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    ASSERT_EQ(sched0_counts.size(), 1u);
    EXPECT_EQ(sched0_counts[0], 18);

    std::promise<void> orch_started;
    auto orch_future = std::async(std::launch::async, [&] {
        orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
        orch_started.set_value();
        return context->shutdown(3, runtime.get());
    });
    struct OrchWatchdogGuard {
        SchedulerContext *ctx;
        std::future<int32_t> *fut;
        ~OrchWatchdogGuard() {
            if (fut && fut->valid()) {
                SchedulerContextTestPeer::set_handshake_failed(*ctx, true);
                fut->wait();
            }
        }
    } orch_guard{context.get(), &orch_future};
    orch_started.get_future().wait();

    ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(orch_future.get(), 0);
    EXPECT_EQ(context->retirement_error(), 0);
    EXPECT_NE(
        SchedulerContextTestPeer::sched_retire_ready_mask(*context) & SchedulerContextTestPeer::aborted_bit(), 0U
    );
    std::sort(orch_donated_cores.begin(), orch_donated_cores.end());
    EXPECT_EQ(orch_donated_cores, expected_s0_donated);

    capture_late.store(true, std::memory_order_release);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    ASSERT_EQ(late_counts.size(), 2u);
    EXPECT_EQ(late_counts[0], 24);
    EXPECT_EQ(late_counts[1], 24);
    EXPECT_FALSE(late_waves[0]);
    EXPECT_FALSE(late_waves[1]);
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, AICORE_POST_CLOSE_RELEASE) << "core " << i;
    }
    EXPECT_TRUE(context->active_workers_clean_invalidated());
}

TEST_F(CoopRetirement72, CleanDispatchFalseDisablesWaveCloseWithoutErrorsAndHandleOrchestratorExitPublishesIt) {
    // Part A: clean_dispatch_completed == false with zero error flags disables
    // wave_close on both scheduler threads and the cooperative orchestrator thread.
    {
        setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/false);
        handshake_schedulers(3);
        auto sched_state = std::make_unique<SchedulerState>();
        SharedMemoryHeader sm_header{};
        SchedulerContextTestPeer::bind_header(*context, *sched_state, sm_header);

        std::mutex mu;
        std::atomic<std::thread::id> orch_tid{};
        std::vector<bool> sched_waves;
        std::vector<bool> orch_waves;
        size_t orch_total = 0;
        size_t sched0_count = 0;
        const std::thread::id t0_tid = std::this_thread::get_id();
        on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
            std::lock_guard<std::mutex> lock(mu);
            if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
                orch_waves.push_back(wave_close);
                orch_total += count;
            } else {
                sched_waves.push_back(wave_close);
                if (std::this_thread::get_id() == t0_tid && sched0_count == 0) sched0_count = count;
            }
        };

        std::promise<void> orch_started;
        auto orch_future = std::async(std::launch::async, [&] {
            orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
            orch_started.set_value();
            return context->shutdown(3, runtime.get());
        });
        struct OrchCleanFalseGuard {
            SchedulerContext *ctx;
            std::future<int32_t> *fut;
            ~OrchCleanFalseGuard() {
                if (fut && fut->valid()) {
                    SchedulerContextTestPeer::set_handshake_failed(*ctx, true);
                    fut->wait();
                }
            }
        } orch_guard{context.get(), &orch_future};
        orch_started.get_future().wait();

        for (int t = 0; t < 3; ++t) {
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        }
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), 0);
        EXPECT_EQ(sched0_count, 18u);
        EXPECT_EQ(orch_total, 18u);
        ASSERT_FALSE(sched_waves.empty());
        ASSERT_FALSE(orch_waves.empty());
        for (bool wc : sched_waves)
            EXPECT_FALSE(wc);
        for (bool wc : orch_waves)
            EXPECT_FALSE(wc);
        for (int i = 0; i < kTotalCores; ++i) {
            EXPECT_EQ(retired[i].load(), 1) << "core " << i;
        }
        EXPECT_TRUE(context->active_workers_clean_invalidated());
        context->deinit();
    }

    // Part B: handle_orchestrator_exit() cleanly publishes clean_dispatch_completed_,
    // enabling wave_close on both scheduler threads and the orchestrator assistant.
    {
        for (int i = 0; i < PLATFORM_MAX_CORES; ++i)
            retired[i] = 0;
        setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/false);
        handshake_schedulers(3);

        auto rt_ctx = std::make_unique<RuntimeContext>();
        SharedMemoryHeader sm_header{};
        rt_ctx->orchestrator.inline_completed_tasks = 0;
        rt_ctx->scheduler.sm_header = &sm_header;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
            rt_ctx->scheduler.ring_sched_states[r].ring = &sm_header.rings[r];
        }
        SchedulerContextTestPeer::bind_async(*context, *rt_ctx);
        context->on_orchestration_done(runtime.get(), rt_ctx.get(), 3, 0);

        int32_t task_count = -1;
        EXPECT_EQ(
            SchedulerContextTestPeer::handle_orchestrator_exit_call(*context, 0, &sm_header, runtime.get(), task_count),
            LoopAction::BREAK_LOOP
        );
        EXPECT_TRUE(context->is_completed());

        std::mutex mu;
        std::atomic<std::thread::id> orch_tid{};
        std::vector<bool> sched_waves;
        std::vector<bool> orch_waves;
        on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool wave_close) {
            std::lock_guard<std::mutex> lock(mu);
            if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
                orch_waves.push_back(wave_close);
            } else {
                sched_waves.push_back(wave_close);
            }
        };

        std::promise<void> orch_started;
        auto orch_future = std::async(std::launch::async, [&] {
            orch_tid.store(std::this_thread::get_id(), std::memory_order_release);
            orch_started.set_value();
            return context->shutdown(3, runtime.get());
        });
        struct OrchPartBGuard {
            SchedulerContext *ctx;
            std::future<int32_t> *fut;
            ~OrchPartBGuard() {
                if (fut && fut->valid()) {
                    SchedulerContextTestPeer::set_handshake_failed(*ctx, true);
                    fut->wait();
                }
            }
        } orch_guard{context.get(), &orch_future};
        orch_started.get_future().wait();

        for (int t = 0; t < 3; ++t) {
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        }
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), 0);
        ASSERT_FALSE(sched_waves.empty());
        ASSERT_FALSE(orch_waves.empty());
        for (bool wc : sched_waves)
            EXPECT_TRUE(wc);
        for (bool wc : orch_waves)
            EXPECT_TRUE(wc);
        context->deinit();
    }

    // Part C: orch_error_code in handle_orchestrator_exit() breaks into emergency
    // shutdown without enabling wave_close.
    {
        for (int i = 0; i < PLATFORM_MAX_CORES; ++i)
            retired[i] = 0;
        setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/false);
        handshake_schedulers(3);

        auto rt_ctx = std::make_unique<RuntimeContext>();
        SharedMemoryHeader sm_header{};
        rt_ctx->orchestrator.inline_completed_tasks = 0;
        rt_ctx->scheduler.sm_header = &sm_header;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
            rt_ctx->scheduler.ring_sched_states[r].ring = &sm_header.rings[r];
        }
        SchedulerContextTestPeer::bind_async(*context, *rt_ctx);
        sm_header.orch_error_code.store(SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, std::memory_order_release);

        std::vector<bool> observed_waves;
        on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool wave_close) {
            observed_waves.push_back(wave_close);
        };
        int32_t task_count = -1;
        EXPECT_EQ(
            SchedulerContextTestPeer::handle_orchestrator_exit_call(*context, 0, &sm_header, runtime.get(), task_count),
            LoopAction::BREAK_LOOP
        );
        EXPECT_EQ(context->shutdown(3, runtime.get()), 0);
        ASSERT_FALSE(observed_waves.empty());
        for (bool wc : observed_waves)
            EXPECT_FALSE(wc);
        context->deinit();
    }
}

TEST_F(CoopRetirement72, PreRuntimeFailureBeforeBindFallsBackToFullPerSchedulerRetirement) {
    setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/false, /*runtime_bound=*/false);
    handshake_schedulers(3);
    ASSERT_TRUE(SchedulerContextTestPeer::orch_retire_assist(*context));

    std::mutex mu;
    std::array<std::thread::id, 4> tids{};
    struct BatchRecord {
        std::thread::id tid;
        size_t count;
        bool wave_close;
    };
    std::vector<BatchRecord> records;
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
        std::lock_guard<std::mutex> lock(mu);
        records.push_back({std::this_thread::get_id(), count, wave_close});
    };

    std::atomic<int> ready_threads{0};
    std::promise<void> go;
    std::shared_future<void> go_fut = go.get_future().share();
    std::atomic<int32_t> rc[4]{};
    std::vector<std::thread> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            {
                std::lock_guard<std::mutex> lock(mu);
                tids[t] = std::this_thread::get_id();
            }
            if (++ready_threads == 4) go.set_value();
            go_fut.wait();
            rc[t].store(context->shutdown(t, runtime.get()), std::memory_order_release);
        });
    }
    for (auto &th : threads) {
        th.join();
    }

    for (int t = 0; t < 4; ++t) {
        EXPECT_EQ(rc[t].load(std::memory_order_acquire), 0);
    }
    EXPECT_EQ(SchedulerContextTestPeer::sched_retire_ready_mask(*context), 0u);
    std::vector<size_t> sched_batches[3];
    size_t orch_batches = 0;
    for (const auto &rec : records) {
        EXPECT_FALSE(rec.wave_close);
        if (rec.tid == tids[3]) {
            ++orch_batches;
        } else {
            for (int s = 0; s < 3; ++s) {
                if (rec.tid == tids[s]) sched_batches[s].push_back(rec.count);
            }
        }
    }
    EXPECT_EQ(orch_batches, 0u);
    for (int s = 0; s < 3; ++s) {
        ASSERT_EQ(sched_batches[s].size(), 1u);
        EXPECT_EQ(sched_batches[s][0], 24u);
    }
    for (int i = 0; i < kTotalCores; ++i) {
        EXPECT_EQ(retired[i].load(), 1) << "core " << i;
    }
    EXPECT_TRUE(context->active_workers_clean_invalidated());
}
#endif
