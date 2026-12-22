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

#include "../support/scheduler_retirement_fixture.h"

#include <algorithm>
#include <chrono>
#include <set>
#include <thread>
#include <utility>

#include "aicpu/aicpu_device_config.h"
#include "aicpu/cache_maintenance.h"
#include "runtime_core.h"

using namespace retirement_test;

namespace {
std::function<void(const void *const *, size_t, size_t)> on_report_flush;
std::function<void(const void *const *, size_t, size_t)> on_report_invalidate;
std::function<uint64_t()> on_sys_cnt;
}  // namespace

// Only TMR needs these stubs. HBG links the platform implementations.
extern "C" const uint32_t *aicpu_peer_cancel_flag() { return nullptr; }
extern "C" uint64_t get_platform_phase_base() { return 0; }
void reg_store_release(volatile uint32_t *p, uint32_t value) { __atomic_store_n(p, value, __ATOMIC_RELEASE); }
uint64_t get_sys_cnt_aicpu() {
    if (on_sys_cnt) return on_sys_cnt();
    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    constexpr uint64_t kNsPerSec = 1000000000ULL;
    return (ns / kNsPerSec) * PLATFORM_PROF_SYS_CNT_FREQ + ((ns % kNsPerSec) * PLATFORM_PROF_SYS_CNT_FREQ) / kNsPerSec;
}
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

struct SchedulerContextTestPeer::RuntimePeer : SchedulerContextTestPeer {
    static auto prepare_token(int32_t core_id = 0) {
        return SchedulerContext::PublishHandle{
            reinterpret_cast<uint64_t>(&data_main) - reg_offset(RegId::DATA_MAIN_BASE), 17, core_id, nullptr,
            TASK_TIMING_SLOT_NONE
        };
    }
    static bool publish(SchedulerContext &ctx, const SchedulerContext::PublishHandle &handle, int thread_idx = 0) {
        return ctx.publish_task_batch(&handle, 1, 0, thread_idx);
    }
    static bool pause_core_batch(
        SchedulerContext &ctx, int32_t core_id, int thread_idx, std::promise<void> &entered, std::promise<void> &resume
    ) {
        simpler::tmr::CorePublication::CoreMask cores{};
        cores[core_id / 64] = 1ULL << (core_id % 64);
        return ctx.core_publications_.publish_batch(thread_idx, cores, [&] {
            entered.set_value();
            resume.get_future().wait();
        });
    }
    static bool pause_batch(SchedulerContext &ctx, std::promise<void> &entered, std::promise<void> &resume) {
        simpler::tmr::CorePublication::CoreMask cores{};
        cores[0] = 3;  // cores 0 and 1
        return ctx.core_publications_.publish_batch(0, cores, [&] {
            entered.set_value();
            resume.get_future().wait();
        });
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
    static void set_completed_tasks(SchedulerContext &context, int32_t v) {
        context.completed_tasks_.store(v, std::memory_order_release);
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
    static bool orch_retire_assist(const SchedulerContext &context) { return context.orch_retire_assist_; }
    static uint32_t sched_retire_ready_mask(const SchedulerContext &context) {
        return context.sched_retire_ready_mask_.load(std::memory_order_acquire);
    }
    static uint32_t aborted_bit() { return SchedulerContext::kOrchAssistAbortedBit; }
    static void set_sched_ready_bit(SchedulerContext &context, int32_t thread_idx) {
        context.sched_retire_ready_mask_.fetch_or(1u << static_cast<uint32_t>(thread_idx), std::memory_order_acq_rel);
    }
    static void
    handle_assist_abort_call(SchedulerContext &context, Runtime *runtime, uint32_t &adopted_mask, int32_t &rc) {
        context.handle_assist_abort(runtime, adopted_mask, rc);
    }
    static const int32_t *tracker_core_ids(const SchedulerContext &context, int thread) {
        return context.core_trackers_[thread].core_ids();
    }
    static int32_t tracker_core_num(const SchedulerContext &context, int thread) {
        return context.core_trackers_[thread].core_num();
    }
    static bool has_idle_cluster(const SchedulerContext &context, int thread) {
        return context.idle_core_hints_[thread].has_idle(ResourceShape::MIX);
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
};

void SchedulerContextTestPeer::configure_two_threads(SchedulerContext &context) { context.aicpu_thread_num_ = 2; }

namespace retirement_test {
struct SchedulerRetirement::Executor {
    SchedulerContext sched_ctx_;
};

void check_exit_target(const AicoreExitTarget &target, const AicoreExitReadiness &readiness, const CoreProbe &probe) {
    ASSERT_NE(probe.report, nullptr);
    EXPECT_EQ(target.exit_ack, &probe.report->exit_ack);
    EXPECT_NE(readiness.ready, nullptr);
}

SchedulerRetirement::SchedulerRetirement() :
    executor(std::make_unique<Executor>()),
    context(&executor->sched_ctx_) {}
SchedulerRetirement::~SchedulerRetirement() = default;

int32_t SchedulerRetirement::initialize() {
    return context->pre_handshake_init(runtime.get(), 3, 2, reinterpret_cast<uint64_t>(regs.data()));
}

void SchedulerRetirement::TearDown() {
    on_retire_batch = nullptr;
    on_report_invalidate = nullptr;
    on_report_flush = nullptr;
    on_sys_cnt = nullptr;
    silent_core_id = -1;
}
}  // namespace retirement_test

using TmrPeer = SchedulerContextTestPeer::RuntimePeer;

TEST_F(SchedulerRetirement, OwnedHandshakeWaitsForAssignment) {
    TmrPeer::clear_ownership(*context);
    context->handshake_owned_clusters(runtime.get(), 0, 2);
    EXPECT_EQ(request_all(), 0);
    EXPECT_EQ(batches.load(), 0);
    context->assign_own_clusters(runtime.get(), 0);
    const std::array<int, 3> owned = {0, 2, 3};
    for (int core : owned)
        EXPECT_EQ(probes.at(core).retired.load(), 1);
    EXPECT_EQ(probes.at(1).retired.load(), 0);
    EXPECT_EQ(probes.at(4).retired.load(), 0);
    EXPECT_EQ(probes.at(5).retired.load(), 0);
    EXPECT_EQ(batches.load(), 1);
    context->handshake_owned_clusters(runtime.get(), 1, 2);
    context->assign_own_clusters(runtime.get(), 1);
    expect_once();
    EXPECT_EQ(request_all(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, OwnedClusterPublishersServiceEarlyRequest) {
    EXPECT_EQ(request_all(), 0);
    context->handshake_owned_clusters(runtime.get(), 0, 2);
    context->assign_own_clusters(runtime.get(), 0);
    context->handshake_owned_clusters(runtime.get(), 1, 2);
    context->assign_own_clusters(runtime.get(), 1);
    expect_once();
    EXPECT_EQ(batches.load(), 2);
    EXPECT_EQ(deadlines.load(), 2);
}

TEST_F(SchedulerRetirement, OwnedClusterPublishersExcludeUnmappedWindow) {
    regs[0] = 0;
    EXPECT_EQ(request_all(), 0);
    context->handshake_owned_clusters(runtime.get(), 0, 2);
    context->assign_own_clusters(runtime.get(), 0);
    context->handshake_owned_clusters(runtime.get(), 1, 2);
    context->assign_own_clusters(runtime.get(), 1);
    EXPECT_TRUE(TmrPeer::handshake_failed(*context));
    EXPECT_EQ(probes.at(0).opened.load(), 0);
    EXPECT_EQ(probes.at(0).retired.load(), 0);
    EXPECT_EQ(runtime->get_teardown_gates()[0].post_close_release, 0U);
    for (int i = 1; i < kCores; ++i)
        EXPECT_EQ(probes.at(i).retired.load(), 1);
    EXPECT_EQ(batches.load(), 2);
    EXPECT_EQ(request_all(), 0);
}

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
    ASSERT_EQ(initialize(), 0);
    EXPECT_EQ(context->retirement_error(), 0);
}

TEST_F(SchedulerRetirement, OrchestrationSetupFailureReleasesPeersForPerThreadRetirement) {
    handshake();
    std::atomic<bool> ready{false};
    context->handle_failure(runtime.get(), 2, simpler::tmr::OrchestrationSetupFailure{ready});
    EXPECT_TRUE(ready.load(std::memory_order_acquire));
    EXPECT_FALSE(context->is_completed());
    EXPECT_EQ(batches.load(), 0);
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, RetirementRejectsPreparedTaskAndPreviouslyClaimedDoorbell) {
    handshake();
    auto rt = std::make_unique<RuntimeContext>();
    SharedMemoryHeader header{};
    rt->scheduler.sm_header = &header;
    context->bind_runtime(rt.get());
    const auto prepared = TmrPeer::prepare_token();
    data_main = 0;
    TmrPeer::publish(*context, prepared);
    EXPECT_EQ(data_main, 17u);
    EXPECT_TRUE(rt->scheduler.ring_claimed_local_doorbell(1, 0, 1, 17));
    EXPECT_EQ(data_main, (17ULL << 32) | 17);
    ASSERT_EQ(request_all(), 0);
    TmrPeer::publish(*context, prepared);
    EXPECT_EQ(data_main, AICORE_EXIT_SIGNAL);
    EXPECT_FALSE(rt->scheduler.ring_claimed_local_doorbell(1, 0, 1, 17));
    EXPECT_EQ(data_main, AICORE_EXIT_SIGNAL);
}

TEST_F(SchedulerRetirement, PausedTaskBatchDoesNotPreventPeerRetirement) {
    handshake();
    std::promise<void> entered, resume;
    auto writer = std::async(std::launch::async, [&] {
        return TmrPeer::pause_batch(*context, entered, resume);
    });
    EXPECT_EQ(entered.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto retire = std::async(std::launch::async, [&] {
        return request_all();
    });
    // The simulated deadline expires before the writer can release either core.
    EXPECT_EQ(retire.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    resume.set_value();
    EXPECT_TRUE(writer.get());
    EXPECT_EQ(retire.get(), -1);
    EXPECT_EQ(context->retirement_error(), -1);
    EXPECT_EQ(deadlines.load(), 1);
    EXPECT_EQ(batches.load(), 1);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(probes.at(i).retired.load(), i < 2 ? 0 : 1);
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, i < 2 ? 0U : AICORE_POST_CLOSE_RELEASE);
    }
}

TEST_F(SchedulerRetirement, CancelledDrainCoversAllOwnersWithoutCompletingTasks) {
    handshake();
    ASSERT_EQ(request_all(), 0);
    auto rt = std::make_unique<RuntimeContext>();
    auto mailbox = std::make_unique<AICoreCompletionMailbox>();
    rt->aicore_mailbox = mailbox.get();
    SharedMemoryHeader header{};
    rt->scheduler.sm_header = &header;
    context->bind_runtime(rt.get());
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
    auto &slab = TmrPeer::slab(*context, task);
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
    SharedMemoryHeader header{};
    rt->scheduler.sm_header = &header;
    context->bind_runtime(rt.get());
    const TaskId task = TaskId::make(1, 20);
    uint32_t counter = 0;
    auto &slab = TmrPeer::slab(*context, task);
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
            expected.push_back(probes.at(idx).report);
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
                const auto report_it = std::find_if(probes.begin(), probes.end(), [&](const auto &probe) {
                    return probe.report == lines[i];
                });
                if (report_it != probes.end()) {
                    const int idx = static_cast<int>(report_it - probes.begin());
                    EXPECT_EQ(report_it->report->aicore_done, 0u);
                    EXPECT_EQ(report_it->report->aicpu_ready, 0u);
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
    EXPECT_EQ(TmrPeer::request(*context, runtime.get(), ids, 4), -1);
    EXPECT_EQ(invalidated, (std::array<int, kCores>{0, 1, 0, 0, 1, 0}));
    EXPECT_EQ(invalidated_gates, (std::array<int, kCores>{0, 1, 0, 0, 1, 0}));
    EXPECT_EQ(invalidated_order, expected_pair_order({1, 4}));
    EXPECT_EQ(invalidations, 1);
    EXPECT_EQ(flushes, 0);
    EXPECT_FALSE(context->active_workers_clean_invalidated());

    KernelErrorCleanup result{};
    context->drain_cancelled_run(UINT64_MAX, result);
    EXPECT_EQ(result.released_cores, 2);
    EXPECT_EQ(TmrPeer::request(*context, runtime.get(), ids, 4), 0);
    EXPECT_EQ(invalidations, 1);
    EXPECT_EQ(flushes, 0);
}

TEST_F(RetirementReportBatch, AllFailedReportsSkipWritebackAndRelease) {
    handshake();
    silent_first_core = true;
    observe_maintenance();

    const int32_t ids[] = {0};
    EXPECT_EQ(TmrPeer::request(*context, runtime.get(), ids, 1), -1);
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
TEST_F(SchedulerRetirement, EarlyRequestDuringOwnedHandshakeIsNotClobberedByCoreExecStateInit) {
    TmrPeer::clear_ownership(*context);
    pause_open = true;
    std::thread publisher([&] {
        context->handshake_owned_clusters(runtime.get(), 0, 2);
        context->handshake_owned_clusters(runtime.get(), 1, 2);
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

    context->assign_own_clusters(runtime.get(), 0);
    context->assign_own_clusters(runtime.get(), 1);
    expect_once();
    EXPECT_TRUE(context->active_workers_clean_invalidated());
}

class CoopRetirement72 : public testing::Test {
protected:
    static constexpr int kTotalCores = 72;
    std::unique_ptr<SharedMemoryHeader> header;
    std::unique_ptr<RuntimeContext> rt;
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
    std::unique_ptr<Runtime> runtime = std::make_unique<Runtime>();
    std::vector<uint64_t> regs;

    void SetUp() override {
        batches = 0;
        deadlines = 0;
        pause_open = false;
        open_paused = false;
        resume_open = false;
        silent_first_core = false;
        silent_core_id = -1;
        on_report_invalidate = nullptr;
        on_retire_batch = nullptr;
        on_sys_cnt = nullptr;
        setup_run(/*aicpu_threads=*/4, /*sched_threads=*/3, /*worker_count=*/kTotalCores, /*serial_orch=*/false);
    }

    void TearDown() override {
        on_report_invalidate = nullptr;
        on_retire_batch = nullptr;
        on_sys_cnt = nullptr;
        silent_core_id = -1;
    }

    void setup_run(
        int32_t aicpu_threads, int32_t sched_threads, int32_t worker_count, bool serial_orch,
        bool clean_dispatch = true, bool runtime_bound = true
    ) {
        probes = std::vector<CoreProbe>(worker_count);
        regs.resize(worker_count);
        for (int i = 0; i < worker_count; ++i)
            regs[i] = i + 1;
        runtime->set_worker_count(worker_count);
        runtime->dev.serial_orch_sched = serial_orch;
        ASSERT_EQ(
            context->pre_handshake_init(
                runtime.get(), aicpu_threads, sched_threads, reinterpret_cast<uint64_t>(regs.data())
            ),
            0
        );
        TmrPeer::set_clean_dispatch_completed(*context, clean_dispatch);
        if (runtime_bound) {
            header = std::make_unique<SharedMemoryHeader>();
            rt = std::make_unique<RuntimeContext>();
            rt->scheduler.sm_header = header.get();
            rt->orchestrator.sm_header = header.get();
            for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
                rt->scheduler.ring_sched_states[r].ring = &header->rings[r];
            }
            context->bind_runtime(rt.get());
        }
        const int32_t aic_n = worker_count / 3;
        for (int i = 0; i < worker_count; ++i) {
            auto &handshake = runtime->get_workers()[i];
            probes.at(i).report = &handshake;
            handshake.physical_core_id = i;
            handshake.core_type = i < aic_n ? CoreType::AIC : CoreType::AIV;
            handshake.aicore_done = 1;
        }
    }

    void handshake_schedulers(int sched_threads) {
        for (int s = 0; s < sched_threads; ++s) {
            TmrPeer::handshake_owned_clusters_call(*context, runtime.get(), s, sched_threads);
            TmrPeer::assign_own_clusters_call(*context, runtime.get(), s);
        }
    }

    struct OrchJoinGuard {
        SchedulerContext *ctx;
        std::future<int32_t> *fut;
        ~OrchJoinGuard() {
            if (fut && fut->valid()) {
                TmrPeer::set_handshake_failed(*ctx, true);
                fut->wait();
            }
        }
    };

    OrchJoinGuard launch_orch_async(std::future<int32_t> &fut, std::atomic<std::thread::id> *tid_out = nullptr) {
        std::promise<void> started;
        fut = std::async(std::launch::async, [&, tid_out] {
            if (tid_out) tid_out->store(std::this_thread::get_id(), std::memory_order_release);
            started.set_value();
            return context->shutdown(3, runtime.get());
        });
        started.get_future().wait();
        return OrchJoinGuard{context.get(), &fut};
    }

    void assert_retired_once(int count = kTotalCores, int unclosed_core = -1, bool expect_sent_on_unclosed = false) {
        for (int i = 0; i < count; ++i) {
            const int expected_retired = (i == unclosed_core && !expect_sent_on_unclosed) ? 0 : 1;
            EXPECT_EQ(probes.at(i).retired.load(), expected_retired) << "core " << i;
            const auto expected_state =
                i == unclosed_core ? TmrPeer::kClaimedNotReleasedMask : TmrPeer::kReleasedStateMask;
            EXPECT_EQ(TmrPeer::retirement_state(*context, i), expected_state) << "core " << i;
            EXPECT_EQ(
                runtime->get_teardown_gates()[i].post_close_release, i == unclosed_core ? 0U : AICORE_POST_CLOSE_RELEASE
            ) << "core "
              << i;
        }
    }
};

TEST_F(CoopRetirement72, IdleHintsFollowAssignmentAndClearBeforeReuse) {
    handshake_schedulers(3);
    for (int t = 0; t < 3; ++t) {
        EXPECT_TRUE(TmrPeer::has_idle_cluster(*context, t));
    }
    ASSERT_EQ(TmrPeer::request_all(*context, runtime.get()), 0);
    context->deinit();
    for (int t = 0; t < 3; ++t) {
        EXPECT_FALSE(TmrPeer::has_idle_cluster(*context, t));
    }

    // Two clusters leave the third scheduler without a core in the serial run.
    ASSERT_NO_FATAL_FAILURE(setup_run(4, 3, 6, true));
    for (int t = 0; t < 4; ++t) {
        context->handshake_partition(runtime.get(), t, 4);
    }
    ASSERT_EQ(context->post_handshake_init(runtime.get()), 0);
    EXPECT_TRUE(TmrPeer::has_idle_cluster(*context, 0));
    EXPECT_TRUE(TmrPeer::has_idle_cluster(*context, 1));
    EXPECT_FALSE(TmrPeer::has_idle_cluster(*context, 2));
    ASSERT_EQ(TmrPeer::request_all(*context, runtime.get()), 0);
}

TEST_F(CoopRetirement72, RegisterBoundsShrinkWithTheActivePartition) {
    expect_register_bounds(kTotalCores);
    context->deinit();
    setup_run(4, 3, 36, false);
    expect_register_bounds(36);
}

TEST_F(CoopRetirement72, CoalescesAllDonatedCoresIntoSingleBatch) {
    handshake_schedulers(3);
    ASSERT_TRUE(TmrPeer::orch_retire_assist(*context));

    std::vector<int32_t> expected_donated;
    for (int s = 0; s < 3; ++s) {
        const int32_t *sc = TmrPeer::tracker_core_ids(*context, s);
        ASSERT_EQ(TmrPeer::tracker_core_num(*context, s), 24);
        expected_donated.insert(expected_donated.end(), sc + 18, sc + 24);
    }
    std::sort(expected_donated.begin(), expected_donated.end());

    std::mutex mu;
    std::atomic<std::thread::id> orch_tid{};
    std::vector<std::vector<int32_t>> orch_batches;
    std::vector<int32_t> sched0_cores;
    std::vector<bool> observed_wave_closes;
    std::vector<const void *> invalidated_ptrs;

    on_report_invalidate = [&](const void *const *ptrs, size_t cnt, size_t bytes_per_range) {
        EXPECT_EQ(bytes_per_range, sizeof(Handshake));
        std::lock_guard<std::mutex> lock(mu);
        invalidated_ptrs.insert(invalidated_ptrs.end(), ptrs, ptrs + cnt);
    };
    on_retire_batch = [&](const AicoreExitTarget *targets, size_t count, const bool *, bool wave_close) {
        std::vector<int32_t> batch;
        batch.reserve(count);
        for (size_t i = 0; i < count; ++i)
            batch.push_back(static_cast<int32_t>(targets[i].reg_addr - 1));
        std::lock_guard<std::mutex> lock(mu);
        observed_wave_closes.push_back(wave_close);
        if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
            orch_batches.push_back(batch);
        } else if (sched0_cores.empty()) {
            sched0_cores = batch;
        }
    };

    struct SysCntResetGuard {
        ~SysCntResetGuard() { on_sys_cnt = nullptr; }
    } sys_cnt_guard;
    std::promise<void> observed_poll_with_s0_only;
    std::promise<void> allow_remaining_schedulers;
    auto poll_ready = observed_poll_with_s0_only.get_future();
    auto proceed = allow_remaining_schedulers.get_future().share();
    struct ProceedGuard {
        std::promise<void> *p;
        bool set = false;
        ~ProceedGuard() {
            if (!set && p) p->set_value();
        }
    } proceed_guard{&allow_remaining_schedulers, false};
    std::atomic<int> cnt_calls{0};
    on_sys_cnt = [&]() -> uint64_t {
        if (cnt_calls.fetch_add(1, std::memory_order_acq_rel) == 1) {
            observed_poll_with_s0_only.set_value();
            EXPECT_EQ(proceed.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        }
        return 1000ULL;
    };

    // After only scheduler 0 arrives, thread 3 polls (ready & 0x7) without
    // launching a partial batch so all 18 donated cores coalesce into one batch.
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    std::future<int32_t> orch_future;
    auto orch_guard = launch_orch_async(orch_future, &orch_tid);
    ASSERT_EQ(poll_ready.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    {
        std::lock_guard<std::mutex> lock(mu);
        EXPECT_EQ(sched0_cores.size(), 18u);
        EXPECT_EQ(batches.load(), 1);
        EXPECT_TRUE(orch_batches.empty());
    }
    allow_remaining_schedulers.set_value();
    proceed_guard.set = true;

    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(orch_future.get(), 0);
    EXPECT_EQ(context->retirement_error(), 0);
    EXPECT_EQ(batches.load(), 4);
    ASSERT_EQ(orch_batches.size(), 1u);
    std::vector<int32_t> sorted_orch = orch_batches[0];
    std::sort(sorted_orch.begin(), sorted_orch.end());
    EXPECT_EQ(sorted_orch, expected_donated);
    for (bool wc : observed_wave_closes)
        EXPECT_TRUE(wc);
    assert_retired_once();
    EXPECT_EQ(TmrPeer::released_clean_count(*context), kTotalCores);
    EXPECT_TRUE(context->active_workers_clean_invalidated());

    std::set<const void *> unique_ptrs(invalidated_ptrs.begin(), invalidated_ptrs.end());
    EXPECT_EQ(invalidated_ptrs.size(), static_cast<size_t>(kTotalCores) * 2u);
    EXPECT_EQ(unique_ptrs.size(), static_cast<size_t>(kTotalCores) * 2u);
}

TEST_F(CoopRetirement72, DisabledForSerialSubChipAndPreBindFallbacks) {
    setup_run(4, 3, kTotalCores, true);
    EXPECT_FALSE(TmrPeer::orch_retire_assist(*context));
    EXPECT_EQ(context->shutdown(3, runtime.get()), 0);

    setup_run(4, 3, 36, false);
    EXPECT_FALSE(TmrPeer::orch_retire_assist(*context));
    EXPECT_EQ(context->shutdown(3, runtime.get()), 0);

    setup_run(2, 1, 36, false);
    EXPECT_FALSE(TmrPeer::orch_retire_assist(*context));
    handshake_schedulers(1);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    assert_retired_once(36);
    context->deinit();

    setup_run(3, 2, kTotalCores, false);
    EXPECT_FALSE(TmrPeer::orch_retire_assist(*context));
    handshake_schedulers(2);
    EXPECT_EQ(TmrPeer::tracker_core_num(*context, 0), 36);
    EXPECT_EQ(TmrPeer::tracker_core_num(*context, 1), 36);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    assert_retired_once();
    EXPECT_TRUE(context->active_workers_clean_invalidated());
    context->deinit();

    // Pre-runtime failure (runtime_bound == false) falls back to full 24-core per-scheduler retirement.
    setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/false, /*runtime_bound=*/false);
    handshake_schedulers(3);
    ASSERT_TRUE(TmrPeer::orch_retire_assist(*context));
    std::mutex mu;
    std::vector<std::pair<int, size_t>> counts;
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
        EXPECT_FALSE(wave_close);
        std::lock_guard<std::mutex> lock(mu);
        counts.emplace_back(0, count);
    };
    for (int t = 3; t >= 0; --t)
        EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
    EXPECT_EQ(TmrPeer::sched_retire_ready_mask(*context), 0u);
    ASSERT_EQ(counts.size(), 3u);
    for (const auto &entry : counts)
        EXPECT_EQ(entry.second, 24u);
    assert_retired_once();
    EXPECT_TRUE(context->active_workers_clean_invalidated());
}

TEST_F(CoopRetirement72, EmergencyWhileAssistantWaitsAfterOneDonation) {
    handshake_schedulers(3);
    ASSERT_EQ(context->shutdown(0, runtime.get()), 0);
    ASSERT_EQ(TmrPeer::sched_retire_ready_mask(*context), 1u);
    ASSERT_EQ(TmrPeer::released_clean_count(*context), 18);

    // The first clock read starts the budget. The next is inside the wait loop.
    std::promise<void> waiting, resume;
    auto proceed = resume.get_future();
    std::atomic<int> reads{0};
    on_sys_cnt = [&]() -> uint64_t {
        if (++reads == 2) {
            waiting.set_value();
            EXPECT_EQ(proceed.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        }
        return 1000;
    };
    on_retire_batch = [](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
        EXPECT_FALSE(wave_close);
        EXPECT_EQ(count, 54u);
    };
    std::future<int32_t> orch_future;
    auto guard = launch_orch_async(orch_future);
    ASSERT_EQ(waiting.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready);
    TmrPeer::emergency(*context, runtime.get());
    resume.set_value();
    ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(orch_future.get(), 0);
    EXPECT_EQ(TmrPeer::sched_retire_ready_mask(*context), 1u | TmrPeer::aborted_bit());
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
    EXPECT_EQ(batches.load(), 2);
    assert_retired_once();
}

TEST_F(CoopRetirement72, AbortAndErrorPathsFallBackSafelyWithoutDeadlockOrOrphans) {
    // A handshake failure closes donation before the first scheduler exits.
    {
        handshake_schedulers(3);
        TmrPeer::set_handshake_failed(*context, true);
        EXPECT_EQ(context->shutdown(3, runtime.get()), 0);
        EXPECT_NE(TmrPeer::sched_retire_ready_mask(*context) & TmrPeer::aborted_bit(), 0u);
        std::vector<size_t> batch_sizes;
        on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
            EXPECT_FALSE(wave_close);
            batch_sizes.push_back(count);
        };
        for (int t = 0; t < 3; ++t)
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        ASSERT_EQ(batch_sizes.size(), 3u);
        for (size_t sz : batch_sizes)
            EXPECT_EQ(sz, 24u);
        assert_retired_once();
        context->deinit();

        // Scheduler 0 already donated before straggler handle_assist_abort adopts bit 0.
        setup_run(4, 3, kTotalCores, false);
        handshake_schedulers(3);
        TmrPeer::set_sched_ready_bit(*context, 0);
        uint32_t adopted_mask = 0;
        int32_t rc = 0;
        batch_sizes.clear();
        TmrPeer::handle_assist_abort_call(*context, runtime.get(), adopted_mask, rc);
        EXPECT_EQ(rc, 0);
        EXPECT_EQ(adopted_mask, 1u);
        EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
        ASSERT_EQ(batch_sizes.size(), 2u);
        EXPECT_EQ(batch_sizes[0], 6u);
        EXPECT_EQ(batch_sizes[1], 24u);
        on_retire_batch = nullptr;
        context->deinit();
    }

    // Either shared error interrupts the wait without a watchdog timeout.
    struct SysCntResetGuard {
        ~SysCntResetGuard() { on_sys_cnt = nullptr; }
    } sys_cnt_guard;
    for (bool use_orch_error : {false, true}) {
        setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/true, /*runtime_bound=*/true);
        handshake_schedulers(3);
        std::atomic<int> clock_calls{0};
        on_sys_cnt = [&]() -> uint64_t {
            if (clock_calls.fetch_add(1, std::memory_order_acq_rel) + 1 == 2) {
                const int32_t err =
                    use_orch_error ? SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT : SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
                if (use_orch_error) {
                    header->orch_error_code.store(err, std::memory_order_release);
                } else {
                    header->sched_error_code.store(err, std::memory_order_release);
                }
            }
            return 1000ULL;
        };

        std::future<int32_t> orch_future;
        auto orch_guard = launch_orch_async(orch_future);
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), 0);
        EXPECT_EQ(clock_calls.load(std::memory_order_acquire), 2);
        on_sys_cnt = nullptr;

        std::vector<int32_t> late_counts;
        on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
            EXPECT_FALSE(wave_close);
            late_counts.push_back(static_cast<int32_t>(count));
        };
        for (int t = 0; t < 3; ++t)
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        on_retire_batch = nullptr;
        ASSERT_EQ(late_counts.size(), 3u);
        for (int32_t c : late_counts)
            EXPECT_EQ(c, 24);
        assert_retired_once();
        EXPECT_TRUE(context->active_workers_clean_invalidated());
        context->deinit();
    }

    // A clean exit makes wave close available to every retirement owner.
    {
        setup_run(4, 3, kTotalCores, false, /*clean_dispatch=*/false);
        handshake_schedulers(3);
        context->on_orchestration_done(runtime.get(), rt.get(), 3, 0);

        int32_t task_count = -1;
        EXPECT_EQ(
            TmrPeer::handle_orchestrator_exit_call(*context, 0, header.get(), runtime.get(), task_count),
            LoopAction::BREAK_LOOP
        );
        EXPECT_TRUE(context->is_completed());
        on_retire_batch = [&](const AicoreExitTarget *, size_t, const bool *, bool wave_close) {
            EXPECT_TRUE(wave_close);
        };
        std::future<int32_t> orch_future;
        auto orch_guard = launch_orch_async(orch_future);
        for (int t = 0; t < 3; ++t)
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), 0);
        on_retire_batch = nullptr;
        context->deinit();
    }
}

TEST_F(CoopRetirement72, EmergencyCannotReclaimFourInFlightBatches) {
    handshake_schedulers(3);
    std::promise<void> all_claimed, resume;
    auto proceed = resume.get_future().share();
    std::atomic<int> claimed{0};
    on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
        EXPECT_TRUE(wave_close);
        EXPECT_EQ(count, 18u);
        if (++claimed == 4) all_claimed.set_value();
        EXPECT_EQ(proceed.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    };
    std::vector<std::thread> participants;
    for (int t = 0; t < 4; ++t) {
        participants.emplace_back([&, t] {
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        });
    }
    EXPECT_EQ(all_claimed.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(TmrPeer::released_clean_count(*context), 0);
    TmrPeer::emergency(*context, runtime.get());
    resume.set_value();
    for (auto &th : participants)
        th.join();
    EXPECT_EQ(batches.load(), 4);
    EXPECT_EQ(TmrPeer::released_clean_count(*context), kTotalCores);
    assert_retired_once();
}

TEST_F(CoopRetirement72, SilentDonatedCoreAbortsAndCoversLateSchedulersCleanly) {
    // Part A: full 3-scheduler donation with a silent donated core in batch 18.
    {
        handshake_schedulers(3);
        silent_core_id = TmrPeer::tracker_core_ids(*context, 0)[18];
        std::atomic<std::thread::id> orch_tid{};
        std::vector<size_t> orch_counts;
        on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool) {
            if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) orch_counts.push_back(count);
        };
        std::future<int32_t> orch_future;
        auto orch_guard = launch_orch_async(orch_future, &orch_tid);
        for (int t = 0; t < 3; ++t) {
            const int32_t s_rc = context->shutdown(t, runtime.get());
            EXPECT_TRUE(s_rc == 0 || (t == 2 && s_rc == -1));
        }
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), -1);
        on_retire_batch = nullptr;
        EXPECT_EQ(orch_counts, (std::vector<size_t>{18u}));
        EXPECT_EQ(context->retirement_error(), -1);
        EXPECT_NE(TmrPeer::sched_retire_ready_mask(*context) & TmrPeer::aborted_bit(), 0U);
        assert_retired_once(kTotalCores, silent_core_id, /*expect_sent_on_unclosed=*/true);
        EXPECT_FALSE(context->active_workers_clean_invalidated());
        context->deinit();
    }

    // Part B: partial donation before abort; stragglers retire in non-wave 6-core abort batch, late schedulers take 24.
    {
        setup_run(4, 3, kTotalCores, false);
        handshake_schedulers(3);
        silent_core_id = TmrPeer::tracker_core_ids(*context, 0)[18];
        EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
        TmrPeer::set_handshake_failed(*context, true);
        std::vector<size_t> orch_and_late_counts;
        std::vector<bool> late_waves;
        on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
            orch_and_late_counts.push_back(count);
            late_waves.push_back(wave_close);
        };
        EXPECT_EQ(context->shutdown(3, runtime.get()), -1);
        EXPECT_EQ(context->shutdown(1, runtime.get()), -1);
        EXPECT_EQ(context->shutdown(2, runtime.get()), -1);
        on_retire_batch = nullptr;

        EXPECT_EQ(orch_and_late_counts, (std::vector<size_t>{6u, 24u, 24u}));
        EXPECT_EQ(late_waves, (std::vector<bool>{false, false, false}));
        assert_retired_once(kTotalCores, silent_core_id, /*expect_sent_on_unclosed=*/true);
        EXPECT_FALSE(context->active_workers_clean_invalidated());
    }
}

TEST_F(CoopRetirement72, AssistantWatchdogExtendsOnProgressAndFallsBackOnStall) {
    struct Guard {
        ~Guard() {
            set_scheduler_timeout_ms(0);
            on_sys_cnt = nullptr;
        }
    } guard;
    set_scheduler_timeout_ms(10);

    // Part A: S0 donates 6, then missing S1/S2 hit watchdog timeout without latching an error.
    {
        handshake_schedulers(3);
        EXPECT_EQ(context->shutdown(0, runtime.get()), 0);
        std::future<int32_t> orch_future;
        auto orch_guard = launch_orch_async(orch_future);
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), 0);
        EXPECT_EQ(context->retirement_error(), 0);
        EXPECT_NE(TmrPeer::sched_retire_ready_mask(*context) & TmrPeer::aborted_bit(), 0U);
        EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
        EXPECT_EQ(context->shutdown(2, runtime.get()), 0);
        assert_retired_once();
        EXPECT_TRUE(context->active_workers_clean_invalidated());
        context->deinit();
    }

    // Part B: completed_tasks_ progress renews watchdog deadline across kT2 > kT0 + kBudget.
    {
        setup_run(4, 3, kTotalCores, false);
        handshake_schedulers(3);
        constexpr uint64_t kBudget = 10ULL * (PLATFORM_PROF_SYS_CNT_FREQ / 1000);
        constexpr uint64_t kT0 = 1000ULL;
        constexpr uint64_t kT1 = kT0 + (kBudget * 3ULL) / 4ULL;
        constexpr uint64_t kT2 = kT0 + kBudget + (kBudget / 4ULL);
        constexpr uint64_t kT3 = kT1 + kBudget + 1ULL;
        std::atomic<int> calls{0};
        bool aborted_at_t3 = true;
        on_sys_cnt = [&]() -> uint64_t {
            const int c = calls.fetch_add(1, std::memory_order_relaxed) + 1;
            if (c == 1) return kT0;
            if (c == 2) {
                TmrPeer::set_completed_tasks(*context, 1);
                return kT1;
            }
            if (c == 3) return kT2;
            aborted_at_t3 = (TmrPeer::sched_retire_ready_mask(*context) & TmrPeer::aborted_bit()) != 0U;
            return kT3;
        };
        std::future<int32_t> orch_future;
        auto orch_guard = launch_orch_async(orch_future);
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), 0);
        on_sys_cnt = nullptr;
        EXPECT_EQ(calls.load(std::memory_order_relaxed), 4);
        EXPECT_FALSE(aborted_at_t3);
        for (int t = 0; t < 3; ++t)
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        assert_retired_once();
        EXPECT_TRUE(context->active_workers_clean_invalidated());
    }
}

TEST_F(CoopRetirement72, DonatedBatchClosesPublicationsAndIsolatesPausedWriter) {
    // Part A: publish/doorbell succeed before shutdown and are rejected after donated close.
    {
        handshake_schedulers(3);
        const int32_t donated_core = TmrPeer::tracker_core_ids(*context, 0)[18];
        const auto prepared = TmrPeer::prepare_token(donated_core);
        const uint64_t reg_addr = reinterpret_cast<uint64_t>(&data_main) - reg_offset(RegId::DATA_MAIN_BASE);

        data_main = 0;
        EXPECT_TRUE(TmrPeer::publish(*context, prepared));
        EXPECT_TRUE(rt->scheduler.ring_one_doorbell(donated_core, reg_addr, 17));
        EXPECT_EQ(data_main, (17ULL << 32) | 17);

        std::future<int32_t> orch_future;
        auto orch_guard = launch_orch_async(orch_future);
        for (int t = 0; t < 3; ++t)
            EXPECT_EQ(context->shutdown(t, runtime.get()), 0);
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), 0);

        data_main = AICORE_EXIT_SIGNAL;
        EXPECT_FALSE(TmrPeer::publish(*context, prepared));
        EXPECT_FALSE(rt->scheduler.ring_one_doorbell(donated_core, reg_addr, 17));
        EXPECT_EQ(data_main, AICORE_EXIT_SIGNAL);
        EXPECT_TRUE(context->active_workers_clean_invalidated());
        context->deinit();
    }

    // Part B: paused CorePublication writer on donated core keeps ClosedGroup::ready gating and isolates healthy peers.
    {
        setup_run(4, 3, kTotalCores, false);
        handshake_schedulers(3);
        const int32_t paused_core = TmrPeer::tracker_core_ids(*context, 0)[18];
        std::promise<void> entered, resume;
        auto writer = std::async(std::launch::async, [&] {
            return TmrPeer::pause_core_batch(*context, paused_core, 0, entered, resume);
        });
        struct WriterGuard {
            std::promise<void> *p;
            std::future<bool> *w;
            bool released = false;
            ~WriterGuard() {
                if (!released && p) p->set_value();
                if (w && w->valid()) w->wait();
            }
        } writer_guard{&resume, &writer, false};
        ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready);

        std::mutex mu;
        std::atomic<std::thread::id> orch_tid{};
        std::vector<std::pair<size_t, bool>> orch_batches;
        on_retire_batch = [&](const AicoreExitTarget *, size_t count, const bool *, bool wave_close) {
            if (std::this_thread::get_id() == orch_tid.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lock(mu);
                orch_batches.emplace_back(count, wave_close);
            }
        };
        std::future<int32_t> orch_future;
        auto orch_guard = launch_orch_async(orch_future, &orch_tid);
        for (int t = 0; t < 3; ++t) {
            const int32_t s_rc = context->shutdown(t, runtime.get());
            EXPECT_TRUE(s_rc == 0 || (t == 2 && s_rc == -1));
        }
        ASSERT_EQ(orch_future.wait_for(std::chrono::seconds(3)), std::future_status::ready);
        EXPECT_EQ(orch_future.get(), -1);
        resume.set_value();
        writer_guard.released = true;
        EXPECT_TRUE(writer.get());
        on_retire_batch = nullptr;
        ASSERT_EQ(orch_batches.size(), 1u);
        EXPECT_EQ(orch_batches[0], (std::pair<size_t, bool>{18u, false}));
        assert_retired_once(kTotalCores, paused_core);
        EXPECT_FALSE(context->active_workers_clean_invalidated());
    }
}
