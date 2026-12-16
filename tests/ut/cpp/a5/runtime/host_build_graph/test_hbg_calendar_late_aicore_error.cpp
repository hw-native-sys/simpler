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
// What a5 host_build_graph's resident executor publishes when the AICore claims
// its error late.
//
// A lane claims `lane_error` after the supervisor stops watching, then
// acknowledges exit normally. The
// AICPU's shutdown succeeds, every participant's rc is zero, every participant
// claims the audited path, and the shared header is the only place that error
// can still land.
//
// These cases call `AicpuExecutor::snapshot_run_terminal` and
// `AicpuExecutor::handoff_run_terminal` **themselves**, on a real executor, and
// read the record out of a host region. So they cover the call site, not only
// the rule it calls: reverting the finalizer to a bare header read fails the
// first case.
//
// The executor's struct is defined in its own translation unit, so this test
// compiles that unit directly. The terminal tests enter the finalizer with
// the state a finished run leaves behind. The bootstrap test drives init()
// with simulated registers. FailedInitBarrier holds back the last participant
// until the first has returned from the timed wait.
#include "aicpu/aicpu_device_config.h"
#include "common/host_build_graph/hbg_urma_shutdown_fixture.h"
#include "common/native_invocation_evidence.h"
#include "host_build_graph/shared_memory.h"
#include "scheduler/wire_types.h"
#include "aicpu_executor.cpp"  // NOLINT(bugprone-suspicious-include): drives the executor in its own TU

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>

namespace {

thread_local bool g_is_non_leader_peer = false;

struct ClockHookState {
    std::function<uint64_t()> failed_init_clock;
    std::atomic<bool> enabled{false};
    std::atomic<uint64_t> extra_ticks{0};
    AicpuExecutor *executor{nullptr};
    std::mutex mu;
    std::condition_variable cv;
    uint32_t leader_wait_samples{0};
    bool paused_once{false};
    bool non_leader_paused{false};
    bool release_non_leader{false};
} g_clock_hook;

}  // namespace

uint64_t get_sys_cnt_aicpu() {
    if (g_clock_hook.failed_init_clock) return g_clock_hook.failed_init_clock();
    if (g_clock_hook.enabled.load(std::memory_order_acquire) && g_clock_hook.executor != nullptr &&
        g_clock_hook.executor->hs_arrived_.load(std::memory_order_acquire) >= 2 &&
        !g_clock_hook.executor->hs_config_done_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(g_clock_hook.mu);
        if (g_is_non_leader_peer) {
            if (!g_clock_hook.paused_once) {
                g_clock_hook.paused_once = true;
                g_clock_hook.non_leader_paused = true;
                g_clock_hook.cv.notify_all();
                g_clock_hook.cv.wait(lk, [] {
                    return g_clock_hook.release_non_leader;
                });
            }
        } else {
            ++g_clock_hook.leader_wait_samples;
            g_clock_hook.cv.notify_all();
        }
    }
    const auto now = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
    constexpr uint64_t kNsPerSec = std::nano::den;
    const uint64_t base = (elapsed_ns / kNsPerSec) * PLATFORM_PROF_SYS_CNT_FREQ +
                          ((elapsed_ns % kNsPerSec) * PLATFORM_PROF_SYS_CNT_FREQ) / kNsPerSec;
    return base + g_clock_hook.extra_ticks.load(std::memory_order_acquire);
}

int32_t platform_aicpu_affinity_thread_idx() { return -1; }

class AicoreLifecycleTestPeer {
public:
    static void seed_retired(AicoreLifecycle &lifecycle, int32_t cores) {
        lifecycle.core_count_ = cores;
        lifecycle.retired_core_count_.store(cores, std::memory_order_release);
    }
};

namespace {

/** A finished calendar run: one participant, the audited path claimed, nothing failed. */
class CalendarFinalizer : public ::testing::Test {
protected:
    void SetUp() override { begin_run(1, reinterpret_cast<uint64_t>(&result_storage)); }

    void begin_run(int32_t participants, uint64_t private_result) {
        runtime.set_worker_count(8);
        runtime.set_gm_sm_ptr(&header_storage);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&run_control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        executor.aicpu_thread_num_ = participants;
        executor.normal_path_claims_.store(participants);
        ASSERT_EQ(aicpu_begin_native_invocation(participants, private_result), 0);
    }

    std::atomic<int32_t> &header() { return header_storage.sched_error_code; }

    /** Model a lane reporting its timeout after the supervisor stopped watching. */
    bool report_late_lane_timeout() {
        if (run_control.lane_error != 0) return false;
        run_control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
        return true;
    }

    /** The finalizer, then the cleanup owner's commit — both the executor's own. */
    DeviceRunTerminal finalize_and_publish(bool cores_retired = true) {
        executor.snapshot_run_terminal(&runtime, cores_retired);
        executor.handoff_run_terminal();
        aicpu_finish_native_invocation(0, 0);
        return device_run_result_terminal(region);
    }

    SharedMemoryHeader header_storage{};
    simpler::percounter::PercounterControl run_control{};
    alignas(32) uint32_t lifecycle{};
    NativeInvocationResultStorage result_storage{};
    DeviceRunResultRegion &region{result_storage.result};
    Runtime runtime{};
    AicpuExecutor executor{};
};

// The case the fold exists for. Without it the finalizer reads a clean header
// and publishes Ok for a run the AICore recorded a timeout against.
TEST_F(CalendarFinalizer, AnErrorClaimedAfterTheSupervisorsReadStillDecidesTheRun) {
    ASSERT_TRUE(report_late_lane_timeout());
    ASSERT_EQ(header().load(), SIMPLER_ERROR_NONE) << "nothing has folded it yet";

    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
}

// Settling is not a licence to invent: a control the AICore left clean still
// publishes the success every participant claimed.
TEST_F(CalendarFinalizer, ACleanControlPublishesTheSuccessItClaimed) {
    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Succeeded);
    EXPECT_EQ(terminal.code, 0);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE) << "no write on a clean path";
}

// First-wins: an error already latched keeps its own code, so a late timeout
// cannot relabel the failure the run actually had.
TEST_F(CalendarFinalizer, AnEarlierHeaderErrorKeepsPrecedence) {
    header().store(SIMPLER_ERROR_INVALID_ARGS);
    ASSERT_TRUE(report_late_lane_timeout());

    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(header().load(), SIMPLER_ERROR_INVALID_ARGS) << "the first error owns the slot";
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
}

// A participant's own failure stays the run's business result; settling a clean
// control gives the header no new precedence over it.
TEST_F(CalendarFinalizer, AParticipantFailureIsNotReplacedBySettling) {
    executor.terminal_.record_participant(/*run_rc=*/-1, /*shutdown_rc=*/0);

    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -1);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::ThreadRc);
}

// A participant that never claimed the audited path withholds the success, and
// settling does not supply one.
TEST_F(CalendarFinalizer, AnUnclaimedAuditedPathPublishesNothing) {
    executor.normal_path_claims_.store(0);

    executor.snapshot_run_terminal(&runtime, /*cores_retired=*/true);
    executor.handoff_run_terminal();
    aicpu_finish_native_invocation(0, 0);

    EXPECT_EQ(region.verdict, static_cast<uint32_t>(DeviceRunVerdict::None)) << "no record to publish";
    EXPECT_EQ(device_run_result_terminal(region).state, DeviceRunTerminalState::Undecided);
}

// A run whose cores did not prove they stopped did not finish the audited path,
// whatever every participant returned. The record is still published — the host
// reading no verdict at all is worse than reading a failure — but it cannot be
// the success a proved run gets.
TEST_F(CalendarFinalizer, AnUnprovedStopCannotPublishTheSuccessItsParticipantsClaimed) {
    const DeviceRunTerminal terminal = finalize_and_publish(/*cores_retired=*/false);

    EXPECT_NE(terminal.state, DeviceRunTerminalState::Succeeded)
        << "a run that could not prove its cores stopped published a success";
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE) << "no write on a clean path";
}

// Ordinary eager execution has no private result region. Its cold calendar
// sample still needs the terminal decision from all platform callbacks.
class CalendarEagerSample : public CalendarFinalizer {
protected:
    void SetUp() override { begin_run(2, /*private_result=*/0); }

    void handoff_success(bool requested = true) {
        if (requested) aicpu_arm_success_flag(&run_control.calendar_sample_complete);
        executor.snapshot_run_terminal(&runtime, /*cores_retired=*/true);
        executor.handoff_run_terminal();
    }
};

TEST_F(CalendarEagerSample, LastSuccessfulCallbackConfirmsSampleWithoutPrivateResult) {
    handoff_success();
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);

    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_complete, 1u);
}

TEST_F(CalendarEagerSample, ReplayedSampleCannotInheritPreviousSuccess) {
    handoff_success();
    ASSERT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    ASSERT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    ASSERT_EQ(run_control.calendar_sample_complete, 1u);

    begin_run(2, /*private_result=*/0);
    handoff_success();
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, -57), -57);
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);
}

TEST_F(CalendarEagerSample, LatePlatformErrorPreventsPublishingSuccessfulRuntimeSample) {
    handoff_success();
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);

    constexpr int32_t platform_error = -57;
    EXPECT_EQ(aicpu_finish_native_invocation(1, platform_error), platform_error);
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);
}

TEST_F(CalendarEagerSample, UnrequestedSampleHasNoCompletion) {
    handoff_success(false);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);
}

TEST_F(CalendarEagerSample, NextRunWithoutARequestCannotConfirmThePreviousSample) {
    handoff_success();
    ASSERT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    ASSERT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    ASSERT_EQ(run_control.calendar_sample_complete, 1u);

    // The owner has consumed the first sample. A later invocation has no request.
    run_control.calendar_sample_complete = 0;
    begin_run(2, /*private_result=*/0);
    handoff_success(false);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_complete, 0u);
}

struct alignas(128) CalendarGraphMockImage {
    static constexpr int32_t kWorkers = 6;
    simpler::percounter::PercounterControl control{};
    uint32_t sink_index{0};
    simpler::percounter::PercounterGraphInvocation invocations[2]{};
    simpler::percounter::PercounterGraphTemplate graph_template{1};
    simpler::percounter::PercounterGraphPrepare prepare{};
    alignas(128) simpler::percounter::CalendarRangeHeader calendar{};
    simpler::percounter::CalendarLane lanes[kWorkers]{};
    uint32_t worker_indices[kWorkers + 1]{};
    uint32_t graph_order[2]{0, 1};
    uint64_t notify_slot{0};
    alignas(64) simpler::percounter::CalendarExecutionRow rows[kWorkers]{};
    alignas(ChipTaskStorage) uint64_t dummy_storage{0};
    uint64_t dummy_callable{0x1000};

    void init(uint32_t workers, uint32_t graphs, uint32_t *progress_word) {
        const uint64_t cal = offsetof(CalendarGraphMockImage, calendar);
        notify_slot = calendar.progress_notify = reinterpret_cast<uint64_t>(progress_word);
        calendar.worker_count = workers;
        calendar.lanes_offset = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, lanes) - cal);
        calendar.worker_index_offset = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, worker_indices) - cal);
        calendar.graph_order_offset = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, graph_order) - cal);
        calendar.notify_slots_offset = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, notify_slot) - cal);
        calendar.notify_slots_count = 1;
        calendar.source_bytes = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, rows) - cal);
        calendar.execution_bytes = static_cast<uint32_t>(sizeof(CalendarGraphMockImage) - cal);
        for (uint32_t w = 0; w < workers; ++w)
            lanes[w].rows_offset =
                static_cast<uint32_t>(offsetof(CalendarGraphMockImage, rows) + w * sizeof(rows[0]) - cal);
        for (uint32_t g = 0; g < graphs; ++g)
            invocations[g] = {offsetof(CalendarGraphMockImage, graph_template), 0, 1 + g, 1, 0, 0, 0, 0};
        control.task_count = 2 + graphs;
        control.table_task_count = 2;
        control.sink_count = 1;
        control.sinks_offset = offsetof(CalendarGraphMockImage, sink_index);
        control.graph_invocation_count = graphs;
        control.graph_invocations_offset = offsetof(CalendarGraphMockImage, invocations);
        control.graph_prepare_offset = offsetof(CalendarGraphMockImage, prepare);
        control.calendar_offset = cal;
        control.image_bytes = sizeof(CalendarGraphMockImage);
        control.graph_storage_address = reinterpret_cast<uint64_t>(&dummy_storage);
        control.graph_storage_count = 1;
        control.callable_addresses_address = reinterpret_cast<uint64_t>(&dummy_callable);
        control.callable_addresses_count = 1;
    }
};

TEST_F(CalendarFinalizer, GraphPrepareErrorSettlesOnlyWhenInitialized) {
    for (const bool initialized : {false, true}) {
        header().store(SIMPLER_ERROR_NONE);
        executor.reset_entry_state();
        begin_run(1, reinterpret_cast<uint64_t>(&result_storage));
        CalendarGraphMockImage image{};
        uint32_t progress_word = 0;
        image.init(3, 1, &progress_word);
        if (initialized) {
            simpler::percounter::reset_calendar_graph_prepare_counters(image.prepare, 0);
            simpler::percounter::calendar_prepare_fail(
                &image.control, image.prepare, 2, SchedulerGraphResult::ASYNC_COMPLETION_INVALID
            );
        } else {
            image.prepare.error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
            image.prepare.error_claim = 1;
        }
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        executor.graph_prepare_initialized_.store(initialized, std::memory_order_release);
        const int32_t expected = initialized ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_INVALID_ARGS;
        EXPECT_EQ(executor.finish_failed_init(&runtime, /*shutdown_rc=*/0), -expected);
        aicpu_finish_native_invocation(0, 0);
        EXPECT_EQ(header().load(), expected);
        EXPECT_EQ(device_run_result_terminal(region).code, -expected);
    }
}

TEST_F(CalendarFinalizer, SupervisorWaitsForRegistrationsOnlyOnDeferredCalendars) {
    for (bool deferred : {false, true}) {
        SCOPED_TRACE(deferred);
        CalendarGraphMockImage sup{};
        uint32_t progress_word = 0;
        sup.init(6, 0, &progress_word);
        sup.calendar.has_deferred_tasks = deferred;
        // Poison the unused counters on the synchronous path to expose accidental polling.
        sup.control.async_registered = 1;
        runtime.set_worker_count(6);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&sup.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        uint32_t visits = 0;
        const auto service = [&] {
            ++visits;
            if (visits == 64) progress_word = 6;
            if (visits == 66) sup.control.async_settled = 1;
            return false;
        };
        EXPECT_EQ(simpler::percounter::percounter_supervise(&runtime, SCHEDULER_TIMEOUT_CYCLES, 2, 1, service), 0);
        EXPECT_EQ(visits, deferred ? 67U : 65U);
    }
}

TEST_F(CalendarFinalizer, SupervisorLaneErrorAbortsPendingGraphGatesAndPreservesLaneError) {
    CalendarGraphMockImage sup{};
    uint32_t progress_word = 0;
    sup.init(6, 2, &progress_word);
    sup.control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID);
    simpler::percounter::reset_calendar_graph_prepare_counters(
        sup.prepare, simpler::percounter::calendar_full_lane_cut(sup.calendar)
    );
    sup.invocations[0].prep_state = simpler::percounter::PERCOUNTER_GRAPH_PREP_MATERIALIZED;
    sup.prepare.published_step = sup.prepare.next_bind_step = 1;
    sup.prepare.next_localize_step = 2;
    runtime.set_worker_count(6);
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&sup.control),
        reinterpret_cast<uint64_t>(&lifecycle)
    );
    executor.graph_prepare_initialized_.store(true, std::memory_order_release);
    EXPECT_EQ(
        simpler::percounter::percounter_supervise(
            &runtime, SCHEDULER_TIMEOUT_CYCLES, 2, 1,
            [] {
                return false;
            }
        ),
        -SIMPLER_ERROR_ASYNC_COMPLETION_INVALID
    );
    EXPECT_EQ(sup.prepare.aborted, 1u);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    for (uint32_t c = 0; c < SCHEDULER_CLUSTER_CAPACITY; ++c)
        EXPECT_EQ(
            sup.prepare.cluster_ready[c].state,
            (uint64_t{1} << simpler::percounter::PERCOUNTER_GRAPH_READY_STEP_SHIFT) |
                simpler::percounter::PERCOUNTER_GRAPH_READY_FAILED
        );
}

TEST_F(CalendarFinalizer, DelayedNonLeaderPastEarlyBootstrapTimeoutExitsWithoutPublishingStart) {
    constexpr int32_t kWorkers = 3;
    CalendarGraphMockImage image{};
    uint32_t progress_word = 0;
    image.init(kWorkers, 1, &progress_word);
    image.control.calendar_sample_armed = 1;
    image.control.calendar_sample_complete = 1;  // Prior execution of the same image.

    alignas(64) std::array<std::array<uint8_t, SIM_REG_TOTAL_SIZE>, kWorkers> core_regs{};
    std::array<uint64_t, PLATFORM_MAX_CORES> reg_ptrs{};
    for (int32_t w = 0; w < kWorkers; ++w)
        reg_ptrs[w] = reinterpret_cast<uint64_t>(core_regs[w].data());
    set_platform_regs(reinterpret_cast<uint64_t>(reg_ptrs.data()));

    begin_run(/*participants=*/2, reinterpret_cast<uint64_t>(&result_storage));
    runtime.set_worker_count(kWorkers);
    runtime.dev.aicpu_thread_num = 2;
    lifecycle = 0;
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&image.control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(image.control.rejected_exit)
    );
    for (int32_t w = 0; w < kWorkers; ++w) {
        auto &hs = runtime.get_workers()[w];
        hs = {};
        hs.physical_core_id = static_cast<uint32_t>(w);
        hs.core_type = w == 0 ? CoreType::AIC : CoreType::AIV;
        hs.aicore_done = 1;
    }

    std::atomic<bool> stop_ack{false};
    std::atomic<bool> saw_start{false};
    std::thread responder([&] {
        while (!stop_ack.load(std::memory_order_acquire)) {
            const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
            if (word != 0 && (word & AICORE_LIFECYCLE_EXIT_BIT) == 0) saw_start.store(true, std::memory_order_release);
            for (int32_t w = 0; w < kWorkers; ++w) {
                const uint32_t req = __atomic_load_n(&runtime.get_teardown_gates()[w].exit_request, __ATOMIC_ACQUIRE);
                if (req != 0 && read_reg(reg_ptrs[w], RegId::COND) != req) write_reg(reg_ptrs[w], RegId::COND, req);
            }
            std::this_thread::yield();
        }
    });
    {
        std::lock_guard<std::mutex> lk(g_clock_hook.mu);
        g_clock_hook.executor = &executor;
        g_clock_hook.leader_wait_samples = 0;
        g_clock_hook.paused_once = g_clock_hook.non_leader_paused = g_clock_hook.release_non_leader = false;
        g_clock_hook.extra_ticks.store(0, std::memory_order_release);
        g_clock_hook.enabled.store(true, std::memory_order_release);
    }

    int32_t leader_rc = 0, peer_rc = 0;
    std::thread leader, peer;
    struct Guard {
        std::atomic<bool> &stop_flag;
        std::thread &t0, &t1, &tr;
        ~Guard() {
            {
                std::lock_guard<std::mutex> lk(g_clock_hook.mu);
                g_clock_hook.release_non_leader = true;
            }
            g_clock_hook.cv.notify_all();
            g_clock_hook.extra_ticks.fetch_add(SCHEDULER_TIMEOUT_CYCLES * 4ULL, std::memory_order_acq_rel);
            if (t0.joinable()) t0.join();
            if (t1.joinable()) t1.join();
            stop_flag.store(true, std::memory_order_release);
            if (tr.joinable()) tr.join();
            g_clock_hook.enabled.store(false, std::memory_order_release);
            g_clock_hook.extra_ticks.store(0, std::memory_order_release);
            set_platform_regs(0);
        }
    } guard{stop_ack, leader, peer, responder};

    leader = std::thread([&] {
        leader_rc = executor.init(&runtime);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!executor.hs_setup_done_.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    ASSERT_TRUE(executor.hs_setup_done_.load(std::memory_order_acquire));

    peer = std::thread([&] {
        g_is_non_leader_peer = true;
        peer_rc = executor.init(&runtime);
        g_is_non_leader_peer = false;
    });
    {
        std::unique_lock<std::mutex> lk(g_clock_hook.mu);
        ASSERT_TRUE(g_clock_hook.cv.wait_for(lk, std::chrono::seconds(3), [] {
            return g_clock_hook.non_leader_paused && g_clock_hook.leader_wait_samples >= 3;
        }));
    }
    g_clock_hook.extra_ticks.fetch_add(SCHEDULER_TIMEOUT_CYCLES + 1024ULL, std::memory_order_acq_rel);
    while (!executor.init_failed_.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    ASSERT_TRUE(executor.init_failed_.load(std::memory_order_acquire));

    {
        std::lock_guard<std::mutex> lk(g_clock_hook.mu);
        g_clock_hook.release_non_leader = true;
    }
    g_clock_hook.cv.notify_all();
    leader.join();
    peer.join();

    EXPECT_EQ(image.control.calendar_sample_complete, 0u);
    EXPECT_EQ(leader_rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(peer_rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_FALSE(saw_start.load(std::memory_order_acquire));
}

class FailedInitBarrier : public CalendarFinalizer {
protected:
    void SetUp() override {
        set_scheduler_timeout_ms(1);
        g_clock_hook.failed_init_clock = {};
    }

    void TearDown() override {
        g_clock_hook.failed_init_clock = {};
        set_scheduler_timeout_ms(0);
    }

    void run_non_last_timeout_case(bool with_urma) {
        constexpr uint64_t kUrmaEpoch = 0x5100'0000'0000'0007ULL;
        HbgUrmaShutdownQueueFixture urma_queue;

        begin_run(2, reinterpret_cast<uint64_t>(&result_storage));
        if (with_urma) {
            urma_queue.init(kUrmaEpoch);
            urma_queue.post();
            runtime.publish_scheduler_bootstrap(
                SCHEDULER_RUNTIME_MODE_CALENDAR, HbgUrmaShutdownQueueFixture::address(&urma_queue.image.control),
                HbgUrmaShutdownQueueFixture::address(&lifecycle)
            );
            AicoreLifecycleTestPeer::seed_retired(executor.aicore_lifecycle_, 1);
        }
        executor.init_failed_.store(true, std::memory_order_release);

        constexpr uint64_t kStartTicks = 1000;
        const uint64_t timeout_ticks = PLATFORM_PROF_SYS_CNT_FREQ / 1000;
        std::atomic<int> clock_calls{0};
        std::promise<void> entered_wait;
        std::shared_future<void> entered_wait_future = entered_wait.get_future().share();
        std::promise<void> release_timeout;
        std::shared_future<void> release_timeout_future = release_timeout.get_future().share();
        bool timeout_released = false;
        const auto release_waiter = [&] {
            if (!timeout_released) {
                timeout_released = true;
                release_timeout.set_value();
            }
        };

        g_clock_hook.failed_init_clock = [&]() -> uint64_t {
            const int call = clock_calls.fetch_add(1, std::memory_order_acq_rel);
            if (call == 0) return kStartTicks;
            if (call == 1) {
                entered_wait.set_value();
                release_timeout_future.wait();
            }
            return kStartTicks + timeout_ticks;
        };

        auto non_last = std::async(std::launch::async, [&] {
            return executor.finish_failed_init(&runtime, 0);
        });

        entered_wait_future.wait();
        EXPECT_EQ(region.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
        EXPECT_EQ(device_run_result_terminal(region).state, DeviceRunTerminalState::Undecided);
        EXPECT_TRUE(executor.init_failed_.load(std::memory_order_acquire));
        EXPECT_EQ(executor.aicpu_thread_num_, 2);
        EXPECT_EQ(executor.init_failure_arrived_.load(std::memory_order_acquire), 1);
        if (with_urma) {
            EXPECT_EQ(urma_queue.image.control.urma_drain.completed_epoch, 0u);
            EXPECT_EQ(urma_queue.image.control.urma_drain.state, UrmaDrainState::UNPROVEN);
            EXPECT_EQ(urma_queue.sq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_db, 0u);
        }

        release_waiter();
        const int32_t rc0 = non_last.get();
        EXPECT_EQ(rc0, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(aicpu_finish_native_invocation(0, rc0), 0);

        EXPECT_EQ(region.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
        EXPECT_EQ(device_run_result_terminal(region).state, DeviceRunTerminalState::Undecided);
        EXPECT_TRUE(executor.init_failed_.load(std::memory_order_acquire));
        EXPECT_EQ(executor.aicpu_thread_num_, 2);
        EXPECT_EQ(executor.init_failure_arrived_.load(std::memory_order_acquire), 1);
        if (with_urma) {
            EXPECT_EQ(urma_queue.image.control.urma_drain.completed_epoch, 0u);
            EXPECT_EQ(urma_queue.image.control.urma_drain.state, UrmaDrainState::UNPROVEN);
            EXPECT_EQ(urma_queue.sq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_db, 0u);
        }

        const int32_t rc1 = executor.finish_failed_init(&runtime, 0);
        EXPECT_EQ(rc1, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(aicpu_finish_native_invocation(1, rc1), rc1);

        EXPECT_FALSE(executor.init_failed_.load(std::memory_order_acquire));
        EXPECT_EQ(executor.aicpu_thread_num_, 0);
        EXPECT_EQ(executor.init_failure_arrived_.load(std::memory_order_acquire), 0);
        const DeviceRunTerminal terminal = device_run_result_terminal(region);
        EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
        EXPECT_EQ(terminal.code, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
        if (with_urma) {
            EXPECT_EQ(urma_queue.image.control.urma_drain.state, UrmaDrainState::READY);
            EXPECT_EQ(urma_queue.image.control.urma_drain.completed_epoch, kUrmaEpoch);
            EXPECT_EQ(urma_queue.sq_tail, 1u);
            EXPECT_EQ(urma_queue.cq_tail, 1u);
            EXPECT_EQ(urma_queue.cq_db, 1u);
        }
    }
};

TEST_F(FailedInitBarrier, RetirementBarrierPreservesEarlierErrorsAndCountsEachArrivalOnce) {
    uint64_t ticks = 0;
    g_clock_hook.failed_init_clock = [&] {
        return ticks += PLATFORM_PROF_SYS_CNT_FREQ / 1000;
    };
    runtime.set_gm_sm_ptr(&header_storage);
    std::atomic<int32_t> arrivals{0};
    EXPECT_EQ(join_retirement_barrier(&runtime, arrivals, 2, 0), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(arrivals.load(), 1);

    header().store(SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(join_retirement_barrier(&runtime, arrivals, 2, 0), 0);
    EXPECT_EQ(arrivals.load(), 2);
    std::atomic<int32_t> retired{0};
    EXPECT_EQ(join_retirement_barrier(&runtime, retired, 2, -SIMPLER_ERROR_INVALID_ARGS), -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(retired.load(), 1);
}

TEST_F(FailedInitBarrier, NonLastParticipantExitsBoundedlyWithoutUrmaBeforeLastArrival) {
    run_non_last_timeout_case(false);
}

TEST_F(FailedInitBarrier, NonLastParticipantExitsBoundedlyWithUrmaBeforeLastArrival) {
    run_non_last_timeout_case(true);
}

}  // namespace
