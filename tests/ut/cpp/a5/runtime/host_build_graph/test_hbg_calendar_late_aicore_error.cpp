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
// compiles that unit rather than duplicating anything from it. In the finalizer
// cases below, nothing runs `run()`, touches a register, or starts a thread:
// the finalizer is entered directly with the state a finished run leaves
// behind. The failed-init barrier cases below start one non-last participant
// thread via `std::async` to gate on the initialization timeout before the last
// participant arrives. That the production finalizer call sits inside the
// completion gate's finalizer — the all-participant boundary — is reviewed
// statically and is not what these cases establish.
#include "aicpu/aicpu_device_config.h"
#include "common/host_build_graph/hbg_urma_shutdown_fixture.h"
#include "common/native_invocation_evidence.h"
#include "host_build_graph/shared_memory.h"
#include "scheduler/wire_types.h"
#include "aicpu_executor.cpp"  // NOLINT(bugprone-suspicious-include): drives the executor in its own TU

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <string>

class AicoreLifecycleTestPeer {
public:
    static void seed_retired(AicoreLifecycle &lifecycle, int32_t cores) {
        lifecycle.core_count_ = cores;
        lifecycle.retired_core_count_.store(cores, std::memory_order_release);
    }
};

namespace {
std::function<uint64_t()> g_sys_cnt_hook;
}  // namespace

uint64_t get_sys_cnt_aicpu() {
    if (g_sys_cnt_hook) return g_sys_cnt_hook();
    static std::atomic<uint64_t> fallback_ticks{1};
    return fallback_ticks.fetch_add(1, std::memory_order_relaxed);
}
void write_reg(uint64_t, RegId, uint64_t) {}
uint64_t read_reg(uint64_t, RegId) { return 0; }

namespace {

constexpr uint64_t kEpoch = 0x5100'0000'0000'0007ULL;

/** A finished calendar run: one participant, the audited path claimed, nothing failed. */
class CalendarFinalizer : public ::testing::Test {
protected:
    void SetUp() override { begin_run(1, reinterpret_cast<uint64_t>(&result_storage), kEpoch); }

    void begin_run(int32_t participants, uint64_t private_result, uint64_t epoch) {
        runtime.set_worker_count(8);
        runtime.set_gm_sm_ptr(&header_storage);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&run_control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        executor.aicpu_thread_num_ = participants;
        executor.normal_path_claims_.store(participants);
        ASSERT_EQ(aicpu_begin_native_invocation(participants, private_result, epoch), 0);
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
        return device_run_result_terminal(region, kEpoch);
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

    EXPECT_EQ(region.published, 0u) << "no record to publish";
    EXPECT_EQ(device_run_result_terminal(region, kEpoch).state, DeviceRunTerminalState::Undecided);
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
    void SetUp() override { begin_run(2, /*private_result=*/0, kEpoch); }

    void handoff_success(uint64_t requested_epoch) {
        run_control.calendar_sample_epoch = requested_epoch;
        executor.snapshot_run_terminal(&runtime, /*cores_retired=*/true);
        executor.handoff_run_terminal();
    }
};

TEST_F(CalendarEagerSample, LastSuccessfulCallbackPublishesEpochWithoutPrivateResult) {
    handoff_success(kEpoch);
    EXPECT_EQ(run_control.calendar_sample_completed_epoch, 0u);

    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_completed_epoch, 0u);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_completed_epoch, kEpoch);
}

TEST_F(CalendarEagerSample, LatePlatformErrorPreventsPublishingSuccessfulRuntimeSample) {
    handoff_success(kEpoch);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_completed_epoch, 0u);

    constexpr int32_t platform_error = -57;
    EXPECT_EQ(aicpu_finish_native_invocation(1, platform_error), platform_error);
    EXPECT_EQ(run_control.calendar_sample_completed_epoch, 0u);
}

TEST_F(CalendarEagerSample, StaleRequestCannotPublishTheCurrentEpoch) {
    handoff_success(kEpoch - 1);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_completed_epoch, 0u);
}

TEST_F(CalendarEagerSample, NextRunWithoutARequestLeavesPreviousCompletionUntouched) {
    handoff_success(kEpoch);
    ASSERT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    ASSERT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    ASSERT_EQ(run_control.calendar_sample_completed_epoch, kEpoch);

    begin_run(2, /*private_result=*/0, kEpoch + 1);
    handoff_success(/*requested_epoch=*/0);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(run_control.calendar_sample_completed_epoch, kEpoch);
}

class FailedInitBarrier : public CalendarFinalizer {
protected:
    void SetUp() override {
        set_scheduler_timeout_ms(1);
        g_sys_cnt_hook = {};
    }

    void TearDown() override {
        g_sys_cnt_hook = {};
        set_scheduler_timeout_ms(0);
    }

    void run_non_last_timeout_case(bool with_urma) {
        HbgUrmaShutdownQueueFixture urma_queue;

        begin_run(2, reinterpret_cast<uint64_t>(&result_storage), kEpoch);
        if (with_urma) {
            urma_queue.init(kEpoch);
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

        g_sys_cnt_hook = [&]() -> uint64_t {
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
        EXPECT_EQ(region.published, 0u);
        EXPECT_EQ(device_run_result_terminal(region, kEpoch).state, DeviceRunTerminalState::Undecided);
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

        EXPECT_EQ(region.published, 0u);
        EXPECT_EQ(device_run_result_terminal(region, kEpoch).state, DeviceRunTerminalState::Undecided);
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
        const DeviceRunTerminal terminal = device_run_result_terminal(region, kEpoch);
        EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
        EXPECT_EQ(terminal.code, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
        if (with_urma) {
            EXPECT_EQ(urma_queue.image.control.urma_drain.state, UrmaDrainState::READY);
            EXPECT_EQ(urma_queue.image.control.urma_drain.completed_epoch, kEpoch);
            EXPECT_EQ(urma_queue.sq_tail, 1u);
            EXPECT_EQ(urma_queue.cq_tail, 1u);
            EXPECT_EQ(urma_queue.cq_db, 1u);
        }
    }
};

TEST_F(FailedInitBarrier, NonLastParticipantExitsBoundedlyWithoutUrmaBeforeLastArrival) {
    run_non_last_timeout_case(false);
}

TEST_F(FailedInitBarrier, NonLastParticipantExitsBoundedlyWithUrmaBeforeLastArrival) {
    run_non_last_timeout_case(true);
}

}  // namespace
