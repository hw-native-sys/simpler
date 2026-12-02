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

#include "calendar_fault_recovery.h"
#include "host/run_progress_slots.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>

namespace {
using Outcome = CalendarFaultRecovery::Outcome;
constexpr DeviceFaultNotice kFirst{2, 40, 5, 507018, 0};
constexpr DeviceFaultNotice kSecond{2, 40, 6, 507018, 0};

CalendarFaultRecovery::Run watched(DeviceFaultMonitor &monitor, DeviceFaultNotice notice, NativeRunIdentity identity) {
    DeviceTaskFaultWatch watch;
    watch.start(monitor);
    watch.bind(notice);
    return {identity, nullptr, watch};
}
}  // namespace

TEST(CalendarFaultRecoveryTest, ObservingRetiredPredecessorDoesNotPreventSuccessorAbort) {
    DeviceFaultMonitor monitor({});
    std::promise<void> observation_entered;
    std::promise<void> stream_aborted;
    auto aborted = stream_aborted.get_future();
    std::mutex lane;
    CalendarFaultRecovery recovery;
    const NativeRunIdentity first{1, 1, 1, 0};
    const NativeRunIdentity second{2, 1, 2, 1};
    RunProgressSlots progress;
    progress.commit(RunProgressSlots::build(2));
    progress.claim(first);
    progress.claim(second);
    ASSERT_TRUE(progress.publish(first, RunProgressState::DeviceComplete));
    ASSERT_TRUE(progress.publish(second, RunProgressState::Submitted));
    auto recover = [&](const CalendarFaultRecovery::Run &run, int failure) {
        EXPECT_EQ(run.identity.run_epoch, 2u);
        EXPECT_EQ(failure, kSecond.error_code);
        stream_aborted.set_value();
        return Outcome::Aborted;
    };
    recovery.arm(watched(monitor, kFirst, first), monitor, recover);
    recovery.arm(watched(monitor, kSecond, second), monitor, recover);
    ASSERT_TRUE(recovery.retire(1, false));
    constexpr int predecessor_sdk_rc = 507046;
    auto result = std::async(std::launch::async, [&] {
        std::lock_guard<std::mutex> lock(lane);
        observation_entered.set_value();
        aborted.wait();
        // Observation still has A's own query proof while SDK status can
        // refer to B on their shared streams.
        EXPECT_EQ(progress.state_of(first), RunProgressState::DeviceComplete);
        EXPECT_EQ(progress.state_of(second), RunProgressState::Submitted);
        return predecessor_sdk_rc;
    });
    observation_entered.get_future().wait();

    // B's exception lands only after A is inside its blocked stream wait.
    monitor.report(kSecond);
    EXPECT_EQ(result.get(), predecessor_sdk_rc);
    recovery.wait(2);
}

TEST(CalendarFaultRecoveryTest, ReadbackRunsOutsidePollAndRetainsBackingUntilSettled) {
    DeviceFaultMonitor monitor({});
    std::promise<void> readback_entered;
    std::promise<void> release_readback;
    auto release = release_readback.get_future();
    // Recovery owns the backing until the delayed device read returns.
    CalendarFaultRecovery recovery;
    recovery.arm(watched(monitor, kSecond, {2, 1, 2, 1}), monitor, [&](const auto &, int) {
        readback_entered.set_value();
        release.wait();
        return Outcome::Retired;
    });
    monitor.report(kSecond);
    readback_entered.get_future().wait();
    EXPECT_TRUE(recovery.pending(2));
    EXPECT_FALSE(recovery.retire(2, false));

    // A different execution can arm and retire during the stalled SDK call.
    recovery.arm(watched(monitor, kFirst, {3, 1, 3, 0}), monitor, {});
    EXPECT_TRUE(recovery.retire(3, false));
    release_readback.set_value();
    recovery.wait(2);
    EXPECT_TRUE(recovery.retire(2, false));
}

TEST(CalendarFaultRecoveryTest, MatchedNoticeSurvivesUndecidedSnapshotAfterSdkError) {
    DeviceFaultMonitor monitor({});
    std::atomic<int> reads{0};
    CalendarFaultRecovery recovery;
    recovery.arm(watched(monitor, kSecond, {2, 1, 2, 1}), monitor, [&](const auto &run, int) {
        EXPECT_EQ(run.identity.run_epoch, 2u);
        if (++reads == 1) return Outcome::Retry;
        return Outcome::Aborted;
    });

    // The error observer arrives first, and the callback is delivered once.
    EXPECT_TRUE(recovery.pending(2, true));
    monitor.report(kSecond);
    recovery.wait(2);
    EXPECT_EQ(reads.load(), 2);
    EXPECT_FALSE(recovery.pending(2, true));
    EXPECT_TRUE(recovery.retire(2, false));
}

TEST(CalendarFaultRecoveryTest, FirstMatchAfterNoticeDeadlineStillGetsReadbackBudget) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::milliseconds;
    DeviceFaultMonitor monitor({});
    std::atomic<int> now_ms{0};
    std::promise<void> first_readback_entered;
    auto entered = first_readback_entered.get_future();
    std::promise<void> release_first_readback;
    auto release = release_first_readback.get_future();
    int second_reads = 0;
    CalendarFaultRecovery recovery([&] {
        return Clock::time_point(Ms(now_ms.load()));
    });
    recovery.arm(watched(monitor, kFirst, {1, 1, 1, 0}), monitor, [&](const auto &run, int failure) {
        if (run.identity.run_epoch == 1) {
            first_readback_entered.set_value();
            release.wait();
            return Outcome::Retired;
        }
        EXPECT_EQ(failure, kSecond.error_code);
        if (++second_reads == 1) {
            now_ms.store(500);
            return Outcome::Retry;
        }
        return Outcome::Aborted;
    });
    monitor.report(kFirst);
    entered.wait();

    // Keep the observer busy until after B's notification wait expires.
    // B's callback is already readable when the observer resumes.
    recovery.arm(watched(monitor, kSecond, {2, 1, 2, 1}), monitor, {});
    EXPECT_TRUE(recovery.pending(2, true));
    now_ms.store(249);
    monitor.report(kSecond);
    now_ms.store(251);
    release_first_readback.set_value();
    recovery.wait(2);

    EXPECT_EQ(second_reads, 2);
    EXPECT_FALSE(recovery.pending(2, true));
}

TEST(CalendarFaultRecoveryTest, MissingNoticeSettlesWithoutDeviceReadback) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::milliseconds;
    std::atomic<int> now_ms{0};
    DeviceFaultMonitor monitor({});
    CalendarFaultRecovery recovery([&] {
        return Clock::time_point(Ms(now_ms.load()));
    });
    recovery.arm(watched(monitor, kSecond, {2, 1, 2, 1}), monitor, [&](const auto &, int) {
        ADD_FAILURE() << "A device readback requires a notice matched to this run";
        return Outcome::Retired;
    });

    EXPECT_TRUE(recovery.pending(2, true));
    monitor.report(kFirst);
    now_ms.store(250);
    recovery.wait(2);
    EXPECT_FALSE(recovery.pending(2, true));
}
