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
#include "host/run_progress.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <thread>

namespace {
using Outcome = CalendarFaultRecovery::Outcome;
constexpr DeviceFaultNotice kFirst{2, 40, 5, 507018, 0};
constexpr DeviceFaultNotice kSecond{2, 40, 6, 507018, 0};

CalendarFaultRecovery::Run watched(DeviceFaultMonitor &monitor, DeviceFaultNotice notice, NativeRunIdentity identity) {
    DeviceTaskFaultWatch watch;
    watch.start(monitor);
    watch.bind(notice);
    return {identity, nullptr, nullptr, watch};
}

struct BlockingReadback {
    std::promise<void> entered;
    std::promise<void> release;
    std::atomic<bool> complete{false};
    NativeRunIdentity observed{};

    Outcome operator()(const CalendarFaultRecovery::Run &run, int) {
        entered.set_value();
        release.get_future().wait();
        observed = run.identity;
        complete = true;
        return Outcome::Retired;
    }
};
}  // namespace

TEST(CalendarFaultRecoveryTest, ObservingRetiredPredecessorDoesNotPreventSuccessorAbort) {
    DeviceFaultMonitor monitor({});
    std::promise<void> observation_entered;
    std::promise<void> stream_aborted;
    auto aborted = stream_aborted.get_future();
    std::mutex lane;
    CalendarFaultRecovery recovery;
    const NativeRunIdentity first{1, 1, 0};
    const NativeRunIdentity second{1, 2, 1};
    RunProgress predecessor, successor;
    predecessor.publish(RunProgressState::DeviceComplete);
    successor.publish(RunProgressState::Submitted);
    auto recover = [&](const CalendarFaultRecovery::Run &run, int failure) {
        EXPECT_EQ(run.identity, second);
        EXPECT_EQ(failure, kSecond.error_code);
        stream_aborted.set_value();
        return Outcome::Aborted;
    };
    const auto first_watch = recovery.arm(watched(monitor, kFirst, first), monitor, recover);
    const auto second_watch = recovery.arm(watched(monitor, kSecond, second), monitor, recover);
    ASSERT_TRUE(recovery.retire(first_watch, false));
    constexpr int predecessor_sdk_rc = 507046;
    auto result = std::async(std::launch::async, [&] {
        std::lock_guard<std::mutex> lock(lane);
        observation_entered.set_value();
        aborted.wait();
        // Observation still has A's own query proof while SDK status can
        // refer to B on their shared streams.
        EXPECT_EQ(predecessor.state(), RunProgressState::DeviceComplete);
        EXPECT_EQ(successor.state(), RunProgressState::Submitted);
        return predecessor_sdk_rc;
    });
    observation_entered.get_future().wait();

    // B's exception lands only after A is inside its blocked stream wait.
    monitor.report(kSecond);
    EXPECT_EQ(result.get(), predecessor_sdk_rc);
    recovery.wait(second_watch);
}

TEST(CalendarFaultRecoveryTest, ReadbackRunsOutsidePollAndRetainsBackingUntilSettled) {
    DeviceFaultMonitor monitor({});
    BlockingReadback readback;
    CalendarFaultRecovery recovery;
    const auto watch = recovery.arm(watched(monitor, kSecond, {1, 2, 1}), monitor, std::ref(readback));
    monitor.report(kSecond);
    readback.entered.get_future().wait();
    EXPECT_TRUE(recovery.pending(watch));
    EXPECT_FALSE(recovery.retire(watch, false));

    // Independent watches can share the same result metadata during the stalled SDK call.
    const auto other = recovery.arm(watched(monitor, kFirst, {1, 2, 1}), monitor, {});
    EXPECT_FALSE(recovery.pending(other));
    EXPECT_TRUE(recovery.retire(other, false));
    EXPECT_FALSE(recovery.retire(watch, false));
    readback.release.set_value();
    recovery.wait(watch);
    EXPECT_TRUE(recovery.retire(watch, false));
}

TEST(CalendarFaultRecoveryTest, MatchedNoticeSurvivesUndecidedSnapshotAfterSdkError) {
    DeviceFaultMonitor monitor({});
    std::atomic<int> reads{0};
    CalendarFaultRecovery recovery;
    const auto watch = recovery.arm(watched(monitor, kSecond, {1, 2, 1}), monitor, [&](const auto &run, int) {
        EXPECT_EQ(run.identity, (NativeRunIdentity{1, 2, 1}));
        if (++reads == 1) return Outcome::Retry;
        return Outcome::Aborted;
    });

    // The error observer arrives first, and the callback is delivered once.
    EXPECT_TRUE(recovery.pending(watch, true));
    monitor.report(kSecond);
    recovery.wait(watch);
    EXPECT_EQ(reads.load(), 2);
    EXPECT_FALSE(recovery.pending(watch, true));
    EXPECT_TRUE(recovery.retire(watch, false));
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
    const NativeRunIdentity first{1, 1, 0};
    const auto busy = recovery.arm(watched(monitor, kFirst, first), monitor, [&](const auto &run, int failure) {
        if (run.identity == first) {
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
    const auto watch = recovery.arm(watched(monitor, kSecond, {1, 2, 1}), monitor, {});
    EXPECT_TRUE(recovery.pending(watch, true));
    now_ms.store(249);
    monitor.report(kSecond);
    now_ms.store(251);
    release_first_readback.set_value();
    recovery.wait(watch);

    EXPECT_TRUE(recovery.retire(busy, false));
    EXPECT_EQ(second_reads, 2);
    EXPECT_FALSE(recovery.pending(watch, true));
}

TEST(CalendarFaultRecoveryTest, MissingNoticeSettlesWithoutDeviceReadback) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::milliseconds;
    std::atomic<int> now_ms{0};
    DeviceFaultMonitor monitor({});
    CalendarFaultRecovery recovery([&] {
        return Clock::time_point(Ms(now_ms.load()));
    });
    const auto watch = recovery.arm(watched(monitor, kSecond, {1, 2, 1}), monitor, [&](const auto &, int) {
        ADD_FAILURE() << "A device readback requires a notice matched to this run";
        return Outcome::Retired;
    });

    EXPECT_TRUE(recovery.pending(watch, true));
    monitor.report(kFirst);
    now_ms.store(250);
    recovery.wait(watch);
    EXPECT_FALSE(recovery.pending(watch, true));
}

TEST(CalendarFaultRecoveryTest, BlockingRetirementAndObservationSurviveOtherWatchRemoval) {
    DeviceFaultMonitor monitor({});
    CalendarFaultRecovery recovery;
    const NativeRunIdentity identity{1, 1, 0};
    BlockingReadback readback;
    const auto watch = recovery.arm(watched(monitor, kFirst, identity), monitor, std::ref(readback));
    monitor.report(kFirst);
    readback.entered.get_future().wait();

    std::promise<void> retiring;
    auto retirement = std::async(std::launch::async, [&] {
        retiring.set_value();
        EXPECT_TRUE(recovery.retire(watch, true));
        EXPECT_TRUE(readback.complete.load());
    });
    auto observer = std::async(std::launch::async, [&] {
        recovery.wait(watch);
        EXPECT_TRUE(readback.complete.load());
    });
    retiring.get_future().wait();
    const auto other = recovery.arm(watched(monitor, kSecond, identity), monitor, {});
    EXPECT_TRUE(recovery.retire(other, true));
    EXPECT_FALSE(recovery.retire(watch, false));
    readback.release.set_value();
    retirement.get();
    observer.get();
    EXPECT_EQ(readback.observed, identity);
    EXPECT_TRUE(recovery.retire(watch, false));
    EXPECT_FALSE(recovery.pending(watch, true));
}

TEST(CalendarFaultRecoveryTest, LateStreamErrorKeepsOtherPairListeningAfterNoticeDeadline) {
    using Clock = std::chrono::steady_clock;
    const auto observer = std::this_thread::get_id();
    DeviceFaultMonitor monitor({});
    std::promise<NativeRunIdentity> recovered;
    auto result = recovered.get_future();
    CalendarFaultRecovery recovery([&] {
        // The recovery worker polls after the observer's entire notice budget.
        return Clock::time_point{} + std::chrono::milliseconds(std::this_thread::get_id() == observer ? 0 : 251);
    });
    const NativeRunIdentity second{1, 2, 1};
    auto recover = [&](const CalendarFaultRecovery::Run &run, int failure) {
        EXPECT_EQ(failure, kSecond.error_code);
        recovered.set_value(run.identity);
        return Outcome::Aborted;
    };
    int cpu_a, core_a, cpu_b, core_b;
    constexpr DeviceFaultNotice other_pair{2, 41, 6, 507018, 0};
    auto a = watched(monitor, kFirst, {1, 1, 0});
    auto b = watched(monitor, other_pair, second);
    a.aicpu_stream = &cpu_a;
    a.aicore_stream = &core_a;
    b.aicpu_stream = &cpu_b;
    b.aicore_stream = &core_b;
    const auto first_watch = recovery.arm(a, monitor, recover);
    const auto second_watch = recovery.arm(b, monitor, recover);
    ASSERT_TRUE(recovery.retire(first_watch, true));
    recovery.wait_after_stream_error(&cpu_a, &core_a, true);

    monitor.report(other_pair);
    ASSERT_EQ(result.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_EQ(result.get(), second);
    EXPECT_TRUE(recovery.retire(second_watch, true));
}

TEST(CalendarFaultRecoveryTest, ErrorObserverDoesNotWaitForReadbackOnAnotherPair) {
    DeviceFaultMonitor monitor({});
    BlockingReadback readback;
    CalendarFaultRecovery recovery;
    int cpu_a, core_a, cpu_b, core_b;
    auto b = watched(monitor, kSecond, {1, 2, 1});
    b.aicpu_stream = &cpu_b;
    b.aicore_stream = &core_b;
    const auto watch = recovery.arm(b, monitor, std::ref(readback));
    monitor.report(kSecond);
    readback.entered.get_future().wait();
    auto observer = std::async(std::launch::async, [&] {
        recovery.wait_after_stream_error(&cpu_a, &core_a, false);
    });
    EXPECT_EQ(observer.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_TRUE(recovery.pending(watch));
    readback.release.set_value();
    observer.get();
    EXPECT_TRUE(recovery.retire(watch, true));
}

TEST(CalendarFaultRecoveryTest, StreamErrorWaitCoversOnlyLiveWatches) {
    DeviceFaultMonitor monitor({});
    const auto observer = std::this_thread::get_id();
    std::promise<void> stream_error;
    CalendarFaultRecovery recovery([&] {
        if (std::this_thread::get_id() == observer) stream_error.set_value();
        return std::chrono::steady_clock::time_point{};
    });
    const NativeRunIdentity identity{1, 1, 0};
    const auto retired = recovery.arm(watched(monitor, kFirst, identity), monitor, {});
    EXPECT_TRUE(recovery.retire(retired, false));
    int cpu, core;
    const auto on_pair = [&](DeviceFaultNotice notice, NativeRunIdentity id) {
        auto run = watched(monitor, notice, id);
        run.aicpu_stream = &cpu;
        run.aicore_stream = &core;
        return recovery.arm(run, monitor, {});
    };
    const auto a = on_pair(kFirst, identity);
    const auto b = on_pair(kSecond, {1, 2, 1});
    auto retire = std::async(std::launch::async, [&] {
        stream_error.get_future().wait();
        EXPECT_FALSE(recovery.pending(retired, true));
        EXPECT_TRUE(recovery.pending(a));
        EXPECT_TRUE(recovery.pending(b));
        EXPECT_TRUE(recovery.retire(a, false));
        EXPECT_TRUE(recovery.pending(b));
        EXPECT_TRUE(recovery.retire(b, false));
    });
    recovery.wait_after_stream_error(&cpu, &core, true);
    retire.get();
}

TEST(CalendarFaultRecoveryTest, StopDrainsActiveReadbackAndSettlesOldWatchesBeforeRestart) {
    DeviceFaultMonitor monitor({});
    CalendarFaultRecovery recovery([] {
        return std::chrono::steady_clock::time_point{};
    });
    const NativeRunIdentity identity{1, 1, 0};
    BlockingReadback readback;
    const auto busy = recovery.arm(watched(monitor, kFirst, identity), monitor, std::ref(readback));
    const auto pending = recovery.arm(watched(monitor, kSecond, identity), monitor, {});
    EXPECT_TRUE(recovery.pending(pending, true));
    monitor.report(kFirst);
    readback.entered.get_future().wait();

    auto listener = std::async(std::launch::async, [&] {
        recovery.wait(pending);
    });
    auto stopping = std::async(std::launch::async, [&] {
        recovery.stop();
        EXPECT_TRUE(readback.complete.load());
    });
    EXPECT_FALSE(recovery.retire(busy, false));
    readback.release.set_value();
    stopping.get();
    listener.get();

    const auto next = recovery.arm(watched(monitor, kSecond, identity), monitor, {});
    EXPECT_TRUE(recovery.pending(next, true));
    EXPECT_FALSE(recovery.pending(pending, true));
    EXPECT_TRUE(recovery.retire(pending, true));
    EXPECT_TRUE(recovery.pending(next));
    EXPECT_TRUE(recovery.retire(next, false));
    recovery.stop();
}
