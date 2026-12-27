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

#include <atomic>
#include <thread>

#include "aicpu/device_phase_aicpu.h"

namespace {
thread_local uint64_t cycle;
}  // namespace

uint64_t get_sys_cnt_aicpu() { return cycle; }

namespace {

constexpr int kThreads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
constexpr int kWall = static_cast<int>(AicpuPhase::RunWall);
constexpr int kExecutor = static_cast<int>(AicpuPhase::Executor);
constexpr int kSched = static_cast<int>(runtime_phase<0>());

TEST(AicpuRunWall, RuntimeTimerReusesTicksAndPreservesTheFirstFinish) {
    DevicePhaseBufferStorage<kThreads> buffer{};
    reset_device_phase_buffer(&buffer, kThreads);
    set_platform_phase_base(reinterpret_cast<uint64_t>(&buffer));
    AicpuPhaseTimer timer(runtime_phase<0>(), 1);
    timer.start(100);
    timer.finish(200);
    EXPECT_EQ(timer.finish(300).end_cycle, 200u);
    set_platform_phase_base(0);
    EXPECT_EQ(buffer.phases[NUM_AICPU_PHASES + kSched].start_cycle, 100u);
    EXPECT_EQ(buffer.phases[NUM_AICPU_PHASES + kSched].end_cycle, 200u);
    AicpuPhaseTimer disabled(runtime_phase<0>(), 0);
    disabled.start(100);
    EXPECT_EQ(disabled.finish(200).start_cycle, kPhaseUnset);
    AicpuPhaseTimer profile(runtime_phase<0>(), 0, true);
    profile.start(100);
    EXPECT_EQ(profile.finish(200).end_cycle, 200u);
    EXPECT_EQ(buffer.phases[kSched].start_cycle, kPhaseUnset);
}

TEST(AicpuRunWall, FilteredCallbacksSupplyBothExtremesAfterIdentityRelease) {
    DevicePhaseBufferStorage<kThreads> buffer{};
    reset_device_phase_buffer(&buffer, kThreads);
    const auto base = reinterpret_cast<uint64_t>(&buffer);
    set_platform_phase_base(base);
    std::atomic<int> filtered{0};
    auto enter = [&] {
        const int32_t cpus[] = {0, 1};
        const auto gate = platform_aicpu_entry_gate_filter(
            cpus, 2, 4,
            {[](void *) -> int32_t {
                 return 0;
             },
             nullptr}
        );
        EXPECT_EQ(gate.status, 0);
        AicpuPhaseRecord wall{150, 250};
        if (gate.execute) {
            // Different roles supply the earliest start and latest end.
            const int32_t role = platform_aicpu_affinity_thread_idx();
            cycle = role == 0 ? 170 : 160;
            const int rc = aicpu_time_executor(base, role, [role] {
                if (role == 0) {
                    AicpuPhaseTimer timer(runtime_phase<0>(), role);
                    timer.start(175);
                    timer.finish(225);
                }
                cycle = role == 0 ? 240 : 230;
                return role == 0 ? 0 : -7;
            });
            EXPECT_EQ(rc, role == 0 ? 0 : -7);
        } else {
            wall = filtered.fetch_add(1) == 0 ? AicpuPhaseRecord{100, 180} : AicpuPhaseRecord{130, 300};
        }
        EXPECT_EQ(platform_aicpu_affinity_bind_thread(nullptr), 0);
        EXPECT_EQ(platform_aicpu_affinity_thread_idx(), -1);
        aicpu_record_run_wall(base, gate.callback_index, wall.start_cycle, wall.end_cycle);
    };
    std::thread first(enter);
    std::thread second(enter);
    std::thread third(enter);
    enter();
    first.join();
    second.join();
    third.join();
    set_platform_phase_base(0);
    ASSERT_EQ(filtered.load(), 2);
    EXPECT_EQ(buffer.phases[kExecutor].start_cycle, 170u);
    EXPECT_EQ(buffer.phases[NUM_AICPU_PHASES + kExecutor].end_cycle, 230u);
    for (int i = 2; i < kThreads; ++i) {
        EXPECT_EQ(buffer.phases[i * NUM_AICPU_PHASES + kExecutor].start_cycle, kPhaseUnset);
    }
    uint64_t start[NUM_AICPU_PHASES]{}, span[NUM_AICPU_PHASES]{};
    reduce_aicpu_phase_windows(buffer.phases, kThreads, start, span);
    EXPECT_EQ(start[kWall], 100u);
    EXPECT_EQ(span[kWall], 200u);
    EXPECT_EQ(start[kExecutor], 160u);
    EXPECT_EQ(span[kExecutor], 80u);
    EXPECT_EQ(start[kSched], 175u);
    EXPECT_EQ(span[kSched], 50u);
}

TEST(AicpuRunWall, ResetClearsInactiveCallbacksAndInvalidSlotsLeaveRecordsUntouched) {
    DevicePhaseBufferStorage<kThreads> buffer{};
    const auto base = reinterpret_cast<uint64_t>(&buffer);
    reset_device_phase_buffer(&buffer, kThreads, 7);
    aicpu_record_run_wall(base, kThreads - 1, 100, 500);
    const auto &last = buffer.phases[(kThreads - 1) * NUM_AICPU_PHASES + kWall];
    ASSERT_EQ(last.end_cycle, 500u);

    reset_device_phase_buffer(&buffer, kThreads, 7);
    aicpu_record_run_wall(base, 0, 200, 250);
    aicpu_record_run_wall(0, 0, 10, 600);
    aicpu_record_run_wall(base, -1, 10, 600);
    aicpu_record_run_wall(base, kThreads, 10, 600);
    EXPECT_EQ(buffer.header.phase_generation, 7u);
    EXPECT_EQ(buffer.tail[0].dispatch_cycle, kPhaseUnset);
    EXPECT_EQ(last.start_cycle, kPhaseUnset);
    EXPECT_EQ(last.end_cycle, 0u);
    uint64_t start[NUM_AICPU_PHASES]{}, span[NUM_AICPU_PHASES]{};
    reduce_aicpu_phase_windows(buffer.phases, kThreads, start, span);
    EXPECT_EQ(start[kWall], 200u);
    EXPECT_EQ(span[kWall], 50u);
}

}  // namespace
