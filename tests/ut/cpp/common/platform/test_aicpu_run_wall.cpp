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

constexpr int kThreads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
constexpr int kWall = static_cast<int>(AicpuPhase::RunWall);
constexpr int kSched = static_cast<int>(AicpuPhase::SchedWindow);

TEST(AicpuRunWall, FilteredCallbacksSupplyBothExtremesAfterIdentityRelease) {
    DevicePhaseBufferStorage<kThreads> buffer{};
    reset_device_phase_buffer(&buffer, kThreads);
    const auto base = reinterpret_cast<uint64_t>(&buffer);
    set_platform_phase_base(base);
    std::atomic<int> filtered{0};
    auto enter = [&] {
        const int32_t cpu = 0;
        const auto gate = platform_aicpu_entry_gate_filter(
            &cpu, 1, 3,
            {[](void *) -> int32_t {
                 return 0;
             },
             nullptr}
        );
        EXPECT_EQ(gate.status, 0);
        AicpuPhaseRecord wall{150, 250};
        if (gate.execute) {
            EXPECT_EQ(platform_aicpu_affinity_thread_idx(), 0);
            aicpu_phase_set_window(AicpuPhase::SchedWindow, 175, 225);
        } else {
            wall = filtered.fetch_add(1) == 0 ? AicpuPhaseRecord{100, 180} : AicpuPhaseRecord{130, 300};
        }
        EXPECT_EQ(platform_aicpu_affinity_bind_thread(nullptr), 0);
        EXPECT_EQ(platform_aicpu_affinity_thread_idx(), -1);
        aicpu_record_run_wall(base, gate.callback_index, wall.start_cycle, wall.end_cycle);
    };
    std::thread first(enter);
    std::thread second(enter);
    enter();
    first.join();
    second.join();
    set_platform_phase_base(0);
    ASSERT_EQ(filtered.load(), 2);
    uint64_t start[NUM_AICPU_PHASES]{}, span[NUM_AICPU_PHASES]{};
    reduce_aicpu_phase_windows(buffer.phases, kThreads, start, span);
    EXPECT_EQ(start[kWall], 100u);
    EXPECT_EQ(span[kWall], 200u);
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
