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

#ifdef __linux__
#include <sched.h>
#endif
#include "support/aicpu_entry_gate_cases.h"
TEST(AicpuFilterEntryGate, InitializationPrecedesEverySurvivorAcrossSerialInvocations) {
    entry_gate_test::check_cycles(entry_gate_test::filter);
}
TEST(AicpuFilterEntryGate, InvalidInputNeverInvokesInitializer) {
    entry_gate_test::initialized = 0;
    EXPECT_FALSE(platform_aicpu_affinity_gate_filter(nullptr, 2, 3, entry_gate_test::initialize_entry));
    EXPECT_FALSE(entry_gate_test::filter(2, 1, entry_gate_test::initialize_entry));
    EXPECT_EQ(entry_gate_test::initialized.load(), 0);
}

TEST(AicpuFilterEntryGate, NativeIndicesIncludeFilteredCallbacksAndFinishExactlyOnce) {
    entry_gate_test::check_native(entry_gate_test::native_filter, false, 0);
}
TEST(AicpuFilterEntryGate, OneInvalidParticipantRejectsEveryoneBeforeWork) {
    entry_gate_test::check_native(entry_gate_test::native_filter, true, 0);
}
TEST(AicpuFilterEntryGate, InitializationFailureReachesEveryCallback) {
    entry_gate_test::check_native(entry_gate_test::native_filter, false, -29);
}
TEST(AicpuFilterEntryGate, UntrustedCountDoesNotInitializeOrClaimIdentity) {
    entry_gate_test::NativeState state;
    const auto result =
        entry_gate_test::native_filter(4, MAX_GATE_THREADS + 1, {entry_gate_test::initialize_native, &state});
    EXPECT_EQ(result.callback_index, -1);
    EXPECT_NE(result.status, 0);
    EXPECT_FALSE(result.execute);
    EXPECT_EQ(state.initializations, 0);
}

#ifdef __linux__
TEST(AicpuFilterEntryGate, OnlyOneDroppedCallbackOnAnUnassignedCpuCanSample) {
    cpu_set_t available;
    ASSERT_EQ(sched_getaffinity(0, sizeof(available), &available), 0);
    std::vector<int> cpus;
    for (int i = 0; i < CPU_SETSIZE && cpus.size() < 2; ++i)
        if (CPU_ISSET(i, &available)) cpus.push_back(i);
    if (cpus.size() < 2) GTEST_SKIP();

    // Two callbacks on each CPU. One CPU also has an active scheduler.
    struct Selection {
        int active, idle;
        int spare{-1};
    } selection{cpus[0], cpus[1]};
    const AicpuEntryGateInitializer select{
        [](void *data) -> int32_t {
            auto &state = *static_cast<Selection *>(data);
            EXPECT_EQ(platform_aicpu_spare_callback(4, state.active), -1);
            state.spare = platform_aicpu_spare_callback(4, state.idle);
            return 0;
        },
        &selection
    };
    std::vector<std::future<int>> workers;
    for (int cpu : {cpus[0], cpus[0], cpus[1], cpus[1]}) {
        workers.emplace_back(std::async(std::launch::async, [&, cpu] {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu, &mask);
            EXPECT_EQ(sched_setaffinity(0, sizeof(mask), &mask), 0);
            const auto result = platform_aicpu_entry_gate_filter(cpus.data(), 1, 4, select);
            EXPECT_EQ(result.status, 0);
            const bool spare = result.callback_index == selection.spare;
            if (spare) {
                EXPECT_FALSE(result.execute);
                EXPECT_EQ(cpu, selection.idle);
            }
            platform_aicpu_affinity_bind_thread(nullptr);
            return spare ? 1 : 0;
        }));
    }
    int volunteers = 0;
    for (auto &worker : workers)
        volunteers += worker.get();
    EXPECT_EQ(volunteers, 1);
}
#endif
