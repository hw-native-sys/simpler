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

TEST(AicpuFilterEntryGate, FirstCallbackPreparesBeforeLateReportButCannotAdmitWork) {
    struct Launch {
        std::promise<void> prepared;
        std::atomic<int> calls{0};
        std::atomic<int> returned{0};
        int32_t status{0};
        static int32_t initialize(void *context) {
            auto &launch = *static_cast<Launch *>(context);
            EXPECT_EQ(platform_aicpu_affinity_thread_idx(), -1);
            if (launch.calls.fetch_add(1) == 0) launch.prepared.set_value();
            return launch.status;
        }
    };
    for (int32_t expected : {-1, -29, 0}) {
        Launch launch;
        launch.status = expected == -29 ? expected : 0;
        auto enter = [&](int32_t preflight) {
            auto entry = entry_gate_test::native_filter(1, 2, {Launch::initialize, &launch, true, preflight});
            EXPECT_EQ(platform_aicpu_affinity_thread_idx(), entry.execute ? 0 : -1);
            EXPECT_EQ(platform_aicpu_affinity_bind_thread(nullptr), 0);
            ++launch.returned;
            return entry;
        };
        auto prepared = launch.prepared.get_future();
        auto early = std::async(std::launch::async, enter, 0);
        prepared.wait();
        EXPECT_EQ(launch.returned.load(), 0);
        const auto late = enter(expected == -1 ? -1 : 0);
        const auto first = early.get();
        EXPECT_EQ(launch.calls.load(), 1);
        EXPECT_EQ(first.callback_index, 0);
        EXPECT_EQ(late.callback_index, 1);
        EXPECT_EQ(first.status, expected);
        EXPECT_EQ(late.status, expected);
        EXPECT_EQ(first.execute + late.execute, expected == 0 ? 1 : 0);
    }
}
