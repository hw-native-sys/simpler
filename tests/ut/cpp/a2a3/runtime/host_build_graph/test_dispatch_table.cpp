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
// The Host must resolve each kernel against the current registration. A stale
// mapping can otherwise name a freed block when the next callable has fewer
// children (issue #1489).
#include <gtest/gtest.h>

#include <cstdint>

#include "host_build_graph/host/callable_entry.h"

namespace {

// Deliberately unmapped addresses. Onboard bind must never dereference them.
constexpr uint64_t kCallableAChild0 = 0x7000'0000'1000ull;
constexpr uint64_t kCallableAChild1 = 0x7000'0000'2000ull;
constexpr uint64_t kCallableBChild0 = 0x7000'0000'9000ull;

// Callable A: func_ids {0, 1}. Callable B: func_id {0} only, and the wider
// variant {0..7} used for the sparse-hole case.
const uint64_t kTableA[] = {kCallableAChild0, kCallableAChild1};
const uint64_t kTableB[] = {kCallableBChild0};
const uint64_t kTableBSparse[] = {0, 0, 0, 0, 0, 0, 0, kCallableBChild0};

TEST(DispatchTable, StartsEmpty) {
    Runtime runtime;
    EXPECT_EQ(runtime.callable_table_len(), 0u);
    for (int func_id = 0; func_id < CHIP_MAX_FUNC_ID; func_id++) {
        ASSERT_EQ(runtime.get_function_bin_addr(func_id), 0u) << "func_id=" << func_id;
    }
}

TEST(DispatchTable, BindPublishesTheCallablesAddresses) {
    Runtime runtime;
    runtime.set_host_callable_table(kTableA, 2, nullptr);
    EXPECT_EQ(runtime.get_function_bin_addr(0), kCallableAChild0);
    EXPECT_EQ(runtime.get_function_bin_addr(1), kCallableAChild1);
    EXPECT_EQ(runtime.callable_table_len(), 2u);
}

TEST(DispatchTable, ClearDropsEveryMapping) {
    Runtime runtime;
    runtime.set_host_callable_table(kTableA, 2, nullptr);

    runtime.clear_callable_tables();

    EXPECT_EQ(runtime.get_function_bin_addr(0), 0u);
    EXPECT_EQ(runtime.get_function_bin_addr(1), 0u);
    EXPECT_EQ(runtime.callable_table_len(), 0u);
}

// The regression: callable A defines two children, callable B only one. B's
// bind must not leave A's second address reachable, because A's registration
// block is freed when A unregisters.
TEST(DispatchTable, ANarrowerCallableLeavesNoStaleEntry) {
    Runtime runtime;

    runtime.set_host_callable_table(kTableA, 2, nullptr);
    ASSERT_EQ(runtime.get_function_bin_addr(1), kCallableAChild1);

    // A unregisters, freeing its block; bind(B) names B's own table.
    runtime.set_host_callable_table(kTableB, 1, nullptr);

    EXPECT_EQ(runtime.get_function_bin_addr(0), kCallableBChild0);
    EXPECT_EQ(runtime.get_function_bin_addr(1), 0u)
        << "func_id 1 still resolves into the registration block that unregistering A freed";
}

TEST(DispatchTable, AnUndefinedFuncIdResolvesToZero) {
    Runtime runtime;
    runtime.set_host_callable_table(kTableA, 2, nullptr);

    runtime.set_host_callable_table(kTableBSparse, 8, nullptr);

    for (int func_id = 0; func_id < CHIP_MAX_FUNC_ID; func_id++) {
        if (func_id == 7) continue;
        ASSERT_EQ(runtime.get_function_bin_addr(func_id), 0u) << "func_id=" << func_id;
    }
    EXPECT_EQ(runtime.get_function_bin_addr(7), kCallableBChild0);
}

TEST(DispatchTable, OutOfRangeFuncIdsResolveToZero) {
    Runtime runtime;
    runtime.set_host_callable_table(kTableA, 2, nullptr);

    EXPECT_EQ(runtime.get_function_bin_addr(-1), 0u);
    EXPECT_EQ(runtime.get_function_bin_addr(2), 0u);
    EXPECT_EQ(runtime.get_function_bin_addr(CHIP_MAX_FUNC_ID), 0u);
}

TEST(DispatchTable, AnEmptyTableIsRefusedRatherThanPublished) {
    Runtime runtime;
    runtime.set_host_callable_table(kTableA, 2, nullptr);

    runtime.set_host_callable_table(nullptr, 0, nullptr);

    EXPECT_EQ(runtime.callable_table_len(), 0u);
    EXPECT_EQ(runtime.get_function_bin_addr(0), 0u);
}

TEST(DispatchTable, HostResolvesEntriesAndDumpDirectionsWithoutReadingDeviceMemory) {
    Runtime runtime;
    const ArgsDumpSignature signatures[] = {{{0}, 1}, {{0}, 2}};
    runtime.set_host_callable_table(kTableA, 2, signatures);
    const auto device = SchedulerCallableAddressSpace::DEVICE;
    EXPECT_EQ(
        scheduler_resolve_callable_entry(runtime.get_function_bin_addr(1), device),
        kCallableAChild1 + CoreCallable::binary_data_offset()
    );
    const int32_t ids[SUBTASK_SLOT_COUNT] = {0, 1, -1};
    ArgsDumpSignature signature{};
    ASSERT_TRUE(scheduler_resolve_dump_signature(runtime, device, ids, 3, signature));
    EXPECT_EQ(signature.count, 2);
    runtime.set_host_callable_table(kTableB, 1, signatures);
    EXPECT_FALSE(scheduler_resolve_dump_signature(runtime, device, ids, 3, signature));
    runtime.clear_callable_tables();
    EXPECT_EQ(runtime.callable_signatures(), nullptr);
}

}  // namespace
