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

#include <cstdint>
#include <cstddef>
#include <stdexcept>

#include <gtest/gtest.h>

#include "call_config.h"

// Wire contract: parent and forked child move CallConfig with one memcpy.
TEST(CallConfig, WireLayoutMatchesConstant) {
    EXPECT_EQ(offsetof(CallConfig, enable_chip_swimlane), 0u);
    EXPECT_EQ(offsetof(CallConfig, calendar_pgo_mode), 7 * sizeof(int32_t));
    EXPECT_EQ(offsetof(CallConfig, has_outer_calendar_hash), 8 * sizeof(int32_t));
    EXPECT_EQ(offsetof(CallConfig, outer_calendar_hash), 10 * sizeof(int32_t));
    EXPECT_EQ(offsetof(CallConfig, output_prefix), 10 * sizeof(int32_t) + sizeof(uint64_t));
    EXPECT_EQ(sizeof(CallConfig), 10 * sizeof(int32_t) + sizeof(uint64_t) + 1024);
}

TEST(RuntimeEnv, RingArraysMatchTheInitializationLayout) {
    constexpr auto group = RUNTIME_ENV_RING_COUNT * sizeof(uint64_t);
    EXPECT_EQ(sizeof(RuntimeEnv), 3 * group + sizeof(uint64_t));
    EXPECT_EQ(offsetof(RuntimeEnv, sdma_cmo), 3 * group);
    EXPECT_EQ(offsetof(RuntimeEnv, ring_task_window), 0u);
    EXPECT_EQ(offsetof(RuntimeEnv, ring_heap), group);
    EXPECT_EQ(offsetof(RuntimeEnv, ring_dep_pool), 2 * group);
    EXPECT_GE(alignof(RuntimeEnv), alignof(uint64_t));
}

TEST(RuntimeEnv, CmoQueuesRequireAnExplicitRequest) {
    RuntimeEnv env;
    EXPECT_EQ(env.sdma_cmo, 0u);
    env.sdma_cmo = 1;
    EXPECT_TRUE(env.any());
    EXPECT_NO_THROW(env.validate());
    env.sdma_cmo = 2;
    EXPECT_THROW(env.validate(), std::invalid_argument);
}

TEST(RuntimeEnv, DefaultsAreUnset) {
    RuntimeEnv env;
    for (int r = 0; r < RUNTIME_ENV_RING_COUNT; ++r) {
        EXPECT_EQ(env.ring_task_window[r], 0u);
        EXPECT_EQ(env.ring_heap[r], 0u);
        EXPECT_EQ(env.ring_dep_pool[r], 0u);
    }
    EXPECT_FALSE(env.any());
    EXPECT_NO_THROW(env.validate());
}

TEST(CallConfig, L0RingSizeFitsThePerCoreByteLength) {
    CallConfig cfg;
    EXPECT_EQ(cfg.core_swimlane_ring_size_mib, 0);
    for (int32_t size : {0, 128, 4095}) {
        cfg.core_swimlane_ring_size_mib = size;
        EXPECT_NO_THROW(cfg.validate());
    }
    for (int32_t size : {-1, 4096}) {
        cfg.core_swimlane_ring_size_mib = size;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
}

TEST(CallConfig, CalendarPgoModeAcceptsDefinedValuesOnly) {
    CallConfig cfg;
    EXPECT_EQ(cfg.calendar_pgo_mode, CallConfig::kCalendarPgoDefault);
    EXPECT_FALSE(cfg.diagnostics_any());
    for (int32_t mode :
         {CallConfig::kCalendarPgoDefault, CallConfig::kCalendarPgoGraphOnly, CallConfig::kCalendarPgoDisabled}) {
        cfg.calendar_pgo_mode = mode;
        EXPECT_FALSE(cfg.diagnostics_any());
        EXPECT_NO_THROW(cfg.validate());
    }
    for (int32_t mode : {-1, 3}) {
        cfg.calendar_pgo_mode = mode;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
}

TEST(CallConfig, OuterCalendarHashDistinguishesUnsetZeroAndMaxUint64) {
    CallConfig cfg;
    EXPECT_FALSE(cfg.outer_calendar_hash_set());
    EXPECT_EQ(cfg.has_outer_calendar_hash, 0);
    EXPECT_EQ(cfg.outer_calendar_hash, 0u);
    EXPECT_NO_THROW(cfg.validate());

    cfg.set_outer_calendar_hash(0u);
    EXPECT_TRUE(cfg.outer_calendar_hash_set());
    EXPECT_EQ(cfg.has_outer_calendar_hash, 1);
    EXPECT_EQ(cfg.outer_calendar_hash, 0u);
    EXPECT_FALSE(cfg.diagnostics_any());
    EXPECT_NO_THROW(cfg.validate());

    cfg.set_outer_calendar_hash(UINT64_MAX);
    EXPECT_TRUE(cfg.outer_calendar_hash_set());
    EXPECT_EQ(cfg.outer_calendar_hash, UINT64_MAX);
    EXPECT_NO_THROW(cfg.validate());

    cfg.clear_outer_calendar_hash();
    EXPECT_FALSE(cfg.outer_calendar_hash_set());
    EXPECT_EQ(cfg.has_outer_calendar_hash, 0);
    EXPECT_EQ(cfg.outer_calendar_hash, 0u);
    EXPECT_NO_THROW(cfg.validate());

    cfg.has_outer_calendar_hash = 2;
    EXPECT_THROW(cfg.validate(), std::invalid_argument);

    cfg = CallConfig{};
    cfg.has_outer_calendar_hash = -1;
    EXPECT_THROW(cfg.validate(), std::invalid_argument);

    cfg = CallConfig{};
    cfg.outer_calendar_hash = 7u;
    EXPECT_THROW(cfg.validate(), std::invalid_argument);
}

TEST(CallConfig, RejectsNonzeroReservedCalendarWord) {
    CallConfig cfg;
    cfg.set_outer_calendar_hash(0);
    ASSERT_EQ(offsetof(CallConfig, outer_calendar_hash_reserved_), 36u);
    ASSERT_NO_THROW(cfg.validate());
    for (int32_t word : {-1, 1}) {
        cfg.outer_calendar_hash_reserved_ = word;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
}

TEST(RuntimeEnv, ValidRingSizesPass) {
    RuntimeEnv env;
    // A broadcast scalar arrives here as every entry set to the same value...
    for (int r = 0; r < RUNTIME_ENV_RING_COUNT; ++r) {
        env.ring_task_window[r] = 64;
        env.ring_heap[r] = 2621440;
        env.ring_dep_pool[r] = 256;
    }
    // ...and a per-ring override sets a single ring independently.
    env.ring_task_window[2] = 1024;
    env.ring_heap[2] = 1536 * 1024 * 1024ull;
    env.ring_dep_pool[2] = 1024;
    EXPECT_TRUE(env.any());
    EXPECT_NO_THROW(env.validate());
}

TEST(RuntimeEnv, RejectsRingTaskWindowBelowMinOrNonPow2) {
    RuntimeEnv env;
    env.ring_task_window[0] = 3;
    EXPECT_THROW(env.validate(), std::invalid_argument);
    env.ring_task_window[0] = 48;
    EXPECT_THROW(env.validate(), std::invalid_argument);
    env.ring_task_window[0] = static_cast<uint64_t>(INT32_MAX) + 1;
    EXPECT_THROW(env.validate(), std::invalid_argument);
}

TEST(RuntimeEnv, RejectsRingHeapBelowMin) {
    RuntimeEnv env;
    env.ring_heap[0] = 512;
    EXPECT_THROW(env.validate(), std::invalid_argument);
}

TEST(RuntimeEnv, RejectsRingDepPoolOutOfRange) {
    RuntimeEnv env;
    env.ring_dep_pool[0] = 3;
    EXPECT_THROW(env.validate(), std::invalid_argument);
    env.ring_dep_pool[0] = static_cast<uint64_t>(INT32_MAX) + 1;
    EXPECT_THROW(env.validate(), std::invalid_argument);
}

// Constraints are enforced on every ring index, not just ring 0.
TEST(RuntimeEnv, RejectsInvalidValuesAtNonZeroRing) {
    RuntimeEnv env;
    env.ring_task_window[1] = 48;
    EXPECT_THROW(env.validate(), std::invalid_argument);

    env = RuntimeEnv{};
    env.ring_heap[1] = 512;
    EXPECT_THROW(env.validate(), std::invalid_argument);

    env = RuntimeEnv{};
    env.ring_dep_pool[1] = static_cast<uint64_t>(INT32_MAX) + 1;
    EXPECT_THROW(env.validate(), std::invalid_argument);
}
