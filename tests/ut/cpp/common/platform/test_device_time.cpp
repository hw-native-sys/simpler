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

#include <cstdint>

#include "aicpu/device_time.h"

namespace {

TEST(DeviceTimeTest, ZeroFrequencyReturnsZeroWithoutReadingTicks) {
    int reads = 0;
    const uint64_t ticks = sys_cnt_now_ticks_with(
        [&]() -> uint64_t {
            ++reads;
            return 123456ULL;
        },
        0
    );
    EXPECT_EQ(ticks, 0ULL);
    EXPECT_EQ(reads, 0);
}

TEST(DeviceTimeTest, IdentityFrequencyReturnsRawTicksVerbatim) {
    int reads = 0;
    const uint64_t large_raw = UINT64_MAX - 7ULL;
    const uint64_t ticks = sys_cnt_now_ticks_with(
        [&]() -> uint64_t {
            ++reads;
            return large_raw;
        },
        PLATFORM_PROF_SYS_CNT_FREQ
    );
    EXPECT_EQ(ticks, large_raw);
    EXPECT_EQ(reads, 1);

    EXPECT_EQ(
        sys_cnt_now_ticks_with(
            []() -> uint64_t {
                return 42ULL;
            },
            PLATFORM_PROF_SYS_CNT_FREQ
        ),
        42ULL
    );
}

TEST(DeviceTimeTest, NonIdentityFrequencyRescalesWith128BitPrecision) {
    // 1 GHz host clock rescaled to PLATFORM_PROF_SYS_CNT_FREQ
    const uint64_t one_ghz_ticks = 1ULL << 40;
    const uint64_t expected_from_1ghz =
        static_cast<uint64_t>(static_cast<__uint128_t>(one_ghz_ticks) * PLATFORM_PROF_SYS_CNT_FREQ / 1000000000ULL);
    EXPECT_EQ(
        sys_cnt_now_ticks_with(
            [=]() -> uint64_t {
                return one_ghz_ticks;
            },
            1000000000ULL
        ),
        expected_from_1ghz
    );

    // 24 MHz clock rescaled to PLATFORM_PROF_SYS_CNT_FREQ (exceeds uint64_t on both 50 MHz and 1 GHz arches)
    const uint64_t ticks_24mhz = 24000000ULL * 20000ULL;
    const uint64_t expected_from_24mhz = static_cast<uint64_t>(PLATFORM_PROF_SYS_CNT_FREQ) * 20000ULL;
    EXPECT_EQ(
        sys_cnt_now_ticks_with(
            [=]() -> uint64_t {
                return ticks_24mhz;
            },
            24000000ULL
        ),
        expected_from_24mhz
    );
}

TEST(DeviceTimeTest, LiveSysCntSmoke) {
    const uint64_t t0 = sys_cnt_now_ticks();
    const uint64_t t1 = sys_cnt_now_ticks();
    EXPECT_GE(t1, t0);
    EXPECT_EQ(sys_cnt_elapsed_ns(t0, t0, PLATFORM_PROF_SYS_CNT_FREQ), 0ULL);
}

}  // namespace
