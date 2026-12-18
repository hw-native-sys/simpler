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

#include "aicpu/platform_regs.h"
#include "host/host_regs.h"

namespace {
constexpr uint32_t slots = 35;
constexpr uint32_t command = 0x5500;
constexpr uint32_t reply = 0x5520;

TEST(CalendarPlatform, PhysicalIdsIncludeInactiveSlotsOnBothDies) {
    constexpr uint32_t stride = 2 * slots;
    EXPECT_EQ(REG_AICORE_MAP_SIZE, 0x200000U);
    for (uint32_t die = 0; die < 2; ++die) {
        for (uint32_t slot = 0; slot < slots; ++slot) {
            const uint32_t cluster = die * slots + slot;
            const uint32_t cube = die * stride + slot;
            EXPECT_EQ(platform_cluster_from_core_id(cube, PLATFORM_MAX_BLOCKDIM), cluster);
            EXPECT_EQ(platform_cluster_from_core_id(cube + slots, PLATFORM_MAX_BLOCKDIM), cluster);
        }
    }
    EXPECT_EQ(platform_cluster_from_core_id(2 * stride, PLATFORM_MAX_BLOCKDIM), UINT32_MAX);
}

TEST(CalendarPlatform, CommandAndReplyHavePlatformWidth) {
    alignas(8) uint8_t window[0x5530]{};
    const auto base = reinterpret_cast<uint64_t>(window);
    constexpr uint64_t value = UINT64_C(0x123456789abcdef0);
    EXPECT_EQ(reg_offset(RegId::IPC0), command);
    EXPECT_EQ(reg_offset(RegId::IPC4), reply);
    write_reg(base, RegId::IPC0, value);
    EXPECT_EQ(read_reg(base, RegId::IPC0), value);
    EXPECT_EQ(read_reg(base, RegId::IPC4), 0U);
    write_reg(base, RegId::IPC4, value);
    EXPECT_EQ(read_reg(base, RegId::IPC4), value);
}
}  // namespace
