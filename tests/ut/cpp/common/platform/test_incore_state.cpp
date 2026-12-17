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
#include <string_view>

#include "aicore/incore_state.h"

namespace {
constexpr uint64_t kCountMode = 1ULL << 56;
constexpr uint64_t kAtomicType = 7ULL << 6;
constexpr uint64_t kUnrelated = (1ULL << 46) | (1ULL << 49) | (1ULL << 51) | (1ULL << 53) | (1ULL << 59);
constexpr uint64_t kProtected = (1ULL << 48) | 1ULL;
constexpr uint64_t kOneCopy = (1ULL << 21) | 1ULL;
constexpr bool kIsA5 = std::string_view{SIMPLER_PLATFORM_NAME} == "a5sim";

struct Registers {
    uint64_t ctrl = kCountMode | kAtomicType | kUnrelated;
    uint64_t mask_high = 0;
    uint64_t mask_low = 17;
    uint64_t padding = 7;
    uint64_t l1_limit = 2048;
    uint64_t gm_to_l1 = 3;
    uint64_t gm_to_ub = 5;
    uint64_t ub_to_gm = 9;
    uint64_t store_config = 0;
};
Registers regs;
}  // namespace

void set_atomic_none() { regs.ctrl &= ~kAtomicType; }
uint64_t get_ctrl() { return regs.ctrl; }
void set_ctrl(uint64_t value) { regs.ctrl = value; }
void set_st_atomic_cfg(uint64_t value) { regs.store_config = value; }
void set_mask_norm() { regs.ctrl &= ~kCountMode; }
void set_vector_mask(uint64_t high, uint64_t low) {
    regs.mask_high = high;
    regs.mask_low = low;
}
void set_loop_size_ubtoout(uint64_t value) { regs.ub_to_gm = value; }
void set_loop_size_outtoub(uint64_t value) { regs.gm_to_ub = value; }
void set_loop_size_outtol1(uint64_t value) { regs.gm_to_l1 = value; }
void set_l1_3d_size(uint64_t value) { regs.l1_limit = value; }
void set_padding(uint64_t value) { regs.padding = value; }

TEST(IncoreState, VectorInitializesMaskAndCopiesForEitherPmuPolicy) {
    for (const auto protected_bits : {uint64_t{0}, uint64_t{1}, uint64_t{1} << 48, kProtected}) {
        regs = {};
        regs.ctrl |= protected_bits;
        init_incore_state(true);
        EXPECT_EQ(regs.ctrl & kAtomicType, 0U);
        EXPECT_EQ(regs.ctrl & kCountMode, 0U);
        EXPECT_EQ(regs.ctrl & kProtected, protected_bits);
        EXPECT_EQ(regs.mask_high, ~uint64_t{0});
        EXPECT_EQ(regs.mask_low, ~uint64_t{0});
        EXPECT_EQ(regs.padding, 7U);
        EXPECT_EQ(regs.gm_to_l1, 3U);
        if constexpr (kIsA5) {
            EXPECT_EQ(regs.ctrl, protected_bits | (1ULL << 60) | (1ULL << 3));
            EXPECT_EQ(regs.store_config, 0x24U);
            EXPECT_EQ(regs.gm_to_ub, kOneCopy);
            EXPECT_EQ(regs.ub_to_gm, kOneCopy);
        } else {
            EXPECT_EQ(regs.ctrl, kUnrelated | protected_bits);
        }
    }
}

TEST(IncoreState, CubeResetsMatrixLoadState) {
    for (const auto protected_bits : {uint64_t{0}, uint64_t{1}, uint64_t{1} << 48, kProtected}) {
        regs = {};
        regs.ctrl |= protected_bits;
        init_incore_state(false);
        EXPECT_EQ(regs.ctrl & kAtomicType, 0U);
        EXPECT_EQ(regs.ctrl & kProtected, protected_bits);
        EXPECT_EQ(regs.padding, 0U);
        EXPECT_EQ(regs.mask_high, 0U);
        EXPECT_EQ(regs.mask_low, 17U);
        if constexpr (kIsA5) {
            EXPECT_EQ(regs.ctrl, protected_bits | (1ULL << 60) | (1ULL << 3));
            EXPECT_EQ(regs.store_config, 0x24U);
            EXPECT_EQ(regs.gm_to_l1, kOneCopy);
            EXPECT_EQ(regs.gm_to_ub, 5U);
            EXPECT_EQ(regs.ub_to_gm, 9U);
        } else {
            EXPECT_EQ(regs.l1_limit, 0U);
            EXPECT_EQ(regs.ctrl, kUnrelated | kCountMode | protected_bits);
        }
    }
}
