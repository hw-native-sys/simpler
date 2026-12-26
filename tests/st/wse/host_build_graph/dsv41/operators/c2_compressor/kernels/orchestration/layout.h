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
#pragma once
#include <cstdint>

namespace dsv41::c2_compressor {
inline constexpr uint32_t Missing = UINT32_MAX;
inline constexpr unsigned Ranks = 80;
inline constexpr unsigned GatherBytes = Ranks * 512;
inline constexpr unsigned ResultBytes = 32768;
inline constexpr unsigned Wk = 128, Wg = Wk + 65536, Partial = Wg + 65536;
struct Layout {
    uint32_t reducer, pool, state, latent;
    uint32_t lanes, comm, notify, inbox;
    uint32_t gamma, carry, next_carry, rotation, rotated, normalized;
    uint32_t input_plan[2], input_notify[2];
    uint32_t slots[2], flags;
    uint32_t reserved[11];
};
static_assert(sizeof(Layout) == Wk);
}  // namespace dsv41::c2_compressor
