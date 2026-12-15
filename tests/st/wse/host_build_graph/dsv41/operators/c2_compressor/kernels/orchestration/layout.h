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
namespace layout {
inline constexpr uint64_t X = 0;
inline constexpr uint64_t FOLLOWING = 1024;
inline constexpr uint64_t WK = 2048;
inline constexpr uint64_t WG = 67584;
inline constexpr uint64_t K = 133120;
inline constexpr uint64_t G = 149504;
inline constexpr uint64_t PAIRS = 165888;
inline constexpr uint64_t CARRY = 174080;
inline constexpr uint64_t NEXT_CARRY = 178176;
inline constexpr uint64_t STATE = 182272;
inline constexpr uint64_t GAMMA = 182784;
inline constexpr uint64_t LATENT = 184832;
inline constexpr uint64_t NORMALIZED = 185856;
inline constexpr uint64_t ROTATED = 186880;
inline constexpr uint64_t ROTATION = 187008;
inline constexpr uint64_t PAGES = 189056;
inline constexpr uint64_t MAIN = 193152;
inline constexpr uint64_t OBS = 193216;
inline constexpr uint64_t PROJECTION_OBS = OBS + 4 * 80 * 56;
inline constexpr uint64_t LATENT_OBS = PROJECTION_OBS + 4 * 80 * 56;
inline constexpr uint64_t ARENA = 265024;
inline constexpr uint64_t PUBLISH_STATS = ARENA - 128;
}  // namespace layout
