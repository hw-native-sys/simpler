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
inline constexpr uint64_t FN = 4224;
inline constexpr uint64_t GAMMA = 28800;
inline constexpr uint64_t SCALES = 28928;
inline constexpr uint64_t BASE = 28992;
inline constexpr uint64_t WQA = 29120;
inline constexpr uint64_t WSCALE = 176576;
inline constexpr uint64_t Y = 181696;
inline constexpr uint64_t NORM = 182720;
inline constexpr uint64_t STATISTICS = 183744;
inline constexpr uint64_t PACKED = 184768;
inline constexpr uint64_t Q = 225728;
inline constexpr uint64_t QSCALE = 226240;
inline constexpr uint64_t COEFFICIENTS = 226304;
inline constexpr uint64_t QA = 227072;
inline constexpr uint64_t SCRATCH = 247552;
inline constexpr uint64_t CUBE_A = 248064;
inline constexpr uint64_t CUBE_AS = 265472;
inline constexpr uint64_t ARENA_BYTES = 265536;
}  // namespace layout
