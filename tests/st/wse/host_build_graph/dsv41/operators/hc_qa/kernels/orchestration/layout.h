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
inline constexpr uint32_t RANKS = 80;
inline constexpr uint32_t COMM_SRC = ARENA_BYTES;
inline constexpr uint32_t COMM_SRC_BYTES = 81920;
inline constexpr uint32_t COMM_DST = COMM_SRC + COMM_SRC_BYTES;
inline constexpr uint32_t COMM_DST_BYTES = 81920;
inline constexpr uint32_t COMM_SCRATCH = COMM_DST + COMM_DST_BYTES;
inline constexpr uint32_t COMM_SCRATCH_BYTES = 162560;
inline constexpr uint32_t COMM_NOTIFY = COMM_SCRATCH + COMM_SCRATCH_BYTES;
inline constexpr uint32_t COMM_NOTIFY_BYTES = 320;
inline constexpr uint32_t FRAME_BYTES = COMM_NOTIFY + COMM_NOTIFY_BYTES;
inline constexpr uint32_t STAT_TABLE = RANKS * sizeof(uint32_t);
inline constexpr uint32_t PACKED_TABLE = STAT_TABLE + RANKS * 32;
inline constexpr uint32_t INPUT_TABLE = PACKED_TABLE + RANKS * 32;
inline constexpr uint32_t TABLE_BYTES = INPUT_TABLE + 3264;
inline constexpr uint32_t STAT_NOTIFY_OFFSET = 0;
inline constexpr uint32_t PACKED_NOTIFY_OFFSET = 128;
inline constexpr uint32_t INPUT_NOTIFY_OFFSET = 256;
inline constexpr uint32_t INPUT_NOTIFY = COMM_NOTIFY + INPUT_NOTIFY_OFFSET;
inline constexpr uint32_t PACKED_NOTIFY = COMM_NOTIFY + PACKED_NOTIFY_OFFSET;
}  // namespace layout
