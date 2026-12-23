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
namespace layout {
constexpr unsigned FN = 0;
constexpr unsigned SCALE = 32768;
constexpr unsigned BIAS = 32832;
constexpr unsigned GAMMA = 32960;
constexpr unsigned Z = 33088;
constexpr unsigned WORK = 37184;
constexpr unsigned STATISTICS = 39232;
constexpr unsigned FFN_COEFF = 40256;
constexpr unsigned NORM = 41024;
constexpr unsigned TABLE = 42048;
constexpr unsigned PARTIAL = TABLE + 4 * 80 * 36;
constexpr unsigned TOTAL = PARTIAL + 2048;
constexpr unsigned SCRATCH = TOTAL + 2048;
// Rank 0 also absorbs a surplus rank, so its requirements cover all 80 ranks.
constexpr unsigned RANKS = 80;
constexpr unsigned PAYLOAD = 64 * sizeof(double);
constexpr auto REQ = wse::allreduce_requirements<double>(RANKS, 0, PAYLOAD);
// Keep the deployed 64-byte PE stride alignment and the Python arena boundaries.
constexpr unsigned SCRATCH_STRIDE = (REQ.scratch_bytes + 63) / 64 * 64;
constexpr unsigned NOTIFY = SCRATCH + 4 * SCRATCH_STRIDE;
constexpr unsigned COUNTERS = REQ.counter_count;
static_assert(SCRATCH % REQ.alignment == 0 && SCRATCH_STRIDE % REQ.alignment == 0);
static_assert(NOTIFY == SCRATCH + 4096 && COUNTERS == 13, "Update the matching deployment layout");
constexpr unsigned INPUTS = NOTIFY + 256;
static_assert(4 * COUNTERS * sizeof(uint32_t) <= INPUTS - NOTIFY);
}  // namespace layout
