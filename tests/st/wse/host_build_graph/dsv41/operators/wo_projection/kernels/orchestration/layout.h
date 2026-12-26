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
#include <wse/collective_requirements.h>
namespace layout {
constexpr unsigned ACTIVATION = 8 * (4096 + 128);
constexpr unsigned PARTIAL = 1024;
constexpr unsigned SCRATCH = PARTIAL + 8 * 5120 * sizeof(float);
constexpr unsigned RANKS = 80;
constexpr unsigned PRODUCERS = 64;
constexpr unsigned RS_BLOCK_BYTES = 8 * 80 * sizeof(double);
constexpr unsigned RS_SRC = 0;
constexpr unsigned RS_DST = PRODUCERS * RS_BLOCK_BYTES;
constexpr unsigned RS_SCRATCH = RS_DST + RS_BLOCK_BYTES;
constexpr unsigned RS_SCRATCH_BYTES = 127 * RS_BLOCK_BYTES;
constexpr unsigned COMM_NOTIFY = RS_SCRATCH + RS_SCRATCH_BYTES;
constexpr unsigned COMM_NOTIFY_BYTES = 128;
constexpr unsigned COMM_BYTES = COMM_NOTIFY + COMM_NOTIFY_BYTES;
// Post-ReduceScatter workspace reused inside RS_SRC (327,680 B):
constexpr unsigned BF16_SHARD = 0;
constexpr unsigned GATHER_DST = 1344;
constexpr unsigned SCATTER_SRC = 6528;
constexpr unsigned GATHER_SCRATCH = 11712;
constexpr unsigned SCATTER_SCRATCH = 14336;
constexpr unsigned F32_TMP = 16384;
constexpr unsigned LANE_BYTES = (16 + 80 + 64 + 64 * 4 + 64 * 32 + 4 * 4 + 4 * 32 + 5 * 4 + 5 * 32 + 63) & ~63u;
constexpr unsigned TABLE_BYTES = LANE_BYTES;
static_assert(RS_DST == 327680 && RS_SCRATCH == 332800 && COMM_NOTIFY == 983040 && COMM_BYTES == 983168);
static_assert(TABLE_BYTES == 2816);
}  // namespace layout
