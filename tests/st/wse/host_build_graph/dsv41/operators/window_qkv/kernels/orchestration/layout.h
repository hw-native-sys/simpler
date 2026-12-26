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
inline constexpr uint64_t QR_INPUT = 0;
inline constexpr uint64_t QR_SCALES = 10240;
inline constexpr uint64_t WQ = 10560;
inline constexpr uint64_t SQ = 665920;
inline constexpr uint64_t ROTATION = 686400;
inline constexpr uint64_t QUERY = 688448;
inline constexpr uint64_t HIDDEN = 0;
inline constexpr uint64_t KV_CODES = 2048;
inline constexpr uint64_t KV_SCALES = 3072;
inline constexpr uint64_t WKV = 3136;
inline constexpr uint64_t SKV = 68672;
inline constexpr uint64_t KV_SUM = 70720;
inline constexpr uint64_t KV_ROTATION = 87104;
inline constexpr uint64_t KV_BYTES = 89152;
inline constexpr uint32_t KV_RANKS = 40;
inline constexpr uint32_t KV_COMM_SRC_BYTES = 32768;
inline constexpr uint32_t KV_COMM_DST = KV_COMM_SRC_BYTES;
inline constexpr uint32_t KV_COMM_DST_BYTES = 32768;
inline constexpr uint32_t KV_COMM_SCRATCH = KV_COMM_DST + KV_COMM_DST_BYTES;
inline constexpr uint32_t KV_COMM_SCRATCH_BYTES = 64512;
inline constexpr uint32_t KV_COMM_NOTIFY = KV_COMM_SCRATCH + KV_COMM_SCRATCH_BYTES;
inline constexpr uint32_t KV_COMM_BYTES = KV_COMM_NOTIFY + 128;
inline constexpr uint32_t KV_TABLE_BYTES = KV_RANKS * 4 + KV_RANKS * 32;
}  // namespace layout
