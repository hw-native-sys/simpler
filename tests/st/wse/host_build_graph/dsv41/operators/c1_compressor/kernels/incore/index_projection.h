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
#include <stdint.h>

namespace dsv41::compressor_wkv {
inline constexpr unsigned Rows = 8;
inline constexpr unsigned Hidden = 5120;
inline constexpr unsigned Channels = 512;
inline constexpr unsigned ShardK = 64;
inline constexpr unsigned ComputeCores = Hidden / ShardK;
inline constexpr unsigned QueryShards = 128;
inline constexpr unsigned QueryRowBytes = 17;
inline constexpr unsigned LatentRowBytes = Channels * sizeof(uint16_t);

struct MainCache {
    uint64_t rows, rotation, rotated, pages, pool, slots, start;
};
static_assert(sizeof(MainCache) == 56);
}  // namespace dsv41::compressor_wkv
