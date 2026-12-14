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
inline constexpr uint64_t KV_SUM = 0;
inline constexpr uint64_t ROTATION = 16384;
inline constexpr uint64_t GAMMA = 18432;
inline constexpr uint64_t SHARD = 18688;
inline constexpr uint64_t WINDOW = 18880;
inline constexpr uint64_t ARENA_BYTES = 158144;
}  // namespace layout
