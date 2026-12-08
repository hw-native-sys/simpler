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
namespace window_cache {
inline constexpr uint64_t Rotation = 0;
inline constexpr uint64_t Gamma = 2048;
inline constexpr uint64_t Scratch = 2304;
inline constexpr uint64_t Shard = 2944;
inline constexpr uint64_t Received = 3200;
inline constexpr uint64_t Query = 7680;
inline constexpr uint64_t Slots = 40448;
inline constexpr uint64_t Active = 40576;
inline constexpr uint64_t Window = 40704;
inline constexpr uint64_t ArenaBytes = 179968;
inline constexpr uint64_t InputPartial = 1048576;
inline constexpr uint64_t InputQuery = 1064960;
inline constexpr uint64_t GmQuery = 0;
inline constexpr uint64_t GmShard = 524288;
inline constexpr uint64_t GmBytes = 528640;
}  // namespace window_cache
