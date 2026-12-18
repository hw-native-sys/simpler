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
inline constexpr uint64_t HIDDEN = 696640;
inline constexpr uint64_t KV_CODES = 698688;
inline constexpr uint64_t KV_SCALES = 699712;
inline constexpr uint64_t WKV = 699776;
inline constexpr uint64_t SKV = 765312;
inline constexpr uint64_t KV_SUM = 767360;
inline constexpr uint64_t KV_ROTATION = 783744;
inline constexpr uint64_t ARENA_BYTES = 785792;
}  // namespace layout
