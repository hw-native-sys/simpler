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
namespace wi {
inline constexpr uint64_t Fa = 0, Heads = 32768, Rotation = 40960, Packet = 43008, Codes = 76800, Scales = 109568;
inline constexpr uint64_t Prefix = 110592, Observe = 110720, Bytes = 110848;
inline constexpr uint64_t GmFa = 0, GmPacket = 524288, GmBytes = 794624;
inline constexpr uint32_t Roots[16] = {0, 1, 3, 4, 30, 31, 33, 34, 60, 61, 63, 64, 90, 91, 93, 94};
}  // namespace wi
