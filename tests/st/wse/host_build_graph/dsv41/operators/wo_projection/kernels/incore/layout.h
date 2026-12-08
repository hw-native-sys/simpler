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
namespace wo {
inline constexpr uint64_t Codes = 0, Scales = 32768, Wa = 33792, Sa = 558080, Wb = 574464, Sb = 1229824;
inline constexpr uint64_t Mid = 1250304, Q = 1254400, S = 1255424, Partial = 1255552, Complete = 1419392;
inline constexpr uint64_t Scratch = 1501312, Stage = 1517696, Output = 1681536, Observe = 1682560, Bytes = 1682688;
inline constexpr uint64_t SharedPartial = 0, SharedReduced = 64ull * 8 * 5120 * 4,
                          SharedComplete = 2ull * 64 * 8 * 5120 * 4;
inline constexpr uint64_t SharedBytes = SharedComplete + 64ull * 8 * 5120 * 2;
}  // namespace wo
