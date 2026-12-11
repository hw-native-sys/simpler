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
namespace hcffn {
inline constexpr uint64_t Residual = 0;
inline constexpr uint64_t Attention = 8192;
inline constexpr uint64_t Previous = 9216;
inline constexpr uint64_t Fn = 9984;
inline constexpr uint64_t Gamma = 42752;
inline constexpr uint64_t Scales = 42880;
inline constexpr uint64_t Bias = 43008;
inline constexpr uint64_t PostZ = 43136;
inline constexpr uint64_t Norm = 47232;
inline constexpr uint64_t Statistics = 48256;
inline constexpr uint64_t Coefficients = 49280;
// Preserve the arena ABI; [50048, 58240) is reserved.
inline constexpr uint64_t CubeOutput = 58240;
inline constexpr uint64_t Scratch = 62336;
inline constexpr uint64_t DmaStage = 62848;
inline constexpr uint64_t ArenaBytes = 103808;
inline constexpr uint64_t ExchangeBytes = 2 * 80 * 8 * 32 * 4;
}  // namespace hcffn
