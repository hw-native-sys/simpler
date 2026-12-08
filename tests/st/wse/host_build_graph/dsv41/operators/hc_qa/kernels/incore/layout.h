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
namespace hcqa {
inline constexpr uint64_t X = 0;
inline constexpr uint64_t PreMix = 4096;
inline constexpr uint64_t Fn = 4224;
inline constexpr uint64_t Gamma = 28800;
inline constexpr uint64_t Scales = 28928;
inline constexpr uint64_t Bias = 29056;
inline constexpr uint64_t Wqa = 29184;
inline constexpr uint64_t Wscale = 111104;
inline constexpr uint64_t Y = 113664;
inline constexpr uint64_t Norm = 114688;
inline constexpr uint64_t Q = 115712;
inline constexpr uint64_t Qscale = 116224;
inline constexpr uint64_t Qa = 116352;
inline constexpr uint64_t Coefficients = 136832;
inline constexpr uint64_t Statistics = 137600;
inline constexpr uint64_t Packed = 138624;
inline constexpr uint64_t CubeA = 179584;
inline constexpr uint64_t CubeAs = 196992;
inline constexpr uint64_t CubeOut = 197632;
inline constexpr uint64_t Scratch = 203776;
inline constexpr uint64_t DmaStage = 204288;
inline constexpr uint64_t ArenaBytes = 245760;
}  // namespace hcqa
