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

namespace full_wave_test {

enum class Scenario : int32_t { Mix, AicFanin, AicDefer, Aiv, WindowHandoff, MixWithSide };

// Eight plain Cube calls, a Cube call with a separate Vector input, then a MIX entry.
inline constexpr int32_t kHandoffWaitWave = 8;
inline constexpr int32_t kMixRoles = 3;
inline constexpr int32_t kVectorRoles = 2;
inline constexpr int32_t kSlotWords = 32;
inline constexpr int32_t kDeferredClaimSlot = 2 * kSlotWords;
inline constexpr int32_t kWaveBase = 3 * kSlotWords;
inline constexpr int32_t kSideWave = -1;
inline constexpr int32_t kSideValue = 41;
inline constexpr int32_t kDeferredClaimed = 1;
inline constexpr int32_t kBadInput = -2;

}  // namespace full_wave_test
