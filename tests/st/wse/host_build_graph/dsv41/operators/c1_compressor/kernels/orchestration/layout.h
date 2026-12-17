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
inline constexpr uint64_t X = 0;
inline constexpr uint64_t W = 1024;
inline constexpr uint64_t PARTIAL = 66560;
inline constexpr uint64_t GAMMA = 82944;
inline constexpr uint64_t Q_SOURCE = 84992;
inline constexpr uint64_t Q_GATHER = 85312;
inline constexpr uint64_t LATENT = 102720;
inline constexpr uint64_t NORMALIZED = 110912;
inline constexpr uint64_t ROTATED = 111936;
inline constexpr uint64_t ROTATION = 112064;
inline constexpr uint64_t PAGES = 114112;
inline constexpr uint64_t MAIN = 118208;
inline constexpr uint64_t OBS = 118272;
inline constexpr uint64_t PROJECTION_OBS = OBS + 4 * 80 * 56;
inline constexpr uint64_t Q_OBS = PROJECTION_OBS + 4 * 80 * 56;
inline constexpr uint64_t LATENT_OBS = Q_OBS + 4 * 80 * 56;
inline constexpr uint64_t ARENA = 190080;
inline constexpr uint64_t PUBLISH_STATS = ARENA - 128;
}  // namespace layout
