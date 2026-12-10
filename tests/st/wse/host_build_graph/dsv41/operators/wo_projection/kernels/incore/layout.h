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
namespace wo_projection {
inline constexpr uint64_t Codes = 0;
inline constexpr uint64_t Scales = 32768;
inline constexpr uint64_t Wa = 33792;
inline constexpr uint64_t Sa = 558080;
inline constexpr uint64_t Wb = 574464;
inline constexpr uint64_t Sb = 1229824;
inline constexpr uint64_t Mid = 1250304;
inline constexpr uint64_t MidBf = 1254400;
inline constexpr uint64_t Q = 1256448;
inline constexpr uint64_t S = 1257472;
inline constexpr uint64_t Partial = 1257600;
inline constexpr uint64_t Complete = 1421440;
inline constexpr uint64_t Scratch = 1503360;
inline constexpr uint64_t Output = 1503872;
inline constexpr uint64_t ArenaBytes = 1504896;
inline constexpr uint64_t PartialBytes = 163840;
inline constexpr uint64_t CompleteBytes = 81920;
inline constexpr uint64_t PublishedPartial = 0;
inline constexpr uint64_t Reduced = 10485760;
inline constexpr uint64_t PublishedComplete = 10649600;
inline constexpr uint64_t GmBytes = 15892480;
}  // namespace wo_projection
