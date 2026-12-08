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
namespace window_qkv {
inline constexpr uint64_t Packet = 0;
inline constexpr uint64_t Prefix = 484096;
inline constexpr uint64_t Qr = 484480;
inline constexpr uint64_t Qs = 494720;
inline constexpr uint64_t Wq = 495104;
inline constexpr uint64_t Sq = 1150464;
inline constexpr uint64_t Rotation = 1170944;
inline constexpr uint64_t Query = 1172992;
inline constexpr uint64_t Qraw = 1181184;
inline constexpr uint64_t Norm = 1197568;
inline constexpr uint64_t X = 1279488;
inline constexpr uint64_t Xs = 1280512;
inline constexpr uint64_t Wkv = 1280640;
inline constexpr uint64_t Skv = 1346176;
inline constexpr uint64_t Partial = 1348224;
inline constexpr uint64_t Staging = 1364608;
inline constexpr uint64_t ArenaBytes = 1385088;
inline constexpr uint64_t SharedBytes = 40 * 8 * 512 * sizeof(float);
}  // namespace window_qkv
