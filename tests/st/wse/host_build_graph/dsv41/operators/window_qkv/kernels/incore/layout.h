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

namespace window_qkv {
inline constexpr unsigned Devices = 4;
inline constexpr unsigned PeCount = 4;
inline constexpr unsigned QueryOwners = 64;
inline constexpr unsigned KvOwners = 40;
inline constexpr unsigned ReduceOwners = 32;
inline constexpr unsigned GmOffset = 4096;
inline constexpr unsigned ReduceOffset = 655360;

inline constexpr unsigned Qr = 0;
inline constexpr unsigned Qs = 10240;
inline constexpr unsigned Wq = 10624;
inline constexpr unsigned Sq = 665984;
inline constexpr unsigned Rotation = 686464;
inline constexpr unsigned Query = 688512;
inline constexpr unsigned Norm = 696704;
inline constexpr unsigned X = 698752;
inline constexpr unsigned Xs = 699776;
inline constexpr unsigned Wkv = 699904;
inline constexpr unsigned Skv = 765440;
inline constexpr unsigned Partial = 767488;
inline constexpr unsigned ArenaBytes = 783872;

inline constexpr unsigned KvElements = 8 * 512;
inline constexpr unsigned KvElementsPerPe = KvElements / PeCount;
inline constexpr unsigned SumChunk = KvElementsPerPe / ReduceOwners;
static_assert(SumChunk * ReduceOwners == KvElementsPerPe);
static_assert(ReduceOffset == KvOwners * KvElements * sizeof(float));
static_assert(ArenaBytes == Partial + KvElements * sizeof(float));
}  // namespace window_qkv
