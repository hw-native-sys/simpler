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
namespace index_qw_layout {
constexpr uint64_t Qr = 0;
constexpr uint64_t QrScales = 10240;
constexpr uint64_t X = 10560;
constexpr uint64_t QWeights = 11584;
constexpr uint64_t QScales = 93504;
constexpr uint64_t WWeights = 96064;
constexpr uint64_t Rotation = 100160;
constexpr uint64_t Query = 104256;
constexpr uint64_t Weight = 106304;
constexpr uint64_t Codes = 107328;
constexpr uint64_t ScaledWeights = 109504;
constexpr uint64_t LatentInput = 109632;
constexpr uint64_t Gamma = 126016;
constexpr uint64_t LatentOutput = 128064;
constexpr uint64_t LatentShards = 129088;
constexpr uint64_t Endpoints = 131072;
constexpr uint64_t ReduceObservations = 134912;
constexpr uint64_t ScanObservations = 152832;
constexpr uint64_t LatentObservations = 170752;
constexpr uint64_t KeyWeight = 173568;
constexpr uint64_t KeyGamma = 189952;
constexpr uint64_t KeyRotation = 190464;
constexpr uint64_t KeyPartial = 191488;
constexpr uint64_t KeyScratch = 193536;
constexpr uint64_t KeyRecords = 194176;
constexpr uint64_t KeyObservations = 206336;
constexpr uint64_t ArenaBytes = 229376;
}  // namespace index_qw_layout
