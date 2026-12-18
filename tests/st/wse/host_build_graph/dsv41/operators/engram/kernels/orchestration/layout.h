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
namespace layout {
constexpr unsigned Stats = 0, SourcePacket = 512, SourceRows = 13184;
constexpr unsigned Packet = 13376, Weight = 64064, WeightScales = 2030144, GateWeight = 2091584, ImageMask = 2092608;
constexpr unsigned Value = 2092672, Y = 2093696, KV = 2097792;
constexpr unsigned Windows = 2102912, Multipliers = 2102944, Buckets = 2102976, Offsets = 2103072, Count = 2103168;
constexpr unsigned TableIds = 2103232, TableCodes = 2103424, TableScales = 2115712;
constexpr unsigned Rows = 2116096, Codes = 2116864, Scales = 2166016, Arena = 2167552;
}  // namespace layout
