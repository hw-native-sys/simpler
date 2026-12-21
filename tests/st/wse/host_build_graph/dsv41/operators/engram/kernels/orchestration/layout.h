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
constexpr unsigned Stats = 0, Packet = 384, Weight = 51072, WeightScales = 2017152;
constexpr unsigned GateWeight = 2078592, ImageMask = 2079616, KV = 2079680;
constexpr unsigned Rows = KV + 5120, Codes = Rows + 768, Scales = Codes + 49152;
constexpr unsigned Windows = 0, Multipliers = 32, Buckets = 64, Offsets = 160, Count = 256, TableIds = 260;
constexpr unsigned lookup_base(unsigned rank, bool observe) {
    return !observe ? KV : (rank == 0 ? Scales + 1536 : Rows + 192);
}
constexpr unsigned table_codes(unsigned count) { return (TableIds + 4 * count + 63) / 64 * 64; }
}  // namespace layout
