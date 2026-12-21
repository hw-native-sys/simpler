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
#include <pto/pto-inst.hpp>
#include <cstdint>
#include <type_traits>

namespace dsv41 {
// Each PE owns both nibbles of every output byte. Publish whole bytes so
// the first store never needs the previous contents of the record.
template <int StrideBytes, class Group>
[[gnu::always_inline]] inline void store_fp4_group32(uint8_t *dst, Group &packed) {
    static_assert(std::is_same_v<typename Group::DType, __fp4_e2m1x2>);
    static_assert(Group::Loc == pto::Location::Vec && Group::Cols == 32 && Group::ValidCol == 32);
    static_assert(Group::BFractal == pto::BLayout::CubeM16 || Group::BFractal == pto::BLayout::CubeM32);
    static_assert(StrideBytes >= 16);
    using Bytes = pto::Tile<pto::Location::Vec, uint8_t, Group::Rows, 16, Group::BFractal, pto::DYNAMIC, 16>;
    static_assert(Group::LogicalTileBytes == Bytes::LogicalTileBytes);
    const int rows = packed.GetValidRow();
    Bytes bytes(rows);
    // Select all four bytes of each word in logical order, including on M16.
    // Channel 2i occupies the low nibble and channel 2i+1 the high nibble.
    pto::TUNPACK(bytes, packed, 0x0400);
    pto::global_tensor<uint8_t, pto::RowMajor<pto::DYNAMIC, pto::DYNAMIC>> output(dst, rows, 16, StrideBytes);
    pto::TSTORE(output, bytes);
}
}  // namespace dsv41
