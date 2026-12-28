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
#include <type_traits>
#include "../../../../common/peer_binding.h"
namespace dsv41::ffn {
struct Layout {
    uint32_t gate_w, gate_s, up_w, up_s, hidden;
    struct Slot {
        uint32_t input, source, q, s, w, ws, local, hidden_peers, output, published, packed;
    } slots[4];
};
static_assert(sizeof(Layout) == 49 * 4);

struct CombineSources {
    peer::Endpoint packed[4], selection[8], post_z, coefficients;
};
static_assert(std::is_standard_layout_v<CombineSources> && std::is_trivially_copyable_v<CombineSources>);
static_assert(sizeof(CombineSources) == 14 * sizeof(peer::Endpoint));
// The legacy table appends a caller-provided EP return endpoint.
inline constexpr unsigned table_bytes(bool ep2) { return sizeof(CombineSources) + (ep2 ? 0 : sizeof(peer::Endpoint)); }
inline constexpr unsigned epoch(uint64_t control) { return (control >> 3) & 63; }
inline constexpr unsigned peer_device(uint64_t control) { return control >> 9; }
inline constexpr unsigned window_id(unsigned rank) { return 500 + rank * 3; }
inline constexpr unsigned ReturnBytes = 8 * 3 * 64 * 2;
inline constexpr unsigned ExchangeBytes = ReturnBytes * 2 + 2 * sizeof(uint32_t);
inline constexpr unsigned XBytes = 8 * 4 * 64 * 2;
inline constexpr unsigned OutputBytes = XBytes + 8 * 4 * sizeof(float);
inline constexpr unsigned CoefficientScratch = 4 * 24 * sizeof(float);
inline constexpr unsigned SharedScratch = 8 * 64 * 2;
inline constexpr unsigned CombineFrameBytes = OutputBytes + SharedScratch;
}  // namespace dsv41::ffn
