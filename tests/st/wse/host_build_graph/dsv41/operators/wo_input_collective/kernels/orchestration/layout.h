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

#include <wse/collective.h>
#include "../../../wo_input/kernels/orchestration/layout.h"

namespace layout::wo_input {
// Before unpacking, the contiguous code and scale arrays can hold one full group.
constexpr unsigned Heads = 8, Packet = 4224, Codes = 4096, Scales = 128;
static_assert(layout::PACKET + Heads * Packet <= layout::CODES);
static_assert(layout::CODES + Heads * Codes == layout::SCALES);
static_assert(layout::SCALES + Heads * Scales <= layout::ROOT);
constexpr uint32_t TAG_HEADS = 101;
constexpr uint32_t TAG_ROOT = 102;
constexpr uint32_t TAG_BROADCAST = 103;
constexpr uint32_t TAG_EXCHANGE_CODES = 104;
constexpr uint32_t TAG_EXCHANGE_SCALES = 105;
constexpr uint32_t TAG_TOKEN_CODES = 106;
constexpr uint32_t TAG_TOKEN_SCALES = 107;
constexpr uint32_t TAG_SCATTER_CODES = 108;
constexpr uint32_t TAG_SCATTER_SCALES = 109;
constexpr wse::DmaTag tags[][9] = {
    {{TAG_HEADS, layout::PACKET},
     {TAG_ROOT, layout::CODES},
     {TAG_BROADCAST, layout::PACKET},
     {TAG_EXCHANGE_CODES, layout::CODES},
     {TAG_EXCHANGE_SCALES, layout::SCALES},
     {TAG_TOKEN_CODES, layout::PACKET},
     {TAG_TOKEN_SCALES, layout::PACKET + Heads *Codes},
     {TAG_SCATTER_CODES, layout::CODES},
     {TAG_SCATTER_SCALES, layout::SCALES}}
};
// Simulator bounds follow table column order.
constexpr uint64_t capacities[] = {Heads * Packet, Heads *Packet, Heads *Packet, Codes, Scales,
                                   Heads *Codes,   Heads *Scales, Codes,         Scales};
}  // namespace layout::wo_input

namespace pto {
constexpr CollectiveApi<layout::wo_input::tags, layout::wo_input::capacities> dma_collective_async{{0}};
}  // namespace pto
