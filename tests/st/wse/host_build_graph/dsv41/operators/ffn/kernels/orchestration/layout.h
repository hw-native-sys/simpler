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
#include <wse/collective_requirements.h>
#include "../../../../common/peer_binding.h"
namespace dsv41::ffn {
// The Host reserves 64-byte notification slices and only relay ranks have scratch.
// Check every rank at one eight-token capacity unit. Payloads scale with capacity.
constexpr bool collective_storage(unsigned up, unsigned down, unsigned width) {
    const auto q = wse::uniform_requirements(up, 8 * (2304 / up), wse::allgather_requirements);
    const auto s = wse::uniform_requirements(up, 8 * (2304 / up / 32), wse::allgather_requirements);
    const unsigned counters = up == 24 ? 5 : 6;
    if (q.scratch_bytes || s.scratch_bytes || q.counter_count > counters || s.counter_count > counters ||
        q.alignment > 64 || s.alignment > 64 || wse::collective_counter_bytes(counters) > 64)
        return false;
    for (unsigned rank = 0; rank < down; ++rank) {
        const auto req = wse::gather_requirements(down, rank, 8 * width * 2);
        unsigned children = 0;
        for (unsigned step = 1; step < down && !(rank % (2 * step)) && rank + step < down; step *= 2)
            ++children;
        const unsigned blocks = rank && children ? std::min(rank & -rank, down - rank) : 0;
        if (req.scratch_bytes > blocks * 8 * width * 2 || req.counter_count > children ||
            wse::collective_counter_bytes(children) > 64 || req.alignment > 64)
            return false;
    }
    return true;
}
static_assert(collective_storage(24, 80, 64) && collective_storage(36, 40, 128));

struct FanoutEntry {
    uint32_t q_off;
    uint32_t s_off;
    uint32_t notify_off;
};
static_assert(sizeof(FanoutEntry) == 12);

struct PubEntry {
    uint32_t local_off;
    uint32_t stage_off;
    uint32_t notify_off;
};
static_assert(sizeof(PubEntry) == 12);

struct Layout {
    uint32_t gate_w, gate_s, up_w, up_s, hidden;
    uint32_t input_plan, input_notify;
    uint32_t up_stage_q, up_stage_s, up_notify_q, up_notify_s;
    uint32_t up_lanes_q, up_lanes_s;
    struct Slot {
        uint32_t input, source, q, s, w, ws, local, output, packed;
        uint32_t fanout_lanes, fanout_notify;
        uint32_t pub_lanes, pub_scratch, pub_stage, pub_notify;
    } slots[4];
};
static_assert(sizeof(Layout) == 73 * 4);

struct CombineSources {
    peer::Endpoint packed[4], selection[8], post_z, coefficients, remote;
};
static_assert(std::is_standard_layout_v<CombineSources> && std::is_trivially_copyable_v<CombineSources>);
static_assert(sizeof(CombineSources) == 15 * sizeof(peer::Endpoint));
inline constexpr unsigned XBytes = 8 * 4 * 64 * 2;
inline constexpr unsigned OutputBytes = XBytes + 8 * 4 * sizeof(float);
inline constexpr unsigned CoefficientScratch = 4 * 24 * sizeof(float);
inline constexpr unsigned SharedScratch = 8 * 64 * 2;
inline constexpr unsigned CombineFrameBytes = OutputBytes + SharedScratch;
}  // namespace dsv41::ffn
