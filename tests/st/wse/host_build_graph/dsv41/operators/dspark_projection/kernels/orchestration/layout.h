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
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::projection {
constexpr unsigned Ranks = 80, Width = 15360, Payload = 8 * sizeof(float);
constexpr auto Req = wse::uniform_requirements(Ranks, Payload, wse::allreduce_requirements<float>);
// Per-core collective state for the lifetime of one invocation.
struct alignas(64) Workspace {
    uint16_t raw[8][64];
    float partial[8], total[8];
    uint32_t valid, ready;
    wse::CollectiveGroup<Ranks> group;
    std::array<wse::CollectiveBuffer, Ranks> buffers;
    alignas(64) uint8_t scratch[Req.scratch_bytes];
    alignas(64) uint8_t counters[wse::collective_counter_bytes(Req.counter_count)];
};
static_assert(sizeof(Workspace) <= 16384);
constexpr wse::CollectiveBuffer buffer(uint32_t base) {
    return {base + unsigned(offsetof(Workspace, partial)),  Payload,
            base + unsigned(offsetof(Workspace, total)),    Payload,
            base + unsigned(offsetof(Workspace, scratch)),  Req.scratch_bytes,
            base + unsigned(offsetof(Workspace, counters)), Req.counter_count};
}
}  // namespace dsv41::projection
