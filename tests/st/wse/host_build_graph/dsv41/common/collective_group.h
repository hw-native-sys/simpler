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
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <wse/collective_group.h>
#include <wse/group.h>

namespace dsv41 {

// Build a Core-based wse::CollectiveGroup<N> from a registered synchronization Group
// and an ordered table of parent PE indices prepared by Host deployment.
template <size_t N>
inline wse::CollectiveGroup<N> collective_group(const wse::Group &group, const std::array<uint32_t, N> &indices) {
    wse::CollectiveGroup<N> result{};
    const auto me = group.member(group.rank());
    bool found = false;
    for (uint32_t i = 0; i < N; ++i) {
        if (indices[i] >= group.size()) throw std::invalid_argument("Invalid collective rank mapping");
        const auto ep = group.member(indices[i]);
        result.members[i] = {ep.device_id, ep.core_id};
        if (ep.device_id == me.device_id && ep.core_id == me.core_id) {
            result.local_rank = i;
            found = true;
        }
    }
    if (!found) throw std::invalid_argument("Caller missing from collective group");
    return result;
}

}  // namespace dsv41
