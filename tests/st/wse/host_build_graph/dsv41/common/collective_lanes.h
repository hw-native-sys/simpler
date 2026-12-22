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

namespace dsv41 {
// Composition registers all four PEs in canonical Device/Core/PE order.
// Select one PE per Core in operator order without allocating more Group slots.
struct LaneEntry {
    uint32_t core_rank;
    uint32_t offset;
};
static_assert(sizeof(LaneEntry) == 8);

template <unsigned N>
class CollectiveLanes {
public:
    CollectiveLanes(wse::Group group, const LaneEntry *entries) :
        group_(group) {
        const auto me = group.rank(), size = group.size();
        for (unsigned i = 0; i < N; ++i) {
            if (entries[i].core_rank >= size / 4) throw std::invalid_argument("Invalid collective lane");
            indices_[i] = entries[i].core_rank * 4 + get_pe_id();
            if (indices_[i] == me) rank_ = i;
        }
        if (rank_ == N) throw std::invalid_argument("PE missing from collective lanes");
    }
    unsigned size() const { return N; }
    unsigned rank() const { return rank_; }
    auto member(unsigned i) const { return group_.member(indices_[i]); }

private:
    wse::Group group_;
    unsigned rank_ = N;
    std::array<unsigned, N> indices_{};
};
}  // namespace dsv41
