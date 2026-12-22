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

// Each source PE0 pushes its row. Only the destination waits for its incoming bytes.
// A source may have no compute rank, so input exchange uses the full die.
inline void exchange_inputs(const int64_t *args, wse::Group group, const uint32_t *plan, uint32_t *counters) {
    if (get_pe_id() != 0 || !*plan) return;
    constexpr unsigned n = 120;
    std::array<LaneEntry, n> entries{};
    for (unsigned i = 0; i < n; ++i)
        entries[i].core_rank = i;
    CollectiveLanes<n> lanes(group, entries.data());
    const unsigned passes = *plan++;
    if (passes > 12) throw std::invalid_argument("Invalid input counter count");
    const unsigned rank = lanes.rank();
    for (unsigned step = 0; step < passes; ++step) {
        std::array<wse::CollectiveBuffer, n> buffers{};
        const unsigned count = *plan++;
        const auto *first = plan;
        for (unsigned i = 0; i < count; ++i, plan += 6) {
            const auto s = plan[0], d = plan[1], src = plan[2], dst = plan[3], bytes = plan[4];
            if (s >= n || d >= n || !bytes) throw std::invalid_argument("Invalid input block");
            auto &from = buffers[s];
            auto &to = buffers[d];
            from.src_offset = from.src_bytes ? std::min(from.src_offset, src) : src;
            to.dst_offset = to.dst_bytes ? std::min(to.dst_offset, dst) : dst;
            buffers[s].src_bytes = std::max(buffers[s].src_bytes, src + bytes);
            buffers[d].dst_bytes = std::max(buffers[d].dst_bytes, dst + bytes);
            if (s != d) {
                buffers[d].notify_offset = plan[5];
                buffers[d].counter_count = 1;
            }
        }
        // A rank without local work has no waits or sends in this pass.
        if (!buffers[rank].src_bytes && !buffers[rank].dst_bytes) continue;
        if (!counters && buffers[rank].dst_bytes) throw std::invalid_argument("Missing input frame");
        std::array<wse::DmaLayout<n>, n> blocks{};
        // HC input storage starts after the counters. Use the actual spans
        // so the prefix of a window is never treated as a receive buffer.
        for (auto &b : buffers) {
            b.src_bytes -= b.src_offset;
            b.dst_bytes -= b.dst_offset;
        }
        for (auto *p = first; p != plan; p += 6) {
            const auto s = p[0], d = p[1];
            blocks[s][d] = {p[2] - buffers[s].src_offset, p[3] - buffers[d].dst_offset, p[4]};
        }
        wse::alltoallv(args, lanes, buffers, blocks);
        if (buffers[rank].counter_count) counters[step] = 0;
    }
}
}  // namespace dsv41
