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
#include "tensor.h"
#include "intrinsic.h"
#include "layout.h"

// Successive rounds with rank-local offsets. All members synchronize
// before the next submission, including ranks without an output.
extern "C" void kernel_entry(int64_t *args) {
    if (get_pe_id() != 0) return;
    using namespace pto;
    const auto group = wse::init_group(args, 0);
    const auto rank = group.rank();
    constexpr DmaOp copy{DmaAccess::Write};
    constexpr DmaOp sum{DmaAccess::Write, DmaDelivery::Unicast, DmaAtomicOp::None, DmaReduceOp::Sum, DmaType::F32};
    constexpr auto traffic = DmaTrafficClass::Deterministic;
    const DmaAddr src{rank * 4};
    auto run = [&](uint32_t tag_id, DmaCollective kind, DmaAddr input, DmaOp op, size_t bytes = 8) {
        dma_collective_async(input, bytes, kind, group, op, traffic, tag_id);
        group.sync();
    };
    run(layout::TAG_SUM, DmaCollective::AllReduce, src, sum);
    run(layout::TAG_ALL_GATHER, DmaCollective::AllGather, src, copy);
    run(layout::TAG_GATHER, DmaCollective::Gather, src, copy);
    // Two waves reuse the same inbox, with a short final stripe.
    run(layout::TAG_REDUCE, DmaCollective::Reduce, src, sum, 1016);
    run(layout::TAG_BROADCAST, DmaCollective::Broadcast, rank ? kDmaUnused : src, copy);
    // Reuse the same fixed binding after sync. Three owners, including
    // a short final stripe, exercise the replica phase across different bases.
    run(layout::TAG_ALL_GATHER, DmaCollective::AllGather, src, copy);
    run(layout::TAG_WIDE_SUM, DmaCollective::AllReduce, src, sum, 1032);

    const unsigned n = group.size();
    run(layout::TAG_SCATTER, DmaCollective::Scatter, rank ? kDmaUnused : src, copy);
    run(layout::TAG_REDUCE_SCATTER, DmaCollective::ReduceScatter, src, sum);
    run(layout::TAG_EXCHANGE, DmaCollective::AllToAll, src, copy, 8);

    // A single multicast displacement shared by all receivers.
    const DmaLayout gather{{4 * rank, 16 * (n - 1 - rank), 4 * (rank % 4)}};
    dma_collective_async(src, gather, DmaCollective::AllGatherV, group, copy, traffic, layout::TAG_GATHER_V);
    group.sync();

    // Rank 0 has no sends. The last rank has no receives.
    DmaLayout exchange(n);
    for (unsigned j = 0; j < n; ++j) {
        const unsigned bytes = !rank || j + 1 == n ? 0 : 4 * ((rank + 2 * j) % 4);
        exchange[j] = {16 * j, 16 * ((n - 1 - rank + j) % n), bytes};
    }
    dma_collective_async(src, exchange, DmaCollective::AllToAllV, group, copy, traffic, layout::TAG_EXCHANGE_V);
    group.sync();

    // Changing group after sync must select the new table for the same tag.
    const auto second = wse::init_group(args, 1);
    dma_collective_async(
        rank ? kDmaUnused : DmaAddr{16}, 8, DmaCollective::Broadcast, second, copy, traffic, layout::TAG_BROADCAST
    );
    second.sync();
}
