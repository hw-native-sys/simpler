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
#include "layout.h"
template <class F>
static void expect_invalid(F call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::logic_error("Invalid collective resources were accepted");
}

static void check_sparse(const int64_t *args, const wse::Group &group) {
    // Source capacity covers both reads and the hole in which the result lands.
    auto sparse = place<8>(120);
    wse::DmaLayout<8> gather_blocks{};
    std::array<wse::DmaLayout<8>, 8> exchange{};
    for (unsigned r = 0; r < 8; ++r) {
        auto &b = sparse[r];
        b.src_bytes = 320;
        b.dst_offset = b.src_offset + 128;
        b.dst_bytes = 64;
        gather_blocks[r] = {r % 2 ? 256u : 0u, 8 * r, 8};
        exchange[r][(r + 1) % 8] = {0, 0, 32};
        exchange[r][(r + 2) % 8] = {256, 32, 32};
    }
    auto bad = sparse;
    bad[7].dst_offset = bad[7].src_offset + 31;
    expect_invalid([&] {
        wse::alltoallv(args, group, bad, exchange);
    });
    bad[7].dst_offset = bad[7].src_offset + 193;
    expect_invalid([&] {
        wse::allgatherv(args, group, bad, gather_blocks);
    });
    wse::alltoallv(args, group, sparse, exchange);
    for (auto &b : sparse) {
        b.dst_offset += 64;
        b.notify_offset += 4;
    }
    wse::allgatherv(args, group, sparse, gather_blocks);
}

static void check_busy_pe(const int64_t *args, const wse::Group &group) {
    const auto base = wse::detail::validate_windows(args, group, aa);
    const auto r = group.rank();
    const auto peer = (r + 1) % 8;
    auto ticket = wse::dma_submit(args, {base[r] + 500000, base[peer], 1, 4, 4, 4});
    // A completed but unconsumed pull still owns one of this PE's two slots.
    while (!wse::dma_test(args, ticket)) {}
    expect_invalid([&] {
        wse::alltoall(args, group, aa, 16);
    });
    expect_invalid([&] {
        wse::allgatherv(args, group, agv, agv_blocks);
    });
    expect_invalid([&] {
        wse::alltoallv(args, group, aav, aav_blocks);
    });
    wse::dma_wait_source(args, ticket);
}

extern "C" void kernel_entry(int64_t *args) {
    auto group = wse::init_group(args, 0);
    check_busy_pe(args, group);
    check_sparse(args, group);
    // All ranks must reject bad remote descriptors before any DMA is issued.
    auto overlap = aav_blocks;
    overlap[2][1].dst_offset = overlap[1][1].dst_offset;
    expect_invalid([&] {
        wse::alltoallv(args, group, aav, overlap);
    });
    auto short_scratch = large;
    --short_scratch[7].scratch_bytes;
    expect_invalid([&] {
        wse::allreduce(args, group, short_scratch, 128 * 1024, wse::ReduceOp::SUM);
    });
    auto short_counters = large;
    short_counters[0].counter_count = 5;
    expect_invalid([&] {
        wse::allreduce(args, group, short_counters, 128 * 1024, wse::ReduceOp::SUM);
    });
    auto short_relay = scatter;
    short_relay[4].scratch_bytes = 63;
    expect_invalid([&] {
        wse::scatter(args, group, short_relay, 16);
    });
    auto short_gather = gather;
    short_gather[0].counter_count = 2;
    expect_invalid([&] {
        wse::gather(args, group, short_gather, 16);
    });
    expect_invalid([&] {
        wse::allgather(args, group, ag, 33);
    });
    wse::broadcast(args, group, broadcast, 131);
    wse::gather(args, group, gather, 16);
    wse::scatter(args, group, scatter, 16);
    wse::allgather(args, group, ag, 16);
    wse::alltoall(args, group, aa, 16);
    wse::allgatherv(args, group, agv, agv_blocks);
    wse::alltoallv(args, group, aav, aav_blocks);
    wse::reduce(args, group, reduce, 132, wse::ReduceOp::SUM);
    wse::reduce_scatter(args, group, rs, 16, wse::ReduceOp::SUM);
    wse::allreduce(args, group, ar, 256, wse::ReduceOp::SUM);
    wse::allreduce(args, group, tail, 12, wse::ReduceOp::SUM);
    wse::allreduce(args, group, large, 128 * 1024, wse::ReduceOp::SUM);
    wse::allreduce(args, group, maximum, 16, wse::ReduceOp::MAX);
    wse::allreduce(args, group, minimum, 16, wse::ReduceOp::MIN);
    if (group.rank() < 6) {
        auto subgroup = wse::init_group(args, 1);
        wse::allreduce(args, subgroup, six, 36, wse::ReduceOp::SUM);
        wse::broadcast(args, subgroup, broadcast6, 16);
        wse::gather(args, subgroup, gather6, 16);
        wse::scatter(args, subgroup, scatter6, 16);
        wse::allgather(args, subgroup, ag6, 16);
        wse::reduce(args, subgroup, reduce6, 16, wse::ReduceOp::SUM);
        wse::reduce_scatter(args, subgroup, rs6, 16, wse::ReduceOp::SUM);
    }
}
