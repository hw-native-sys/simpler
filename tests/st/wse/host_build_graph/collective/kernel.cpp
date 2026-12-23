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
    for (unsigned r = 0; r < 8; ++r) {
        auto &b = sparse[r];
        b.src_bytes = 320;
        b.dst_offset = b.src_offset + 128;
        b.dst_bytes = 64;
        gather_blocks[r] = {r % 2 ? 256u : 0u, 8 * r, 8};
    }
    const auto r = group.rank();
    auto send = [&](unsigned delta, unsigned src, unsigned dst) {
        const auto peer = (r + delta) % 8;
        return wse::AllToAllVSend{
            peer, sparse[r].src_offset + src, sparse[peer].dst_offset + dst, 32, sparse[peer].notify_offset
        };
    };
    const wse::AllToAllVSend sends[] = {send(1, 0, 0), send(2, 256, 32)};
    const wse::AllToAllVReceive receive{sparse[r].notify_offset, 64};
    auto bad_copy = send(0, 0, 0);
    bad_copy.dst_offset = bad_copy.src_offset + 31;
    expect_invalid([&] {
        wse::alltoallv(args, group, &bad_copy, 1, {});
    });
    auto bad = sparse;
    bad[7].dst_offset = bad[7].src_offset + 193;
    expect_invalid([&] {
        wse::allgatherv(args, group, bad, gather_blocks);
    });
    wse::alltoallv(args, group, sends, 2, receive);
    for (auto &b : sparse) {
        b.dst_offset += 64;
        b.notify_offset += wse::collective_counter_bytes(1);
        b.counter_count = 1;
    }
    wse::allgatherv(args, group, sparse, gather_blocks);
}

// Each completed invocation sends a longer prefix on the same channel.
static void check_replay(const int64_t *args, const wse::Group &group) {
    const auto rank = group.rank();
    const auto &window = wse::detail::rank_window(args, group, rank);
    constexpr uint32_t src = 501000, dst = 501032, state = 501064;
    auto &length = *reinterpret_cast<uint32_t *>(window.base + state + 8);
    length += 4;
    const wse::AllToAllVSend send{(rank + 1) % 8, src, dst, length, state};
    auto overlap = send;
    overlap.dst_offset = state + 4;  // Only the software target overlaps.
    expect_invalid([&] {
        wse::alltoallv(args, group, &overlap, 1, {state, length});
    });
    wse::alltoallv(args, group, &send, 1, {state, length});

    // An exhausted channel must reject the next target without wrapping it.
    auto *exhausted = reinterpret_cast<uint32_t *>(window.base + state + 16);
    exhausted[0] = exhausted[1] = UINT32_MAX;
    try {
        wse::alltoallv(args, group, nullptr, 0, {state + 16, 1});
    } catch (const std::out_of_range &) {
        if (exhausted[1] == UINT32_MAX) return;
    }
    throw std::logic_error("Collective threshold wrapped");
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
        wse::alltoallv(args, group, nullptr, 0, {});
    });
    wse::dma_wait_source(args, ticket);
}

extern "C" void kernel_entry(int64_t *args) {
    auto group = wse::init_group(args, 0);
    check_busy_pe(args, group);
    check_sparse(args, group);
    check_replay(args, group);
    const auto rank = group.rank();
    std::array<wse::AllToAllVSend, 8> sends{};
    unsigned count = 0, incoming = 0;
    for (unsigned peer = 0; peer < 8; ++peer) {
        const auto bytes = 4 * ((rank + peer) % 5);
        if (!bytes) continue;
        sends[count++] = {
            peer, aav[rank].src_offset + 16 * peer, aav[peer].dst_offset + 16 * rank, bytes, aav[peer].notify_offset
        };
        if (peer != rank) incoming += bytes;
    }
    const wse::AllToAllVReceive receive{aav[rank].notify_offset, incoming};
    const wse::AllToAllVSend overlap[] = {sends[0], sends[0]};
    expect_invalid([&] {
        wse::alltoallv(args, group, overlap, 2, receive);
    });
    auto invalid = sends[0];
    invalid.dst_rank = group.size();
    expect_invalid([&] {
        wse::alltoallv(args, group, &invalid, 1, receive);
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
    wse::alltoallv(args, group, sends.data(), count, receive);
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
