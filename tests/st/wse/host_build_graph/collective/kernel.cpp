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
#include <wse/collective.h>
#include "collective_test_group.h"

template <class F>
static void expect_invalid(F call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::logic_error("Invalid collective resources were accepted");
}

static void check_sparse(const int64_t *args, const TestTables &t) {
    const auto &group = t.group;
    // Only negative checks corrupt private copies. Deployed tables stay immutable.
    auto bad_copy = t.sparse_sends[0];
    bad_copy.dst_rank = group.rank();
    bad_copy.dst_offset = bad_copy.src_offset + 31;
    expect_invalid([&] {
        wse::alltoallv(args, group, &bad_copy, 1, {});
    });
    auto bad = t.sparse;
    bad[7].dst_offset = bad[7].src_offset + 193;
    expect_invalid([&] {
        wse::allgatherv(args, group, bad, t.gather_blocks);
    });
    wse::alltoallv(args, group, t.sparse_sends.data(), t.sparse_sends.size(), t.sparse_receive);
    wse::allgatherv(args, group, t.sparse, t.gather_blocks);
}

// Each completed invocation sends a longer prefix on the same channel.
static void check_replay(const int64_t *args, const TestTables &t) {
    const auto &group = t.group;
    const auto &window = wse::detail::rank_window(args, group, group.rank());
    constexpr auto state = REPLAY_STATE;
    auto &round = *reinterpret_cast<uint32_t *>(window.base + state + 8);
    const auto &send = t.replay.at(round++);
    const auto length = send.bytes;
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

static void check_busy_pe(const int64_t *args, const TestTables &t) {
    const auto &group = t.group;
    const auto base = wse::detail::validate_windows(args, group, t.aa);
    const auto r = group.rank();
    const auto peer = (r + 1) % 8;
    auto ticket = wse::dma_copy_async(args, {base[peer] + 500000, base[r], 1, 4, 4, 4});
    // A completed but unconsumed push still owns one of this PE's two slots.
    while (!wse::dma_test(args, ticket)) {}
    expect_invalid([&] {
        wse::alltoall(args, group, t.aa, 16);
    });
    expect_invalid([&] {
        wse::allgatherv(args, group, t.agv, t.agv_blocks);
    });
    expect_invalid([&] {
        wse::alltoallv(args, group, nullptr, 0, {});
    });
    wse::dma_wait_source(args, ticket);
}

static void check_collectives(int64_t *args, const TestTables &t) {
    const auto &group = t.group;
    check_busy_pe(args, t);
    check_sparse(args, t);
    check_replay(args, t);
    const wse::AllToAllVSend overlap[] = {t.sends[0], t.sends[0]};
    expect_invalid([&] {
        wse::alltoallv(args, group, overlap, 2, t.receive);
    });
    auto invalid = t.sends[0];
    invalid.dst_rank = group.size();
    expect_invalid([&] {
        wse::alltoallv(args, group, &invalid, 1, t.receive);
    });
    auto short_scratch = t.large;
    --short_scratch[7].scratch_bytes;
    expect_invalid([&] {
        wse::allreduce(args, group, short_scratch, 128 * 1024, wse::ReduceOp::SUM);
    });
    auto short_counters = t.large;
    short_counters[0].counter_count = 5;
    expect_invalid([&] {
        wse::allreduce(args, group, short_counters, 128 * 1024, wse::ReduceOp::SUM);
    });
    auto short_relay = t.scatter;
    short_relay[4].scratch_bytes = 63;
    expect_invalid([&] {
        wse::scatter(args, group, short_relay, 16);
    });
    auto short_gather = t.gather;
    short_gather[0].counter_count = 2;
    expect_invalid([&] {
        wse::gather(args, group, short_gather, 16);
    });
    expect_invalid([&] {
        wse::allgather(args, group, t.ag, 33);
    });
    wse::broadcast(args, group, t.broadcast, 131);
    wse::gather(args, group, t.gather, 16);
    wse::scatter(args, group, t.scatter, 16);
    wse::allgather(args, group, t.ag, 16);
    wse::alltoall(args, group, t.aa, 16);
    wse::allgatherv(args, group, t.agv, t.agv_blocks);
    wse::alltoallv(args, group, t.sends.data(), t.count, t.receive);
    wse::reduce(args, group, t.reduce, 132, wse::ReduceOp::SUM);
    wse::reduce_scatter(args, group, t.rs, 16, wse::ReduceOp::SUM);
    wse::allreduce(args, group, t.ar, 256, wse::ReduceOp::SUM);
    wse::allreduce(args, group, t.tail, 12, wse::ReduceOp::SUM);
    wse::allreduce(args, group, t.large, 128 * 1024, wse::ReduceOp::SUM);
    wse::allreduce(args, group, t.maximum, 16, wse::ReduceOp::MAX);
    wse::allreduce(args, group, t.minimum, 16, wse::ReduceOp::MIN);
}

static void check_subgroup(int64_t *args, const TestTables &t) {
    const auto &subgroup = t.subgroup;
    wse::allreduce(args, subgroup, t.six, 36, wse::ReduceOp::SUM);
    wse::broadcast(args, subgroup, t.broadcast6, 16);
    wse::gather(args, subgroup, t.gather6, 16);
    wse::scatter(args, subgroup, t.scatter6, 16);
    wse::allgather(args, subgroup, t.ag6, 16);
    wse::reduce(args, subgroup, t.reduce6, 16, wse::ReduceOp::SUM);
    wse::reduce_scatter(args, subgroup, t.rs6, 16, wse::ReduceOp::SUM);
}

extern "C" void kernel_entry(int64_t *args) {
    const auto &window = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &t = *reinterpret_cast<const TestTables *>(window.buffer.addr + TABLE_OFFSET);
    const auto &group = t.group;
    auto wrong = group;
    wrong.local_rank = (group.rank() + 1) % group.size();
    expect_invalid([&] {
        wse::broadcast(args, wrong, t.broadcast, 131);
    });
    check_collectives(args, t);
    if (group.rank() < 6) check_subgroup(args, t);
}
