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
#include <pto/pto-inst.hpp>
#include <wse/dma.h>
#include <wse/tstore_with_notify.h>
#include "inbox.h"
#include "tensor.h"

namespace {
constexpr unsigned Elements = 32 * 32, TileBytes = Elements * sizeof(float), Event = 6;
struct Inbox {
    float *data;
    uintptr_t key;
};
using Tile = pto::VecTileM32<float, 32, 32>;
using GM = pto::global_tensor<float, pto::RowMajor<32, 32>>;

float *data(int64_t descriptor) {
    const auto &t = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<float *>(t.buffer.addr) + t.start_offset;
}

Inbox inbox(const int64_t *args, unsigned dst, unsigned round = 0) {
    return {data(args[1 + dst]) + round * Cores * Elements, inbox_key(args, dst, round)};
}

GM slot(float *base, unsigned index) { return GM(base + index * Elements); }

void copy_tile(GM dst, GM src) {
    Tile tile;
    pto::TLOAD(tile, src);
    pto::TSTORE(dst, tile);
}

// Each sender owns one slot on the destination. A self-copy is already visible on return.
void send(const int64_t *args, Inbox dst, unsigned rank, Tile &tile, bool remote = true) {
    auto target = slot(dst.data, rank);
    if (remote) wse::tstore_publish(args, target, tile, dst.key);
    else pto::TSTORE(target, tile);
}

void two_producers(const int64_t *args, unsigned rank, float *input, float *output) {
    const auto dst = inbox(args, 2);
    if (rank < 2) {
        Tile lhs, rhs, sum;
        pto::TLOAD(lhs, slot(input, rank));
        pto::TLOAD(rhs, slot(input, rank + 2));
        pto::TADD(sum, lhs, rhs);
        if (rank == 0) {
            // Stage in local SRAM and let the DMA contribute the first tile.
            auto *local = inbox(args, rank).data;
            auto staging = slot(local, 0);
            pto::TSTORE(staging, sum);
            const auto src = reinterpret_cast<uintptr_t>(local);
            const auto target = reinterpret_cast<uintptr_t>(dst.data);
            const auto ticket = wse::dma_submit(args, {target, src, 1, TileBytes, 0, 0, dst.key});
            wse::dma_wait_source(args, ticket);
        } else {
            // Core 1 publishes the second tile after its synchronous store.
            send(args, dst, rank, sum);
        }
    } else if (rank == 2) {
        const auto sa = wse::bind_sa(args);
        sa.subscribe(dst.key, 2 * TileBytes, Event);
        sa.wait(Event);
        for (unsigned src = 0; src < 2; ++src)
            copy_tile(slot(output, src), slot(dst.data, src));
    }
}

void all_gather(const int64_t *args, unsigned rank, float *input, float *output) {
    const auto sa = wse::bind_sa(args);
    // A fast sender can start the next round before a peer has received this one.
    for (unsigned round = 0; round < GatherRounds; ++round) {
        Tile tile;
        pto::TLOAD(tile, slot(input, round * Cores + rank));
        for (unsigned dst = 0; dst < Cores; ++dst)
            send(args, inbox(args, dst, round), rank, tile, dst != rank);
        const auto local = inbox(args, rank, round);
        sa.subscribe(local.key, (Cores - 1) * TileBytes, Event);
        sa.wait(Event);
        for (unsigned src = 0; src < Cores; ++src)
            copy_tile(slot(output, (round * Cores + rank) * Cores + src), slot(local.data, src));
    }
}

void reduce_sum(const int64_t *args, unsigned rank, float *input, float *output) {
    const auto dst = inbox(args, 0);
    if (rank != 0) {
        Tile tile;
        pto::TLOAD(tile, slot(input, rank));
        send(args, dst, rank, tile);
        return;
    }
    const auto sa = wse::bind_sa(args);
    sa.subscribe(dst.key, (Cores - 1) * TileBytes, Event);
    Tile sum, peer;
    pto::TLOAD(sum, slot(input, 0));
    sa.wait(Event);
    for (unsigned src = 1; src < Cores; ++src) {
        pto::TLOAD(peer, slot(dst.data, src));
        pto::TADD(sum, sum, peer);
    }
    auto root = slot(output, 0);
    pto::TSTORE(root, sum);
}

void all_to_all(const int64_t *args, unsigned rank, float *input, float *output) {
    for (unsigned dst = 0; dst < Cores; ++dst) {
        Tile tile;
        pto::TLOAD(tile, slot(input, rank * Cores + dst));
        send(args, inbox(args, dst), rank, tile, dst != rank);
    }
    const auto sa = wse::bind_sa(args);
    const auto local = inbox(args, rank);
    sa.subscribe(local.key, (Cores - 1) * TileBytes, Event);
    sa.wait(Event);
    for (unsigned src = 0; src < Cores; ++src)
        copy_tile(slot(output, rank * Cores + src), slot(local.data, src));
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const unsigned rank = get_block_idx(args);
    const auto operation = static_cast<Operation>(args[6]);
    auto *input = data(args[0]), *output = data(args[5]);
    switch (operation) {
    case Operation::TwoProducers:
        two_producers(args, rank, input, output);
        break;
    case Operation::AllGather:
        all_gather(args, rank, input, output);
        break;
    case Operation::ReduceSum:
        reduce_sum(args, rank, input, output);
        break;
    case Operation::AllToAll:
        all_to_all(args, rank, input, output);
        break;
    default:
        throw std::invalid_argument("unknown SA example");
    }
}
