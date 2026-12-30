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
#include <array>
#include <pto/pto-inst.hpp>
#include <wse/sa.h>
#include <wse/group.h>
#include "tensor.h"

namespace {
constexpr unsigned Cores = 4, Elements = 32 * 32, Event = 6;
enum class Operation : int64_t { TwoProducers, AllGather, ReduceSum, AllToAll };
using CounterKeys = std::array<uintptr_t, Cores>;
using Tile = pto::VecTileM32<float, 32, 32>;
using GM = pto::global_tensor<float, pto::RowMajor<32, 32>>;

float *data(int64_t descriptor) {
    const auto &t = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<float *>(t.buffer.addr) + t.start_offset;
}

GM slot(float *base, unsigned index) { return GM(base + index * Elements); }

void copy_tile(GM dst, GM src) {
    Tile tile;
    pto::TLOAD(tile, src);
    pto::TSTORE(dst, tile);
}

void two_producers(const wse::SaHandle &sa, uintptr_t key, unsigned rank, float *input, float *shared, float *output) {
    if (rank < 2) {
        Tile lhs, rhs, sum;
        pto::TLOAD(lhs, slot(input, rank));
        pto::TLOAD(rhs, slot(input, rank + 2));
        pto::TADD(sum, lhs, rhs);
        auto mine = slot(shared, rank);
        pto::TSTORE(mine, sum);
        sa.publish(key);
    } else if (rank == 2) {
        sa.subscribe(key, 2, Event);
        sa.wait(Event);
        for (unsigned src = 0; src < 2; ++src)
            copy_tile(slot(output, src), slot(shared, src));
    }
}

void all_gather(
    const wse::Group &group, const wse::SaHandle &sa, uintptr_t key, unsigned rank, float *input, float *shared,
    float *output
) {
    for (unsigned round = 0; round < 2; ++round) {
        copy_tile(slot(shared, rank), slot(input, round * Cores + rank));
        sa.publish(key);
        sa.subscribe(key, (round + 1) * Cores, Event);
        sa.wait(Event);
        for (unsigned src = 0; src < Cores; ++src)
            copy_tile(slot(output, (round * Cores + rank) * Cores + src), slot(shared, src));
        // No sender may overwrite a slot while another Core still reads this round.
        group.sync();
    }
}

void reduce_sum(const wse::SaHandle &sa, uintptr_t key, unsigned rank, float *input, float *shared, float *output) {
    if (rank != 0) {
        copy_tile(slot(shared, rank), slot(input, rank));
        sa.publish(key);
        return;
    }
    sa.subscribe(key, Cores - 1, Event);
    Tile sum, peer;
    pto::TLOAD(sum, slot(input, 0));
    sa.wait(Event);
    for (unsigned src = 1; src < Cores; ++src) {
        pto::TLOAD(peer, slot(shared, src));
        pto::TADD(sum, sum, peer);
    }
    auto root = slot(output, 0);
    pto::TSTORE(root, sum);
}

void all_to_all(
    const wse::SaHandle &sa, const CounterKeys &keys, unsigned rank, float *input, float *shared, float *output
) {
    for (unsigned dst = 0; dst < Cores; ++dst) {
        // The sender owns one column of inbox[dst][src], including its self-transfer.
        copy_tile(slot(shared, dst * Cores + rank), slot(input, rank * Cores + dst));
        sa.publish(keys[dst]);
    }
    sa.subscribe(keys[rank], Cores, Event);
    sa.wait(Event);
    for (unsigned src = 0; src < Cores; ++src)
        copy_tile(slot(output, rank * Cores + src), slot(shared, rank * Cores + src));
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto group = wse::init_group(args, 0);
    const auto sa = wse::bind_sa(args);
    const unsigned rank = get_block_idx(args);
    const auto operation = static_cast<Operation>(args[3]);
    const auto region = get_kernel_sync_region(args);
    CounterKeys keys{};
    const unsigned counters = operation == Operation::AllToAll ? Cores : 1;
    for (unsigned i = 0; i < counters; ++i) {
        keys[i] = region.at(i * sizeof(uint64_t), sizeof(uint64_t), alignof(uint64_t));
        if (rank == Cores - 1) sa.init(keys[i]);
    }
    group.sync();
    auto *input = data(args[0]), *shared = data(args[1]), *output = data(args[2]);
    switch (operation) {
    case Operation::TwoProducers:
        two_producers(sa, keys[0], rank, input, shared, output);
        break;
    case Operation::AllGather:
        all_gather(group, sa, keys[0], rank, input, shared, output);
        break;
    case Operation::ReduceSum:
        reduce_sum(sa, keys[0], rank, input, shared, output);
        break;
    case Operation::AllToAll:
        all_to_all(sa, keys, rank, input, shared, output);
        break;
    default:
        throw std::invalid_argument("unknown SA example");
    }
}
