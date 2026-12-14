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
#include "tensor.h"
#include "intrinsic.h"
#include "index_projection.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/index_cache_tile.h"
#include "../../../../common/peer.h"
#include "../orchestration/layout.h"
namespace {
using namespace c2;
struct MainCache {
    uint64_t pool, slots;
};
using namespace pto;
constexpr unsigned ComputeCores = 80, ChunkCols = 32;
using SumTile = VecTileM32<float, ChunkCols, 1>;
using SumMemory = global_tensor<float, RowMajor<ChunkCols, 1>>;
template <class T>
T *on_peer(const peer::Group &lane, unsigned owner, T *local) {
    return reinterpret_cast<T *>(lane.peer_address(owner, reinterpret_cast<uint64_t>(local), 128));
}

// Keep the FP32 sum in a tile until it can be published to its designated owner.
template <unsigned Peer>
__attribute__((always_inline)) inline void sum_chunk(const peer::Group &lane, float *local, SumTile &sum) {
    SumTile value;
    SumMemory source(on_peer(lane, Peer, local));
    TLOAD(value, source);
    TADD(sum, sum, value);
    if constexpr (Peer + 1 < ComputeCores) sum_chunk<Peer + 1>(lane, local, sum);
}

__attribute__((noinline)) void
reduce_scatter_chunk(const peer::Group &lane, float *partial, float *output, float *carry) {
    SumTile sum;
    SumMemory source(on_peer(lane, 0, partial));
    TLOAD(sum, source);
    sum_chunk<1>(lane, partial, sum);
    SumMemory dest(output);
    TSTORE(dest, sum);
    if (carry) {
        SumMemory state(carry);
        TSTORE(state, sum);
    }
}

inline void scatter_projection(
    uint8_t *base, const peer::Group &lane, unsigned pe, float *k, float *g, bool odd_start, bool final_batch
) {
    const auto rank = lane.rank();
    if (rank >= 64) return;
    const bool is_gate = rank >= 32;
    const unsigned chunk_rank = is_gate ? rank - 32 : rank;
    const unsigned token = chunk_rank / 4;
    const unsigned col = pe * 128 + chunk_rank % 4 * 32;
    const unsigned position = token + odd_start;
    auto target = [&](unsigned owner, float *reference) {
        return reinterpret_cast<float *>(lane.peer_write_address(owner, reinterpret_cast<uint64_t>(reference), 128));
    };
    float *state =
        final_batch && token == Rows - (odd_start ? 1 : 2) ?
            target(
                col / ShardK, reinterpret_cast<float *>(base + layout::STATE) + (is_gate ? ShardK : 0) + col % ShardK
            ) :
            nullptr;
    float *output;
    if (position < Rows)
        output = target(
            position / 2, reinterpret_cast<float *>(base + layout::PAIRS) + position % 2 * 2 * Channels +
                              (is_gate ? Channels : 0) + col
        );
    else if (final_batch) {
        output = state;
        state = nullptr;
    } else output = target(0, reinterpret_cast<float *>(base + layout::NEXT_CARRY) + (is_gate ? Channels : 0) + col);
    reduce_scatter_chunk(lane, (is_gate ? g : k) + token * Channels + col, output, state);
}

__attribute__((noinline)) void write_main_row(
    uint8_t *base, unsigned pe, uint64_t start, const MainCache &cache, const uint16_t *values, unsigned row
) {
    const uint64_t pos = start / 2 + row;
    const uint64_t slot = 128ull * reinterpret_cast<uint32_t *>(base + layout::PAGES)[pos / 128] + pos % 128;
    if (slot >= cache.slots) __builtin_trap();
    auto *record = reinterpret_cast<uint8_t *>(cache.pool + 320 * slot);
    auto *scales = reinterpret_cast<uint16_t *>(record + 256);
    constexpr unsigned GroupWidth = 16;
    const unsigned begin = pe * ColsPerPe / GroupWidth;
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + group;
        scales[index] = index_cache_tile::encode_main_group(values + group * GroupWidth, record + 8 * index);
    }
    const uint16_t *tail = values + ShardK;
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout::ROTATED);
        const auto *rotation = reinterpret_cast<float *>(base + layout::ROTATION) + ShardK * row;
        for (unsigned col = 0; col < ShardK; col += 32)
            index_cache_tile::rotate(tail + col, rotated + col, rotation + col);
        tail = rotated;
    }
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + ShardK / GroupWidth + group;
        scales[index] = index_cache_tile::encode_main_group(tail + group * GroupWidth, record + 8 * index);
    }
}

// Foreign inboxes are consumed after the reducer invocation has completed; local stores are already final.
inline void complete_pair_writes(const peer::Group &lane, unsigned pe, float *pairs, bool odd) {
    const auto rank = lane.rank();
    if (rank >= 4) return;
    for (unsigned side = 0; side < 2; ++side) {
        if (odd && rank == 0 && side == 0) continue;
        const unsigned token = 2 * rank + side - unsigned(odd);
        for (unsigned kind = 0; kind < 2; ++kind)
            for (unsigned chunk = 0; chunk < 4; ++chunk) {
                const unsigned col = pe * 128 + chunk * 32, owner = kind * 32 + token * 4 + chunk;
                lane.complete_peer_write(owner, pairs + side * 1024 + kind * 512 + col, 128);
            }
    }
}
inline void complete_state_writes(
    const peer::Group &lane, unsigned pe, float *state, float *next_carry, bool odd, bool final_batch
) {
    if (final_batch && lane.rank() < 8 && pe < 2) {
        const unsigned token = odd ? 7 : 6, col = lane.rank() * 64;
        for (unsigned kind = 0; kind < 2; ++kind) {
            const unsigned chunk = (col % 128) / 32 + pe;
            lane.complete_peer_write(kind * 32 + token * 4 + chunk, state + kind * 64 + pe * 32, 128);
        }
    }
    if (odd && !final_batch && lane.rank() == 0) {
        for (unsigned kind = 0; kind < 2; ++kind)
            for (unsigned chunk = 0; chunk < 4; ++chunk) {
                const unsigned col = pe * 128 + chunk * 32;
                lane.complete_peer_write(kind * 32 + 7 * 4 + chunk, next_carry + kind * 512 + col, 128);
            }
    }
}
inline void complete_latent_writes(const peer::Group &lane, unsigned pe, uint8_t *latent) {
    if (lane.rank() >= 8) return;
    for (unsigned row = pe; row < 4; row += 4)
        lane.complete_peer_write(row, latent + row * 128, 128);
}

void pool_and_normalize(
    uint8_t *base, const peer::Group &lane, unsigned rank, unsigned pe, uint64_t carry, bool odd_start, bool main_cache,
    uint64_t start, unsigned batch
) {
    const unsigned col = pe * ColsPerPe;
    auto *pairs = reinterpret_cast<float *>(base + layout::PAIRS) + col;
    auto *left = odd_start && rank == 0 ? reinterpret_cast<float *>(base + carry) + col : pairs;
    auto *right = pairs + 2 * Channels;
    Shard<BF> first, second;
    pool_pair(left, left + Channels, right, right + Channels, first);
    pool_pair(left + ShardK, left + Channels + ShardK, right + ShardK, right + Channels + ShardK, second);
    auto *latent = reinterpret_cast<BF *>(base + layout::LATENT) + rank * ShardK;
    auto *local = main_cache ? reinterpret_cast<BF *>(base + layout::NORMALIZED) + col : nullptr;
    auto target = [&](unsigned owner) {
        return reinterpret_cast<BF *>(lane.peer_write_address(owner, reinterpret_cast<uint64_t>(latent), 128));
    };
    normalize_and_store(
        first, second, reinterpret_cast<float *>(base + layout::GAMMA) + col, target(2 * pe), target(2 * pe + 1), local
    );
    lane.finish_peer_writes();
    if (main_cache)
        write_main_row(
            base, pe, start, *reinterpret_cast<MainCache *>(base + layout::MAIN),
            reinterpret_cast<const uint16_t *>(local), batch * PooledRows + rank
        );
}
}  // namespace
void compress_batch(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<uint8_t *>(arena.buffer.addr) + arena.start_offset;
    const auto &table = *reinterpret_cast<const Tensor *>(args[1]);
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(table.buffer.addr + table.start_offset);
    const unsigned rank = args[4], device = args[5], phase = args[6], pe = get_pe_id(), batch = args[9];
    const uint64_t start = args[7];
    const bool main_cache = args[8], final_batch = args[10], odd = start & 1;
    auto barrier = wse::init_group(args, pe);
    auto lane = peer::mixed_group(base, layout::ARENA, rank, 80, endpoints, device, &barrier);
    lane.observations = reinterpret_cast<peer::RouteObservation *>(base + layout::OBS) + pe * 80;
    lane.writes = reinterpret_cast<peer::WriteObservation *>(base + layout::WRITE_OBS) + pe * 80;
    lane.write_completions = reinterpret_cast<peer::WriteObservation *>(base + layout::WRITE_COMPLETE) + pe * 80;
    auto *k = reinterpret_cast<float *>(base + layout::K), *g = reinterpret_cast<float *>(base + layout::G);
    if (phase == 0) {
        project_shard(
            reinterpret_cast<BF *>(base + (batch ? layout::FOLLOWING : layout::X)),
            reinterpret_cast<BF *>(base + layout::WK) + 128 * pe, reinterpret_cast<BF *>(base + layout::WG) + 128 * pe,
            k + 128 * pe, g + 128 * pe
        );
        barrier.sync();
        auto published = peer::publish_rows_for_receivers(lane, k, 8, 2048, 2048, pe, 0, 4, 128);
        published += peer::publish_rows_for_receivers(lane, g, 8, 2048, 2048, pe, 32, 4, 128);
        auto *statistics = reinterpret_cast<uint64_t *>(base + layout::PUBLISH_STATS) + pe * 2;
        statistics[0] += published;
        ++statistics[1];
    } else if (phase == 1) {
        scatter_projection(base, lane, pe, k, g, odd, final_batch);
        lane.finish_peer_writes();
        barrier.sync();
    } else if (phase == 2) {
        complete_pair_writes(lane, pe, reinterpret_cast<float *>(base + layout::PAIRS), odd);
        complete_state_writes(
            lane, pe, reinterpret_cast<float *>(base + layout::STATE),
            reinterpret_cast<float *>(base + layout::NEXT_CARRY), odd, final_batch
        );
        if (rank < 4)
            operator_linx::invoke(args, [&] {
                pool_and_normalize(
                    base, lane, rank, pe, batch ? layout::NEXT_CARRY : layout::CARRY, odd, main_cache, start, batch
                );
            });
    } else if (phase == 3) {
        complete_latent_writes(lane, pe, base + layout::LATENT);
    }
}

extern "C" void c2_compress(int64_t *args) { compress_batch(args); }
extern "C" void kernel_entry(int64_t *args) { c2_compress(args); }
