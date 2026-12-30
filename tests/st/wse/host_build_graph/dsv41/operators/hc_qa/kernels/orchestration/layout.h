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
#include <cstdint>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::hc_qa::compact {
inline constexpr uint32_t align_up(uint32_t n) { return (n + 63u) & ~63u; }
template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};
inline constexpr uint32_t WEIGHT_BYTES = 193920;
inline constexpr uint32_t WEIGHT_END = 193856;
inline constexpr uint32_t PROJECTION = 24704;
inline constexpr uint32_t LAST_PANEL = 152768;
inline constexpr uint64_t FN = 0;
inline constexpr uint64_t GAMMA = 24576;
inline constexpr uint64_t SCALES = 0;
inline constexpr uint64_t BASE = 64;
inline constexpr uint64_t WQA = 192;
inline constexpr uint64_t WSCALE = 147648;
inline constexpr uint64_t Y = 4224;
inline constexpr uint64_t NORM = 5248;
inline constexpr uint64_t STATISTICS = 6272;
inline constexpr uint64_t PACKED = 7296;
inline constexpr uint64_t Q = 48256;
inline constexpr uint64_t QSCALE = 48768;
inline constexpr uint64_t COEFFICIENTS = 48832;
inline constexpr uint64_t QA = 49600;
inline constexpr uint64_t SCRATCH = 70080;
inline constexpr uint64_t CUBE_A = 70592;
inline constexpr uint64_t CUBE_AS = 71616;
inline constexpr uint64_t ARENA_BYTES = 71680;

inline constexpr uint32_t RANKS = 80;
inline constexpr uint32_t STAT_PAYLOAD = 8 * 32 * sizeof(float);
inline constexpr uint32_t QA_PAYLOAD = 8 * 1280 * sizeof(float);
inline constexpr auto STAT_REQ = wse::uniform_requirements(RANKS, STAT_PAYLOAD, wse::gather_requirements);
inline constexpr auto STAT_BCAST_REQ = wse::uniform_requirements(RANKS, STAT_PAYLOAD, wse::broadcast_requirements);
inline constexpr auto QA_REQ = wse::uniform_requirements(RANKS, QA_PAYLOAD, wse::allreduce_requirements<float>);
inline constexpr uint32_t COMM_SRC = 0;
inline constexpr uint32_t COMM_DST = 1024;
inline constexpr uint32_t COMM_SCRATCH = align_up(COMM_DST + QA_PAYLOAD);
inline constexpr uint32_t TEMP_BYTES = 126976;
static_assert(STAT_REQ.scratch_bytes <= TEMP_BYTES && COMM_DST + STAT_PAYLOAD * RANKS <= TEMP_BYTES);
static_assert(COMM_SCRATCH + QA_REQ.scratch_bytes <= TEMP_BYTES);
inline constexpr uint32_t COMM_READY = ARENA_BYTES;
inline constexpr uint32_t COMM_NOTIFY = ARENA_BYTES + 64;
inline constexpr uint32_t STAT_NOTIFY_OFF = COMM_NOTIFY;
inline constexpr uint32_t STAT_BCAST_NOTIFY_OFF =
    STAT_NOTIFY_OFF + align_up(static_cast<uint32_t>(wse::collective_counter_bytes(STAT_REQ.counter_count)));
inline constexpr uint32_t PACKED_NOTIFY_OFF =
    STAT_BCAST_NOTIFY_OFF +
    align_up(static_cast<uint32_t>(wse::collective_counter_bytes(STAT_BCAST_REQ.counter_count)));
inline constexpr uint32_t INPUT_NOTIFY_OFF =
    PACKED_NOTIFY_OFF + align_up(static_cast<uint32_t>(wse::collective_counter_bytes(QA_REQ.counter_count)));
inline constexpr uint32_t COMM_NOTIFY_BYTES = (INPUT_NOTIFY_OFF + 64) - COMM_NOTIFY;
inline constexpr uint32_t STAT_TABLE_OFF = INPUT_NOTIFY_OFF + 64;
inline constexpr uint32_t STAT_BCAST_TABLE_OFF = STAT_TABLE_OFF + align_up(sizeof(Table<RANKS>));
inline constexpr uint32_t PACKED_TABLE_OFF = STAT_BCAST_TABLE_OFF + align_up(sizeof(Table<RANKS>));
inline constexpr uint32_t INPUT_MASK_OFF = PACKED_TABLE_OFF + align_up(sizeof(Table<RANKS>));
inline constexpr uint32_t INPUT_PLAN_OFF = INPUT_MASK_OFF + 64;
inline constexpr uint32_t INPUT_PLAN_CAPACITY = 4096;
inline constexpr uint32_t REQUIRED_FRAME_BYTES = INPUT_PLAN_OFF + INPUT_PLAN_CAPACITY;
inline constexpr uint32_t COMM_WORKSPACE_BYTES = 143360;
inline constexpr uint32_t FRAME_BYTES = ARENA_BYTES + COMM_WORKSPACE_BYTES;
inline constexpr uint32_t PRIVATE_BYTES = FRAME_BYTES - TEMP_BYTES;
static_assert(REQUIRED_FRAME_BYTES <= PRIVATE_BYTES);

static_assert(PRIVATE_BYTES == 88064 && FRAME_BYTES == 215040);
static_assert(PROJECTION + LAST_PANEL + 16384 == WEIGHT_END);
}  // namespace dsv41::hc_qa::compact

#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::hc_head {
inline constexpr unsigned HiddenRanks = 80, VocabRanks = 120, Rows = 8, Width = 64;
inline constexpr unsigned ShardBytes = Rows * Width * sizeof(uint16_t);
inline constexpr auto Hidden = [] {
    wse::DmaLayout<VocabRanks> layout{};
    for (unsigned rank = 0; rank < HiddenRanks; ++rank)
        layout[rank] = {0, rank * ShardBytes, ShardBytes};
    return layout;
}();
inline constexpr auto Stats = wse::uniform_requirements(HiddenRanks, Rows * sizeof(float), wse::allgather_requirements);
inline constexpr auto Replica = wse::uniform_requirements(VocabRanks, 0, [](unsigned, unsigned rank, unsigned) {
    return wse::allgatherv_requirements(rank, Hidden);
});
static_assert(Stats.scratch_bytes == 0 && Replica.scratch_bytes == 0);

template <unsigned Ranks>
struct Tables {
    wse::CollectiveGroup<Ranks> group;
    std::array<wse::CollectiveBuffer, Ranks> buffers;
};

struct alignas(64) Statistics {
    Tables<HiddenRanks> square;
    alignas(64) float scratch[4][32];
    alignas(64) float partial[Rows], contributions[HiddenRanks][Rows];
    alignas(Stats.alignment) uint8_t square_counts[wse::collective_counter_bytes(Stats.counter_count)];
};

struct alignas(64) Distribution {
    alignas(64) uint16_t packed[HiddenRanks][Rows][Width];
    alignas(Replica.alignment) uint8_t replica_counts[wse::collective_counter_bytes(Replica.counter_count)];
    Tables<VocabRanks> replica;
};
static_assert(std::is_standard_layout_v<Statistics> && std::is_standard_layout_v<Distribution>);
static_assert(sizeof(Statistics) + sizeof(Distribution) <= 96 * 1024);
}  // namespace dsv41::hc_head
