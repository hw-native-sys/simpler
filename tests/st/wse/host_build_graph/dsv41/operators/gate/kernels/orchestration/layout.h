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
#include <type_traits>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::gate {

template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};

struct CommHeader {
    uint32_t device;
    uint32_t local_core;
    uint32_t hidden_gather_mask;
    uint32_t hidden_gather_n[4];
    uint32_t hidden_rep_slot;
    uint32_t sel_gather_n;
    uint32_t sel_is_root;
    uint32_t disp_bcast_n;
    uint32_t disp_bcast_bytes;
    uint32_t is_slot_root;
    uint32_t reserved[3];
};
static_assert(sizeof(CommHeader) == 64);

inline constexpr uint32_t BaseWsBytes = 18432u;
inline constexpr uint32_t HiddenChunkBytes = 1024u;
inline constexpr uint32_t HiddenRetBytes = 20u * HiddenChunkBytes;
inline constexpr uint32_t HiddenFullBytes = 80u * HiddenChunkBytes;
inline constexpr uint32_t SelBytes = 48u;
inline constexpr uint32_t SelFullBytes = 8u * SelBytes;

inline constexpr uint32_t InputNotifyOff = 64u;
inline constexpr uint32_t NotifyOff = 2048u;
inline constexpr uint32_t HiddenGatherNotifyStride = 128u;
inline constexpr uint32_t HiddenAgNotifyOff = NotifyOff + 4u * HiddenGatherNotifyStride;
inline constexpr uint32_t SelGatherNotifyOff = HiddenAgNotifyOff + 128u;
inline constexpr uint32_t SelBcastNotifyOff = SelGatherNotifyOff + 128u;
inline constexpr uint32_t DispBcastNotifyOff = SelBcastNotifyOff + 64u;
inline constexpr uint32_t HeaderOff = 2944u;
inline constexpr uint32_t HiddenGatherTblBase = 3008u;
inline constexpr uint32_t HiddenGatherTblStride = 896u;
inline constexpr uint32_t HiddenAgTblOff = HiddenGatherTblBase + 4u * HiddenGatherTblStride;
inline constexpr uint32_t SelGatherTblOff = HiddenAgTblOff + 256u;
inline constexpr uint32_t SelBcastTblOff = SelGatherTblOff + 448u;
inline constexpr uint32_t DispBcastTblOff = SelBcastTblOff + 192u;
inline constexpr uint32_t HiddenGatherScratchOff = 9024u;
inline constexpr uint32_t HiddenGatherScratchCap = 8192u;
inline constexpr uint32_t SelGatherScratchOff = 17216u;
inline constexpr uint32_t SelGatherScratchCap = 512u;
inline constexpr uint32_t PermOff = 17728u;

inline constexpr uint32_t HiddenGatherDstOff = BaseWsBytes;
inline constexpr uint32_t HiddenRetSrcOff = HiddenGatherDstOff + 21u * HiddenChunkBytes;
inline constexpr uint32_t HiddenAgDstOff = HiddenRetSrcOff + HiddenRetBytes;
inline constexpr uint32_t SelGatherDstOff = HiddenAgDstOff + HiddenFullBytes;
inline constexpr uint32_t SelBcastSrcOff = SelGatherDstOff + 512u;
inline constexpr uint32_t DummyHiddenSrcOff = SelBcastSrcOff + 384u;
inline constexpr uint32_t DummySelSrcOff = DummyHiddenSrcOff + HiddenChunkBytes;
inline constexpr uint32_t DispBcastSrcOff = DummySelSrcOff + 64u;

static_assert(DispBcastTblOff + sizeof(Table<36>) <= HiddenGatherScratchOff);
static_assert(sizeof(Table<21>) <= HiddenGatherTblStride);
static_assert(sizeof(Table<4>) <= 256u);
static_assert(sizeof(Table<9>) <= 448u);
static_assert(sizeof(Table<3>) <= 192u);
static_assert(
    wse::uniform_requirements(21, HiddenChunkBytes, wse::gather_requirements).scratch_bytes <= HiddenGatherScratchCap
);
static_assert(wse::uniform_requirements(9, SelBytes, wse::gather_requirements).scratch_bytes <= SelGatherScratchCap);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(21, HiddenChunkBytes, wse::gather_requirements).counter_count
    ) <= HiddenGatherNotifyStride
);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(4, HiddenRetBytes, wse::allgather_requirements).counter_count
    ) <= 128u
);
static_assert(
    wse::collective_counter_bytes(wse::uniform_requirements(9, SelBytes, wse::gather_requirements).counter_count) <=
    128u
);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(3, SelFullBytes, wse::broadcast_requirements).counter_count
    ) <= 64u
);
static_assert(
    wse::collective_counter_bytes(wse::uniform_requirements(36, 81920, wse::broadcast_requirements).counter_count) <=
    64u
);
static_assert(PermOff + 128u <= BaseWsBytes);
}  // namespace dsv41::gate

namespace dsv41::draft {
constexpr unsigned Ranks = 80, Tokens = 8, Valid = 7, TopK = 3, Experts = 128;
constexpr unsigned LocalUp = 24, SharedUp = 36, UpRanks = LocalUp + SharedUp;
constexpr unsigned XBytes = Tokens * 64 * 2, LogitBytes = Tokens * Experts * sizeof(float);
constexpr unsigned HiddenBytes = Tokens * (2304 + 72);

struct Selection {
    int32_t ids[TopK];
    float weights[TopK];
};
struct Dispatch {
    uint64_t count;
    int32_t rows[Tokens];
};
static_assert(sizeof(Selection) == 24 && sizeof(Dispatch) == 40);
static_assert(std::is_trivially_copyable_v<Selection> && std::is_standard_layout_v<Selection>);
static_assert(std::is_trivially_copyable_v<Dispatch> && std::is_standard_layout_v<Dispatch>);

constexpr wse::DmaLayout<Ranks> selection_blocks() {
    wse::DmaLayout<Ranks> blocks{};
    for (unsigned r = 0; r < Tokens; ++r)
        blocks[r] = {0, r * static_cast<unsigned>(sizeof(Selection)), sizeof(Selection)};
    return blocks;
}

constexpr auto Selections = selection_blocks();
constexpr auto SumReq = wse::uniform_requirements(Ranks, LogitBytes, wse::allreduce_requirements<float>);
constexpr auto XReq = wse::uniform_requirements(Ranks, XBytes, wse::allgather_requirements);
constexpr auto SelectReq = wse::uniform_requirements(Ranks, 0, [](unsigned, unsigned r, unsigned) {
    return wse::allgatherv_requirements(r, Selections);
});
static_assert(XReq.scratch_bytes == 0 && SelectReq.scratch_bytes == 0);

using Buffers = std::array<wse::CollectiveBuffer, Ranks>;
struct GateTables {
    wse::CollectiveGroup<Ranks> group;
    Buffers sum, x, selection;
};
struct alignas(64) GateWorkspace {
    GateTables table;
    alignas(64) uint8_t scratch[SumReq.scratch_bytes];
    alignas(64) uint8_t sum_notify[wse::collective_counter_bytes(SumReq.counter_count)];
    alignas(64) uint8_t x_notify[wse::collective_counter_bytes(XReq.counter_count)];
    alignas(64) uint8_t select_notify[wse::collective_counter_bytes(SelectReq.counter_count)];
    alignas(64) float partial[Tokens * Experts], logits[Tokens * Experts];
    alignas(64) uint8_t x_shards[Ranks * XBytes];
    alignas(64) uint8_t radix[6464];
    alignas(64) Selection choice;
};
static_assert(std::is_standard_layout_v<GateWorkspace> && sizeof(GateWorkspace) <= 128 * 1024);
}  // namespace dsv41::draft

namespace dsv41::gate {
constexpr unsigned owner(unsigned b) {
    if (b % 30 == 0) return 36 * (b / 30);
    unsigned counts[4] = {1, 1, 1, 0};
    unsigned region = 0;
    for (unsigned i = 1; i <= b; ++i) {
        if (i == 80) ++counts[3];
        if (i % 30 == 0) continue;
        region = 0;
        for (unsigned j = 1; j < 4; ++j)
            if (counts[j] < counts[region]) region = j;
        ++counts[region];
    }
    return 36 * region + counts[region] - 1 + (region == 3 && b < 80);
}
constexpr unsigned up_slot(unsigned b) {
    if (b >= 90 || b % 30 == 24 || b % 30 == 25) return 4;
    return b % 30 < 24 ? 1 + b / 30 : 0;
}
constexpr unsigned up_lane(unsigned b) {
    if (b < 90 && up_slot(b) == 4) return 30 + 2 * (b / 30) + b % 30 - 24;
    return b % 30;
}
constexpr unsigned score_rank(unsigned b) {
    const auto core = owner(b);
    return core % 36 < 20 ? (core % 36) * 4 + core / 36 : 127;
}
constexpr unsigned model_size(unsigned score) { return score >= 80 ? 0 : 49152 + (score < 8 ? 1536 : 0); }
struct Work {
    unsigned scores, reduced, collective, collective_table, scratch, full, selected, bytes;
    constexpr Work(unsigned score, unsigned slot, unsigned lane, bool keep) :
        scores(
            lane || !slot ? BaseWsBytes :
            slot == 4     ? 226240 :
                            228992
        ),
        reduced(scores + 12288),
        collective(reduced + 12288),
        collective_table(collective + 24576),
        scratch(collective_table + 3264),
        full(score >= 80 ? scores : scratch + (score < 8 ? 6464 : 0)),
        selected(full + (slot == 4 || (slot && !lane) ? HiddenFullBytes : 0)),
        bytes(selected + (!keep && slot && slot < 4 && !lane ? 384 : 0)) {}
};
constexpr Work work(unsigned b, bool keep) { return {score_rank(b), up_slot(b), up_lane(b), keep}; }
constexpr unsigned dispatch_index(unsigned b) { return (up_slot(b) - 1) * 24 + up_lane(b); }
// Seven control words precede the Gate tables. A published shared-only rank splits the gather mask.
constexpr bool split_control(unsigned fields, unsigned cuts, unsigned word) {
    return fields ? cuts == 8 && word == 2 : word < cuts - 7;
}
constexpr unsigned control_prefix(unsigned cuts) { return 4 * (cuts < 7 ? cuts : 7); }
constexpr unsigned field_count(unsigned score, unsigned slot, unsigned lane, bool keep) {
    return (score < 80 ? 2 : 0) + (score < 8) + (slot != 0) +
           (slot && slot < 4 && !lane ? 2 + keep + 2 * (slot < 3) : 0);
}
}  // namespace dsv41::gate
