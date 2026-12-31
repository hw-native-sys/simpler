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
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>
namespace dsv41::ffn {
// Pure-sender Block scalar: notify offset (low 32 bits), destination Core (8 bits), byte length (high 24 bits).
struct SenderWord {
    uint32_t notify_offset, dst_core, bytes;

    static constexpr uint64_t pack(uint32_t notify_offset, uint32_t dst_core, uint32_t bytes) {
        return uint64_t(notify_offset) | (uint64_t(dst_core) << 32) | (uint64_t(bytes) << 40);
    }

    static constexpr SenderWord unpack(uint64_t word) {
        return {
            static_cast<uint32_t>(word),
            static_cast<uint32_t>((word >> 32) & 0xffu),
            static_cast<uint32_t>(word >> 40),
        };
    }
};

template <size_t N>
struct GroupHeader {
    wse::CollectiveGroup<N> group;
    uint32_t send_count;
    wse::AllToAllVReceive recv;
};
template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};
inline constexpr uint32_t align64(uint32_t n) { return (n + 63u) & ~63u; }
// Upper bound of the internal exchange notify/count region inside the dispatch plan.
inline constexpr unsigned InNotifyCapOff = 3968;
inline constexpr unsigned DispatchPlan = 4096;
inline constexpr unsigned CommHeaderOff = DispatchPlan;
inline constexpr unsigned NotifyOff = CommHeaderOff + 128;
inline constexpr unsigned AgNotifyStride = 64;
inline constexpr unsigned BcNotifyStride = 64;
inline constexpr unsigned GNotifyStride = 64;
inline constexpr unsigned AgTblOff = NotifyOff + 4 * 192;
inline constexpr unsigned BcTblBaseOff = AgTblOff + 1536;
inline constexpr unsigned BcTblStride = 192;
inline constexpr unsigned GTblBaseOff = BcTblBaseOff + 4 * BcTblStride;
inline constexpr unsigned GTblStride = 3264;
inline constexpr unsigned GPermOff = GTblBaseOff + 4 * GTblStride;
inline constexpr unsigned DynBaseOff = 21504;
inline constexpr unsigned RoutedPackStride = 100;
inline constexpr unsigned SharedPackStride = 68;
inline constexpr unsigned PackCapStride = 128;
inline constexpr unsigned AgDstCapStride = 2496;
inline constexpr unsigned BcDstCapStride = 2496;
inline constexpr unsigned RoutedReceiveStride = 24 * RoutedPackStride;
inline constexpr unsigned GDstCapStride = 10240;

struct CommHeader {
    uint32_t ag_n[4];
    uint32_t ag_stride[4];
    uint32_t bc_n[4];
    uint32_t bc_is_root[4];
    uint32_t g_n[4];
    uint32_t g_out_bytes[4];
    uint32_t g_is_root[4];
    uint32_t g_columns[4];
};
static_assert(sizeof(CommHeader) == 128);
static_assert(sizeof(Table<36>) <= 1536);
static_assert(sizeof(Table<4>) <= BcTblStride);
static_assert(sizeof(Table<80>) <= GTblStride);
static_assert(GPermOff + 4 * 80 <= DynBaseOff);

constexpr uint32_t ffn_ws_bytes(uint32_t capacity, bool is_root) {
    return DynBaseOff + (is_root ? GDstCapStride : (PackCapStride + AgDstCapStride + BcDstCapStride)) * capacity;
}

struct Layout {
    uint32_t gate_w, gate_s, up_w, up_s, hidden, workspace;
    struct Slot {
        uint32_t input, source, q, s, w, ws, local, output, packed;
    } slots[4];
};
static_assert(sizeof(Layout) == 42 * 4);

// C++ orchestration resolves the physical inputs once. K136 only consumes local rows.
struct CombineInputs {
    uint64_t packed[3], post_z, coefficients, remote;
};
inline constexpr unsigned PlanOffset = 128;
inline constexpr unsigned ExtInfoOffset = 11456;
inline constexpr unsigned ExtNotifyOffset = 11968;
inline constexpr unsigned SharedStageOffset = 12288;
inline constexpr unsigned BroadcastOffset = 24576, GatherOffset = 28672, SelectionOffset = 29056;
inline constexpr unsigned SelectionBytes = 8 * 48;
inline constexpr unsigned SelectionNotify = SelectionOffset + SelectionBytes;
inline constexpr unsigned SelGatherTblOff = 29504;
inline constexpr unsigned SelGatherNotifyOff = 29952;
inline constexpr unsigned SelGatherScratchOff = 30016;
inline constexpr unsigned SelGatherDstOff = 30272;
inline constexpr unsigned SelGatherDummyOff = 30720;
inline constexpr unsigned SelGatherHdrOff = 30784;
inline constexpr unsigned MaxExtRecvs = 32;
inline constexpr unsigned MaxExtSendsPerCore = 6;
struct ExtRecvEntry {
    uint32_t src_core, bytes, notify_offset;
};
struct ExtRecvTable {
    uint32_t count;
    ExtRecvEntry entries[MaxExtRecvs];
};
struct SelGatherHeader {
    uint32_t gather_n;
    uint32_t is_root;
    uint8_t perm[8];
};
static_assert(sizeof(CombineInputs) <= PlanOffset);
static_assert(ExtInfoOffset + sizeof(ExtRecvTable) <= ExtNotifyOffset);
static_assert(ExtNotifyOffset + MaxExtRecvs * 8 <= SharedStageOffset);
static_assert(SharedStageOffset + 2048 <= 16384);
static_assert(SelGatherTblOff + sizeof(Table<9>) <= SelGatherNotifyOff);
static_assert(SelGatherHdrOff + sizeof(SelGatherHeader) <= 32768);
inline constexpr unsigned XBytes = 8 * 4 * 64 * 2;
inline constexpr unsigned OutputBytes = XBytes + 8 * 4 * sizeof(float);
inline constexpr unsigned CoefficientScratch = 4 * 24 * sizeof(float);
inline constexpr unsigned SharedScratch = 8 * 64 * 2;
inline constexpr unsigned CombineFrameBytes = OutputBytes + SharedScratch;
}  // namespace dsv41::ffn

#include "../../../gate/kernels/orchestration/layout.h"

namespace dsv41::draft {
constexpr wse::DmaLayout<Ranks> hidden_blocks() {
    wse::DmaLayout<Ranks> blocks{};
    unsigned offset = 0;
    for (unsigned r = 0; r < UpRanks; ++r) {
        unsigned bytes = Tokens * (r < LocalUp ? 99 : 66);
        blocks[r] = {0, offset, bytes};
        offset += bytes;
    }
    return blocks;
}
constexpr auto Hidden = hidden_blocks();
constexpr auto HiddenReq = wse::uniform_requirements(Ranks, 0, [](unsigned, unsigned r, unsigned) {
    return wse::allgatherv_requirements(r, Hidden);
});
static_assert(HiddenReq.scratch_bytes == 0);
struct FfnTables {
    wse::CollectiveGroup<Ranks> group;
    Buffers hidden;
};
struct alignas(64) FfnWorkspace {
    FfnTables table;
    alignas(64) uint8_t hidden_notify[wse::collective_counter_bytes(HiddenReq.counter_count)];
    alignas(64) uint8_t panel[Tokens * 99];
    alignas(64) uint8_t panels[2 * HiddenBytes];
};
static_assert(std::is_standard_layout_v<FfnWorkspace> && sizeof(FfnWorkspace) <= 64 * 1024);
}  // namespace dsv41::draft

namespace dsv41::ffn {
constexpr unsigned expert_core(unsigned b) { return gate::owner(b); }
constexpr unsigned up_bytes_for(unsigned slot) { return !slot ? 0 : slot == 4 ? 675840 : 522240; }
constexpr unsigned weight_bytes(unsigned b) {
    return gate::model_size(gate::score_rank(b)) + up_bytes_for(gate::up_slot(b)) + (b < 80 ? 235008 : 304128);
}
constexpr unsigned extra_counts(unsigned b) {
    const unsigned up = gate::up_slot(b);
    return b < 80 ? 3 - (up && up < 4) : unsigned(up != 4);
}
// Interleave halves so that the second half of the routed ranks are leaves
// of the gather tree. These Cores also hold the rotating WO pack workspaces.
constexpr unsigned gather_position(unsigned rank, unsigned slot) {
    if (slot == 3) return (rank + 40 - 90) % 40;
    const unsigned root = 30 * slot;
    const unsigned member = rank == root ? 0 : rank == 0 ? root : rank;
    return 2 * (member % 40) + member / 40;
}

constexpr unsigned relay_stride(unsigned rank) {
    if (rank >= 80) return wse::gather_requirements(40, gather_position(rank, 3), 256).scratch_bytes;
    unsigned bytes = 0;
    for (unsigned slot = 0; slot < 3; ++slot)
        bytes += wse::gather_requirements(80, gather_position(rank, slot), 128).scratch_bytes;
    return bytes;
}

struct ExpertWork {
    unsigned activation = 0, hidden, q[4]{}, s[4]{}, count[4]{}, local[4]{}, bytes, gather_scratch;

    // PE 0 consumes each routed broadcast before unpacking the next slot into the same bytes.
    constexpr unsigned broadcast_offset(unsigned i, unsigned capacity) const {
        return q[1] + i * RoutedReceiveStride * capacity;
    }

    constexpr ExpertWork(unsigned b, bool keep, unsigned capacity = 16, bool preloaded = false) :
        hidden(ffn_ws_bytes(capacity, b % 30 == 0)),
        bytes(hidden),
        gather_scratch(0) {
        const auto slot = gate::up_slot(b);
        if (slot) bytes += align64(capacity * (slot == 4 ? 66 : 99));
        const unsigned first = b < 80 ? 0 : 3, last = b < 80 ? 3 : 4;
        for (unsigned i = first; i < last; ++i) {
            q[i] = bytes;
            s[i] = bytes + capacity * 2304;
            bytes += capacity * 2376;
        }
        if (b < 80) bytes += 2 * (RoutedReceiveStride - 2376) * capacity;
        gather_scratch = bytes;
        bytes += relay_stride(b) * capacity;
        for (unsigned i = first; i < last; ++i)
            if (!preloaded && slot != i + 1) {
                count[i] = bytes;
                bytes += keep ? 192 : 64;
            }
        if (!keep)
            for (unsigned i = first; i < last; ++i) {
                local[i] = bytes;
                bytes += capacity * (i == 3 ? 256 : 128);
            }
    }
};
constexpr unsigned workspace_bytes(unsigned b, bool keep = false) {
    return gate::work(b, keep).bytes + ExpertWork(b, keep).bytes;
}
}  // namespace dsv41::ffn
