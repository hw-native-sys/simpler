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
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::wo_projection {
#include "layout.h"
inline constexpr unsigned Slots = 80, Projections = 64, Tensors = Slots + Projections * 6;

struct OutputHeader {
    uint32_t send_count;
    wse::AllToAllVReceive recv;
    wse::CollectiveGroup<Slots> group;
};

inline void deploy(const ChipTaskArgs &args) {
    constexpr unsigned Header = 4, RankWords = Projections / 8, PlacementWords = Slots / 8;
    if (args.tensor_count() != Tensors || args.scalar_count() != Header + RankWords + PlacementWords)
        throw std::invalid_argument("invalid WO projection arguments");
    const auto device = rt_wse_device_id();
    const unsigned group = args.scalar<unsigned>(0);
    const unsigned exchange = args.scalar<unsigned>(1);
    const uint64_t mask_lo = args.scalar<uint64_t>(2);
    const uint64_t mask_hi = args.scalar<uint64_t>(3);
    if (group >= WSE_GROUP_COUNT || exchange > 1 || (mask_hi >> 16) ||
        __builtin_popcountll(mask_lo) + __builtin_popcountll(mask_hi) != Projections)
        throw std::invalid_argument("invalid WO projection header");

    auto has_projection = [&](unsigned slot) {
        return slot < 64 ? ((mask_lo >> slot) & 1ull) != 0 : ((mask_hi >> (slot - 64)) & 1ull) != 0;
    };
    auto assignment = [&](unsigned selected) {
        const auto word = args.scalar<uint64_t>(Header + selected / 8);
        return static_cast<unsigned>((word >> (8 * (selected % 8))) & 0xffu);
    };
    auto physical = [&](unsigned slot) {
        return physical_core_id(args, Header + RankWords, slot, interleaved_owner(slot));
    };
    auto source_core = [&](const Tensor &t) {
        const auto addr = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
        for (unsigned c = 0; c < PhysicalCoreCount; ++c) {
            const auto win = rt_wse_local_sram(c);
            if (addr >= win.base && addr - win.base < win.bytes) return c;
        }
        throw std::invalid_argument("WO projection input outside local SRAM");
    };

    struct ScalarSend {
        uint32_t src_off, dst_off, notify_off, dst_core, bytes;
    };
    constexpr unsigned MaxInSends = 2;

    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(PhysicalCoreCount);
    unsigned next_block = Slots;
    std::vector<std::array<Tensor, 6>> views(Slots);
    std::array<Tensor, Slots> arenas;
    std::array<unsigned, Slots> cores{};
    std::array<unsigned, Slots> proj_by_slot{};
    std::array<uint64_t, Slots> ws{};
    std::array<uint32_t, Slots> ws_offs{};
    std::array<bool, PhysicalCoreCount> active{};
    std::array<std::vector<ScalarSend>, PhysicalCoreCount> in_sends;
    std::array<std::array<uint32_t, 2>, Slots> in_src_cores{};
    std::array<uint32_t, Slots> in_src_counts{};
    std::array<uint32_t, Slots> in_expected{};
    std::array<std::vector<wse::AllToAllVSend>, Slots> out_sends;
    std::array<uint32_t, Slots> out_expected{};

    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};

    wse::CollectiveGroup<Slots> out_group{};
    for (unsigned i = 0; i < Slots; ++i) {
        const unsigned core = physical(i);
        if (core >= PhysicalCoreCount || active[core]) throw std::invalid_argument("duplicate WO projection Core");
        cores[i] = core;
        active[core] = true;
        out_group.members[i] = {device, core};
        const auto &v = args.tensor(i).ref();
        if (v.nbytes() < layout::Workspace) throw std::invalid_argument("missing WO workspace");
        ws[i] = v.buffer.addr + v.start_offset + v.nbytes() - layout::Workspace;
        const auto win = rt_wse_local_sram(core);
        ws_offs[i] = orchestration::frame_offset(win.base, win.bytes, ws[i], layout::Workspace, layout::Workspace, 64);
        std::memset(reinterpret_cast<void *>(ws[i] + layout::InputPlan), 0, 64);
        std::memset(reinterpret_cast<void *>(ws[i] + layout::OutputPlan), 0, 64);
    }

    unsigned selected = 0;
    uint64_t shards = 0;
    for (unsigned slot = 0; slot < Slots; ++slot) {
        const unsigned core = cores[slot];
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        arenas[slot] = args.tensor(slot).ref();
        arenas[slot].manual_dep = true;
        const auto base = arenas[slot].buffer.addr + arenas[slot].start_offset;
        const auto win = rt_wse_local_sram(core);
        auto &view = views[slot];
        view[0] = arenas[slot];
        unsigned projection = Projections;
        if (has_projection(slot)) {
            projection = assignment(selected);
            if (projection >= Projections || (shards & (1ull << projection)))
                throw std::invalid_argument("invalid or duplicate WO projection shard");
            shards |= 1ull << projection;
            for (unsigned field = 0; field < 6; ++field)
                view[field] = args.tensor(Slots + selected * 6 + field).ref();
            const uint32_t notify_off = ws_offs[slot] + layout::InputPlan;
            for (unsigned j = 0; j < 2; ++j) {
                const auto &v = view[j];
                const uint32_t bytes = j ? 1024u : 32768u;
                if (v.nbytes() != bytes) throw std::invalid_argument("invalid WO input");
                const unsigned sc = source_core(v);
                if (sc == core) continue;
                const auto src_win = rt_wse_local_sram(sc);
                const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
                const uint32_t src_off =
                    orchestration::frame_offset(src_win.base, src_win.bytes, addr, bytes, bytes, 1);
                const uint32_t dst_off = orchestration::frame_offset(
                    win.base, win.bytes, base + layout::SCRATCH + 32768u * j, bytes, bytes, 1
                );
                if (in_sends[sc].size() >= MaxInSends)
                    throw std::invalid_argument("WO input sender exceeds scalar send capacity");
                in_sends[sc].push_back({src_off, dst_off, notify_off, core, bytes});
                in_expected[slot] += bytes;
                bool seen_sc = false;
                for (uint32_t k = 0; k < in_src_counts[slot]; ++k)
                    seen_sc |= in_src_cores[slot][k] == sc;
                if (!seen_sc) {
                    if (in_src_counts[slot] >= 1)
                        throw std::invalid_argument("WO projection expects codes and scales on the same source Core");
                    in_src_cores[slot][in_src_counts[slot]++] = sc;
                }
            }
            const uint32_t partial_off = orchestration::frame_offset(
                win.base, win.bytes, base + layout::PARTIAL, 8 * Slots * 256, 8 * Slots * 256, 1
            );
            for (unsigned dst = 0; dst < Slots; ++dst) {
                for (unsigned row = 0; row < 8; ++row) {
                    const uint32_t src_off = partial_off + 256u * (row * Slots + dst);
                    const uint32_t dst_off = ws_offs[dst] + layout::Rows + 256u * (8u * projection + row);
                    const uint32_t notify_off_dst = ws_offs[dst] + layout::OutputPlan;
                    out_sends[slot].push_back({dst, src_off, dst_off, 256u, notify_off_dst});
                    if (dst != slot) out_expected[dst] += 256u;
                }
            }
            ++selected;
        }
        proj_by_slot[slot] = projection;
        const auto size = arenas[slot].nbytes() - layout::Workspace;
        if (projection == Projections ?
                size != layout::PARTIAL :
                size != layout::SCRATCH && (!exchange || size != layout::SCRATCH + layout::ACTIVATION))
            throw std::invalid_argument("WO frame differs from projection role");
    }

    // Validate cross-sender non-overlap and exact incoming byte count for OutputPlan alltoallv.
    {
        struct Range {
            uint32_t begin, end;
        };
        std::array<std::vector<Range>, Slots> writes;
        std::array<uint64_t, Slots> received{};
        for (unsigned s = 0; s < Slots; ++s) {
            for (const auto &e : out_sends[s]) {
                const Range r{e.dst_offset, e.dst_offset + e.bytes};
                const uint32_t notify = ws_offs[e.dst_rank] + layout::OutputPlan;
                if (r.begin < notify + 8u && notify < r.end)
                    throw std::invalid_argument("WO partial write overlaps notification slot");
                for (const auto &prev : writes[e.dst_rank]) {
                    if (r.begin < prev.end && prev.begin < r.end)
                        throw std::invalid_argument("WO partial write interval overlap across senders");
                }
                writes[e.dst_rank].push_back(r);
                if (e.dst_rank != s) received[e.dst_rank] += e.bytes;
            }
        }
        for (unsigned d = 0; d < Slots; ++d) {
            if (received[d] != out_expected[d]) throw std::invalid_argument("WO partial incoming byte count mismatch");
        }
    }

    auto pack_in_sends = [&](CoreTaskArgs &block, unsigned core) {
        const auto &sends = in_sends[core];
        for (unsigned i = 0; i < MaxInSends; ++i) {
            if (i < sends.size()) {
                const auto &s = sends[i];
                block.add_scalar(
                    uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32),
                    uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.bytes) << 40)
                );
            } else {
                block.add_scalar(0ull, 0ull);
            }
        }
    };

    for (unsigned slot = 0; slot < Slots; ++slot) {
        const unsigned core = cores[slot];
        const unsigned projection = proj_by_slot[slot];
        // Write compact 80-rank OutputHeader + sends at ws[slot] + OutputPlan + 64.
        OutputHeader hdr{};
        hdr.send_count = static_cast<uint32_t>(out_sends[slot].size());
        hdr.recv = {ws_offs[slot] + layout::OutputPlan, out_expected[slot]};
        hdr.group = out_group;
        hdr.group.local_rank = slot;
        constexpr uint32_t OutPlanCap = layout::Rows - layout::OutputPlan - 64;
        const size_t needed = sizeof(hdr) + out_sends[slot].size() * sizeof(wse::AllToAllVSend);
        if (needed > OutPlanCap) throw std::invalid_argument("WO output plan exceeds capacity");
        auto *plan_dst = reinterpret_cast<uint8_t *>(ws[slot] + layout::OutputPlan + 64);
        std::memcpy(plan_dst, &hdr, sizeof(hdr));
        if (!out_sends[slot].empty()) {
            std::memcpy(
                plan_dst + sizeof(hdr), out_sends[slot].data(), out_sends[slot].size() * sizeof(wse::AllToAllVSend)
            );
        }
        // Save input source count and cores for contract-compliant 2-rank receive calls.
        auto *in_meta = reinterpret_cast<uint32_t *>(ws[slot] + layout::InputPlan + 16);
        in_meta[0] = in_expected[slot];
        in_meta[1] = in_src_counts[slot];
        in_meta[2] = in_src_cores[slot][0];
        in_meta[3] = in_src_cores[slot][1];
        in_meta[4] = ws_offs[slot] + layout::InputPlan;
        in_meta[5] = core;

        auto &view = views[slot];
        auto &block = blocks[slot];
        block.add_inout(arenas[slot]);
        for (unsigned field = 0; field < view.size(); ++field) {
            auto &source = view[projection < Projections ? field : 0];
            source.manual_dep = true;
            block.add_input(source);
        }
        const unsigned send_count = static_cast<unsigned>(in_sends[core].size());
        block.add_scalar(
            slot, projection, group,
            uint64_t(exchange | (send_count << 8)) | (uint64_t(core & 0xffu) << 16) | (uint64_t(device) << 32)
        );
        pack_in_sends(block, core);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    for (unsigned sc = 0; sc < PhysicalCoreCount; ++sc) {
        if (active[sc] || in_sends[sc].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many WO blocks");
        auto &sender = blocks[next_block++];
        sender.add_inout(arenas[0]);
        for (unsigned j = 0; j < 6; ++j)
            sender.add_input(arenas[0]);
        const unsigned send_count = static_cast<unsigned>(in_sends[sc].size());
        sender.add_scalar(
            Slots, Projections, group,
            uint64_t(exchange | (send_count << 8)) | (uint64_t(sc & 0xffu) << 16) | (uint64_t(device) << 32)
        );
        pack_in_sends(sender, sc);
        launch.placement.emplace_back(sc);
        launch.block_args.push_back(&sender);
    }

    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(101, invocation, launch);
}

}  // namespace dsv41::wo_projection
