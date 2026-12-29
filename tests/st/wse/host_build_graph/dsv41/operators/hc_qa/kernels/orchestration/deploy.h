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
#include "../../../../common/orchestration/collective_plan.h"
#include "layout.h"
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::hc_qa {
inline constexpr unsigned Owners = 80, Projection = 1, Norm = 201;

template <class BufferFn>
inline void write_hc_table(
    const std::array<orchestration::Placement, layout::RANKS> &places,
    const std::array<uint8_t *, layout::RANKS> &dests, BufferFn buffer_at
) {
    wse::CollectiveGroup<layout::RANKS> group{};
    std::array<wse::CollectiveBuffer, layout::RANKS> bufs{};
    for (size_t r = 0; r < layout::RANKS; ++r) {
        group.members[r] = {places[r].device, places[r].core};
        bufs[r] = buffer_at(r, places[r]);
        if (!wse::detail::valid_buffers(bufs[r], uint64_t(places[r].offset) + layout::FRAME_BYTES, false))
            throw std::invalid_argument("invalid HC QA collective buffer");
    }
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<layout::RANKS>) + 3u) & ~3u;
    for (size_t r = 0; r < layout::RANKS; ++r) {
        if (!dests[r]) continue;
        group.local_rank = static_cast<uint32_t>(r);
        std::memcpy(dests[r], &group, sizeof(group));
        std::memcpy(dests[r] + BufOff, bufs.data(), sizeof(bufs));
    }
}

inline void write_hc_inputs(
    const std::array<orchestration::Placement, layout::RANKS> &places,
    const std::array<uint8_t *, layout::RANKS> &dests, const std::array<uint32_t, layout::RANKS> &notifies,
    const std::vector<std::array<uint32_t, 5>> &edges, uint32_t capacity
) {
    struct Span {
        uint32_t start, bytes;
    };
    auto overlaps = [](uint32_t a, uint32_t n, uint32_t b, uint32_t m) {
        return n && m && uint64_t(a) < uint64_t(b) + m && uint64_t(b) < uint64_t(a) + n;
    };
    std::array<std::vector<wse::AllToAllVSend>, layout::RANKS> sends{};
    std::array<uint32_t, layout::RANKS> incoming{};
    std::array<std::vector<Span>, layout::RANKS> dst_spans{};
    for (const auto &e : edges) {
        const auto [src_r, src_off, dst_r, dst_off, bytes] = e;
        if (!bytes) continue;
        for (const auto &prev : dst_spans[dst_r])
            if (overlaps(dst_off, bytes, prev.start, prev.bytes))
                throw std::invalid_argument("HC QA input destinations overlap");
        dst_spans[dst_r].push_back({dst_off, bytes});
        if (src_r != dst_r) incoming[dst_r] += bytes;
        sends[src_r].push_back({dst_r, src_off, dst_off, bytes, notifies[dst_r]});
    }
    wse::CollectiveGroup<layout::RANKS> group{};
    for (size_t r = 0; r < layout::RANKS; ++r)
        group.members[r] = {places[r].device, places[r].core};
    for (size_t r = 0; r < layout::RANKS; ++r) {
        if (!dests[r]) continue;
        const uint64_t needed =
            sizeof(wse::CollectiveGroup<layout::RANKS>) + 12 + sends[r].size() * sizeof(wse::AllToAllVSend);
        if (needed > capacity) throw std::invalid_argument("HC QA input plan exceeds capacity");
        group.local_rank = static_cast<uint32_t>(r);
        const uint32_t cnt = static_cast<uint32_t>(sends[r].size());
        const wse::AllToAllVReceive recv{notifies[r], incoming[r]};
        std::memcpy(dests[r], &group, sizeof(group));
        std::memcpy(dests[r] + sizeof(group), &cnt, 4);
        std::memcpy(dests[r] + sizeof(group) + 4, &recv, 8);
        if (cnt) std::memcpy(dests[r] + sizeof(group) + 12, sends[r].data(), cnt * sizeof(wse::AllToAllVSend));
    }
}

inline void deploy_phase(
    const ChipTaskArgs &args, bool normalizing, const std::array<Tensor, 80> *x = nullptr,
    const std::array<Tensor, 80> *pre_mix = nullptr
) {
    if (args.scalar_count() != 3 + Owners / 8) throw std::invalid_argument("invalid HC QA arguments");
    const auto device = rt_wse_device_id();
    const auto group = args.scalar<unsigned>(0), mask = args.scalar<unsigned>(2);
    if (group >= WSE_GROUP_COUNT || mask & ~3u) throw std::invalid_argument("invalid HC QA Group or mask");
    unsigned operand = Owners;
    if (args.tensor_count() != operand + Owners * ((mask & 1u) + (mask >> 1)))
        throw std::invalid_argument("invalid HC QA operand count");
    std::vector<CoreTaskArgs> blocks(Owners);
    std::vector<std::array<Tensor, 3>> views(Owners);
    std::vector<wse::GroupEndpoint> members;
    std::array<orchestration::Placement, layout::RANKS> places{};
    std::array<uint8_t *, layout::RANKS> frame_ptrs{};
    std::array<uint8_t *, layout::RANKS> stat_dests{};
    std::array<uint8_t *, layout::RANKS> stat_bcast_dests{};
    std::array<uint8_t *, layout::RANKS> packed_dests{};
    std::array<uint8_t *, layout::RANKS> input_dests{};
    std::array<uint32_t, layout::RANKS> input_notifies{};
    bool need_init = false;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const unsigned core = physical_core_id(args, 3, rank, interleaved_owner(rank));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = args.tensor(rank).ref();
        v[0].manual_dep = true;
        const auto win = rt_wse_local_sram(core);
        const auto addr = v[0].buffer.addr + v[0].start_offset;
        const auto frame_off =
            orchestration::frame_offset(win.base, win.bytes, addr, v[0].nbytes(), layout::FRAME_BYTES, 64);
        places[rank] = {device, core, frame_off};
        input_notifies[rank] = frame_off + layout::INPUT_NOTIFY_OFF;
        frame_ptrs[rank] = reinterpret_cast<uint8_t *>(win.base + frame_off);
        if (!frame_ptrs[rank][layout::COMM_READY]) {
            need_init = true;
            std::memset(frame_ptrs[rank] + layout::COMM_NOTIFY, 0, layout::COMM_NOTIFY_BYTES);
            stat_dests[rank] = frame_ptrs[rank] + layout::STAT_TABLE_OFF;
            stat_bcast_dests[rank] = frame_ptrs[rank] + layout::STAT_BCAST_TABLE_OFF;
            packed_dests[rank] = frame_ptrs[rank] + layout::PACKED_TABLE_OFF;
            input_dests[rank] = frame_ptrs[rank] + layout::INPUT_PLAN_OFF;
        }
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        if (normalizing || mask) {
            v[1] = (mask & 1u) ? args.tensor(operand++).ref() : v[0].slice(0, 0, 4096);
            v[2] = (mask & 2u) ? args.tensor(operand++).ref() : v[0].slice(0, 4096, 4224);
            if (normalizing && x && pre_mix) {
                v[1] = (*x)[rank];
                v[2] = (*pre_mix)[rank];
            }
            v[1].manual_dep = v[2].manual_dep = !(normalizing && x);
        }
        if (normalizing) {
            block.add_input(v[1], v[2]);
            block.add_scalar(rank, device, group, args.scalar<uint32_t>(1), mask);
        } else {
            block.add_scalar(rank, device, group);
        }
        block.add_scalar(layout::PRIVATE_BYTES);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    if (need_init) {
        write_hc_table(places, stat_dests, [&](size_t r, const orchestration::Placement &m) {
            const auto req = wse::gather_requirements(layout::RANKS, static_cast<uint32_t>(r), layout::STAT_PAYLOAD);
            const uint32_t temp = m.offset + layout::PRIVATE_BYTES;
            return wse::CollectiveBuffer{
                m.offset + static_cast<uint32_t>(layout::STATISTICS),
                layout::STAT_PAYLOAD,
                r ? 0u : temp + layout::COMM_DST,
                r ? 0u : layout::STAT_PAYLOAD * layout::RANKS,
                req.scratch_bytes ? temp + layout::COMM_SRC : 0u,
                req.scratch_bytes,
                req.counter_count ? m.offset + layout::STAT_NOTIFY_OFF : 0u,
                req.counter_count
            };
        });
        write_hc_table(places, stat_bcast_dests, [&](size_t r, const orchestration::Placement &m) {
            const auto req = wse::broadcast_requirements(layout::RANKS, static_cast<uint32_t>(r), layout::STAT_PAYLOAD);
            const uint32_t temp = m.offset + layout::PRIVATE_BYTES;
            return wse::CollectiveBuffer{
                r ? 0u : temp + layout::COMM_SRC,
                r ? 0u : layout::STAT_PAYLOAD,
                m.offset + static_cast<uint32_t>(layout::STATISTICS),
                layout::STAT_PAYLOAD,
                0u,
                0u,
                req.counter_count ? m.offset + layout::STAT_BCAST_NOTIFY_OFF : 0u,
                req.counter_count
            };
        });
        write_hc_table(places, packed_dests, [&](size_t, const orchestration::Placement &m) {
            return wse::CollectiveBuffer{
                m.offset + static_cast<uint32_t>(layout::PACKED),
                layout::QA_PAYLOAD,
                (m.offset + layout::PRIVATE_BYTES) + layout::COMM_DST,
                layout::QA_PAYLOAD,
                (m.offset + layout::PRIVATE_BYTES) + layout::COMM_SCRATCH,
                layout::QA_REQ.scratch_bytes,
                m.offset + layout::PACKED_NOTIFY_OFF,
                layout::QA_REQ.counter_count
            };
        });
        std::vector<std::array<uint32_t, 5>> edges;
        std::array<uint32_t, layout::RANKS> remote_masks{};
        if (mask) {
            constexpr uint32_t field_offs[2] = {0u, 4096u};
            constexpr uint32_t field_sizes[2] = {4096u, 128u};
            for (unsigned dst = 0; dst < layout::RANKS; ++dst) {
                for (unsigned bit = 0; bit < 2; ++bit) {
                    if (!(mask & (1u << bit))) continue;
                    const auto &input = views[dst][1 + bit];
                    const auto addr = input.buffer.addr + input.start_offset * get_element_size(input.dtype);
                    unsigned src = 0;
                    uint32_t src_off = 0;
                    for (; src < Owners; ++src) {
                        const auto win = rt_wse_local_sram(places[src].core);
                        if (addr < win.base || addr - win.base >= win.bytes) continue;
                        src_off =
                            orchestration::frame_offset(win.base, win.bytes, addr, input.nbytes(), field_sizes[bit], 1);
                        break;
                    }
                    if (src >= layout::RANKS) throw std::invalid_argument("invalid HC resident source rank");
                    if (src == dst) continue;
                    edges.push_back({src, src_off, dst, places[dst].offset + field_offs[bit], field_sizes[bit]});
                    remote_masks[dst] |= 1u << bit;
                }
            }
        }
        write_hc_inputs(places, input_dests, input_notifies, edges, layout::INPUT_PLAN_CAPACITY);
        for (unsigned rank = 0; rank < layout::RANKS; ++rank) {
            if (!stat_dests[rank]) continue;
            std::memcpy(frame_ptrs[rank] + layout::INPUT_MASK_OFF, &remote_masks[rank], sizeof(uint32_t));
            frame_ptrs[rank][layout::COMM_READY] = 1;
        }
    }

    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Owners);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(normalizing ? Norm : Projection, invocation, launch);
}

inline void deploy_norm(const ChipTaskArgs &args) { deploy_phase(args, true); }
inline void deploy_projection(const ChipTaskArgs &args) { deploy_phase(args, false); }

}  // namespace dsv41::hc_qa
