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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "layout.h"
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <cstring>
#include <vector>

namespace dsv41::engram {
inline constexpr unsigned Owners = 80;

template <size_t N, class BufferFn>
inline void write_engram_table(
    const std::array<orchestration::Placement, N> &places, const std::array<layout::Table<N> *, N> &dests,
    BufferFn buffer_at
) {
    wse::CollectiveGroup<N> group{};
    std::array<wse::CollectiveBuffer, N> bufs{};
    for (size_t r = 0; r < N; ++r) {
        group.members[r] = {places[r].device, places[r].core};
        bufs[r] = buffer_at(r, places[r]);
        const auto win = rt_wse_local_sram(places[r].core);
        if (!wse::detail::valid_buffers(bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid Engram collective buffer");
    }
    for (size_t r = 0; r < N; ++r) {
        if (!dests[r]) continue;
        group.local_rank = static_cast<uint32_t>(r);
        dests[r]->group = group;
        dests[r]->buffers = bufs;
    }
}

inline void deploy(const ChipTaskArgs &args) {
    const auto device = rt_wse_device_id();
    if (args.tensor_count() != 4 * Owners || args.scalar_count() != 2 + Owners / 8)
        throw std::invalid_argument("invalid Engram arguments");
    const auto group = args.scalar<unsigned>(0), observe = args.scalar<unsigned>(1);
    if (group >= WSE_GROUP_COUNT || observe > 1) throw std::invalid_argument("invalid Engram Group or observe flag");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(Owners);
    std::vector<std::array<Tensor, 4>> views(Owners);
    std::array<orchestration::Placement, Owners> places{};
    std::array<layout::Directory *, Owners> directories{};
    std::array<uint32_t, 4> lookup_offsets{};
    bool initialize = false;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const auto core = physical_core_id(args, 2, rank, interleaved_owner(rank));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        for (unsigned j = 0; j < 4; ++j) {
            v[j] = args.tensor(rank * 4 + j).ref();
            v[j].manual_dep = true;
        }
        const auto window = rt_wse_local_sram(core);
        const auto minimum = layout::KV + (rank < 4 ? layout::LookupExtra : 0);
        const auto arena = v[0].buffer.addr + v[0].start_offset;
        const auto offset = orchestration::frame_offset(window.base, window.bytes, arena, v[0].nbytes(), minimum, 64);
        const auto directory =
            orchestration::workspace_offset(window, v[0], v[2], v[0].nbytes(), layout::DirectoryBytes, 64);
        places[rank] = {device, core, offset};
        if (rank < 4) lookup_offsets[rank] = offset + v[0].nbytes() - layout::LookupExtra;
        auto *table = reinterpret_cast<layout::Directory *>(window.base + directory);
        if (!table->ready[0]) {
            directories[rank] = table;
            std::memset(reinterpret_cast<uint8_t *>(arena) + layout::Notify, 0, layout::NotifyBytes);
            initialize = true;
        }
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1], v[2]);
        block.add_inout(v[3]);
        block.add_scalar(group, rank, observe);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    orchestration::define_group(group, members, true);
    if (initialize) {
        // Ordered FP32 statistics, with one stream per PE.
        std::array<layout::Table<80> *, 80> stat_dests{};
        for (unsigned r = 0; r < 80; ++r) {
            if (directories[r]) stat_dests[r] = &directories[r]->statistics;
        }
        write_engram_table<80>(places, stat_dests, [](size_t, const orchestration::Placement &m) {
            return wse::CollectiveBuffer{m.offset + layout::StatsF64Src,     layout::StatsF64Bytes,
                                         m.offset + layout::StatsF64Dst,     layout::StatsF64Bytes,
                                         m.offset + layout::StatsF64Scratch, layout::StatsReq.scratch_bytes,
                                         m.offset + layout::Notify + 64u,    layout::StatsReq.counter_count};
        });
        // Four-Core lookup packet AllGather.
        std::array<orchestration::Placement, 4> lookup_places{};
        std::array<layout::Table<4> *, 4> ag_dests{};
        std::array<layout::Table<4> *, 4> rows_dests{};
        for (unsigned r = 0; r < 4; ++r) {
            lookup_places[r] = places[r];
            if (directories[r]) {
                ag_dests[r] = &directories[r]->pkt_ag;
                rows_dests[r] = &directories[r]->rows_gather;
            }
        }
        write_engram_table<4>(lookup_places, ag_dests, [&](size_t r, const orchestration::Placement &m) {
            const auto req = wse::allgather_requirements(4, r, 12672);
            return wse::CollectiveBuffer{
                m.offset + layout::PacketSrc,
                12672u,
                lookup_offsets[r],
                50688u,
                0u,
                0u,
                req.counter_count ? m.offset + layout::Notify : 0u,
                req.counter_count
            };
        });
        // Optional Gather for the 192-byte row-ID records.
        if (observe) {
            write_engram_table<4>(lookup_places, rows_dests, [&](size_t r, const orchestration::Placement &m) {
                const auto req = wse::gather_requirements(4, r, 192);
                return wse::CollectiveBuffer{
                    m.offset + layout::RowSrc,
                    192u,
                    r == 0 ? m.offset + layout::Rows : 0u,
                    r == 0 ? 768u : 0u,
                    req.scratch_bytes ? lookup_offsets[r] + 50688u : 0u,
                    req.scratch_bytes,
                    req.counter_count ? m.offset + layout::Notify + 40u : 0u,
                    req.counter_count
                };
            });
        }
        // Every logical lookup owner supplies its own 20-Core group, independent of physical placement.
        for (unsigned root = 0; root < 4; ++root) {
            std::array<orchestration::Placement, 20> group_places{};
            std::array<layout::Table<20> *, 20> dests{};
            for (unsigned i = 0; i < 20; ++i) {
                const unsigned r = 4 * i + root;
                group_places[i] = places[r];
                if (directories[r]) dests[i] = &directories[r]->pkt_bcast;
            }
            write_engram_table<20>(group_places, dests, [&](size_t r, const orchestration::Placement &m) {
                const auto req = wse::broadcast_requirements(20, r, 50688);
                return wse::CollectiveBuffer{
                    r ? 0u : lookup_offsets[root],
                    r ? 0u : 50688u,
                    m.offset + layout::Packet,
                    50688u,
                    0,
                    0,
                    r ? m.offset + layout::Notify + 32u : 0u,
                    req.counter_count
                };
            });
        }
        for (auto *table : directories)
            if (table) table->ready[0] = 1;
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(104, invocation, launch);
}
}  // namespace dsv41::engram
