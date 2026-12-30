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

namespace dsv41::weights {
inline constexpr unsigned Blocks = 20, Tensors = 2 * Blocks;
inline constexpr struct Submit {
    template <class Args>
    void operator()(const Args &args) const {
        static_assert(Ranks == 4 * Blocks);
        const auto scalars = args.scalar_count();
        if (args.tensor_count() != 2 * Ranks || (scalars != 2 && scalars != 2 + Ranks / 8))
            throw std::invalid_argument("invalid weights arguments");
        const auto group = args.template scalar<unsigned>(1);
        if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid weights Group");
        const auto device = rt_wse_device_id();
        std::vector<wse::GroupEndpoint> members;
        std::vector<CoreTaskArgs> blocks(Ranks);
        std::vector<std::array<Tensor, 2>> views(Ranks);
        std::array<orchestration::Placement, Ranks> rank_places{};
        std::array<uint32_t, Ranks> src_offs{};
        std::array<uint8_t *, Ranks> ws_ptrs{};
        unsigned owner = Ranks;
        uint32_t owner_dst_off = 0;
        WseLaunchSpec launch;
        launch.thread_num = 4;
        launch.group_ids = {group};
        for (unsigned rank = 0; rank < Ranks; ++rank) {
            const auto core = physical_core_id(args, 2, rank, interleaved_owner(rank));
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            auto &v = views[rank];
            v[0] = args.tensor(2 * rank).ref();
            v[1] = args.tensor(2 * rank + 1).ref();
            v[0].manual_dep = v[1].manual_dep = true;
            const auto win = rt_wse_local_sram(core);
            const auto addr = v[0].buffer.addr + v[0].start_offset;
            const auto offset =
                orchestration::frame_offset(win.base, win.bytes, addr, v[0].nbytes(), sizeof(Control), 64);
            const auto &h = *reinterpret_cast<const Control *>(addr);
            if (rank == 0) owner = h.owner;
            if (owner >= Ranks || h.owner != owner || h.rank != rank || h.extent != v[0].nbytes() ||
                uint64_t(h.lanes) + WorkspaceRequired > h.extent ||
                (rank == owner && uint64_t(h.comm) + Payload > h.extent))
                throw std::invalid_argument("invalid weights frame");
            rank_places[rank] = {device, core, offset + h.lanes};
            ws_ptrs[rank] = reinterpret_cast<uint8_t *>(addr + h.lanes);
            src_offs[rank] = h.projection ?
                                 offset + h.partial :
                                 orchestration::frame_offset(
                                     win.base, win.bytes, v[1].buffer.addr + v[1].start_offset * sizeof(float),
                                     v[1].nbytes(), Payload, 4
                                 );
            if (rank == owner) owner_dst_off = offset + h.comm;
            auto &task = blocks[rank];
            task.add_inout(v[0]);
            task.add_input(v[1]);
            task.add_scalar(0, group);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&task);
        }
        std::array<size_t, Ranks> order{};
        for (size_t lr = 0; lr < Ranks; ++lr)
            order[lr] = lr == 0 ? owner : (lr <= owner ? lr - 1 : lr);
        std::array<orchestration::Placement, Ranks> ordered{};
        std::array<Table<Ranks> *, Ranks> table_dests{};
        bool need_init = false;
        for (size_t lr = 0; lr < Ranks; ++lr) {
            const size_t r = order[lr];
            ordered[lr] = rank_places[r];
            if (ws_ptrs[r] && !ws_ptrs[r][ReadyOff]) {
                need_init = true;
                std::memset(ws_ptrs[r] + NotifyOff, 0, NotifyBytes);
                table_dests[lr] = reinterpret_cast<Table<Ranks> *>(ws_ptrs[r] + TableOff);
            }
        }
        if (need_init) {
            wse::CollectiveGroup<Ranks> group{};
            std::array<wse::CollectiveBuffer, Ranks> bufs{};
            for (size_t lr = 0; lr < Ranks; ++lr) {
                const size_t r = order[lr];
                const auto &m = ordered[lr];
                const auto req = wse::reduce_requirements<float>(Ranks, lr, Payload);
                group.members[lr] = {m.device, m.core};
                bufs[lr] = {
                    src_offs[r],
                    Payload,
                    lr == 0 ? owner_dst_off : 0u,
                    lr == 0 ? Payload : 0u,
                    req.scratch_bytes ? m.offset + ScratchOff : 0u,
                    req.scratch_bytes,
                    req.counter_count ? m.offset + NotifyOff : 0u,
                    req.counter_count
                };
                const auto win = rt_wse_local_sram(m.core);
                if (!wse::detail::valid_buffers(bufs[lr], win.bytes, false))
                    throw std::invalid_argument("invalid weights collective buffer");
            }
            for (size_t lr = 0; lr < Ranks; ++lr) {
                const size_t r = order[lr];
                if (!table_dests[lr]) continue;
                group.local_rank = static_cast<uint32_t>(lr);
                table_dests[lr]->group = group;
                table_dests[lr]->buffers = bufs;
                ws_ptrs[r][ReadyOff] = 1;
            }
        }

        orchestration::define_group(group, members, true);
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(Ranks);
        invocation.launch_spec.set_require_sync_start(true);
        orchestration::submit(args.template scalar<unsigned>(0), invocation, launch);
    }
} submit{};

}  // namespace dsv41::weights
