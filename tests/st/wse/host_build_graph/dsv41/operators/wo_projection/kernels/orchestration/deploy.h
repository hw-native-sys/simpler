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
#include <stdexcept>
#include <vector>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::wo_projection {
#include "layout.h"
inline constexpr unsigned Slots = 80, Projections = 64, Tensors = 2 * Slots + Projections * 6;

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args,
    const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            constexpr unsigned Header = 4, RankWords = Projections / 8, PlacementWords = Slots / 8;
            if (args.tensor_count() != Tensors || (args.scalar_count() != Header + RankWords &&
                                                   args.scalar_count() != Header + RankWords + PlacementWords))
                throw std::invalid_argument("invalid WO projection stage views");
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

            std::vector<wse::GroupEndpoint> members;
            std::vector<CoreTaskArgs> blocks(Slots);
            std::vector<std::array<Tensor, 7>> views(Slots);
            std::vector<Tensor> arenas(Slots);
            WseLaunchSpec launch;
            launch.thread_num = 4;
            launch.group_ids = {group};
            unsigned selected = 0;
            uint64_t shards = 0;
            for (unsigned slot = 0; slot < Slots; ++slot) {
                const unsigned core = physical(slot);
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({device, core, pe});
                arenas[slot] = args.tensor(slot).ref();
                arenas[slot].manual_dep = true;
                auto &view = views[slot];
                view[0] = args.tensor(Slots + slot).ref();
                unsigned projection = Projections;
                if (has_projection(slot)) {
                    projection = assignment(selected);
                    if (projection >= Projections || (shards & (1ull << projection)))
                        throw std::invalid_argument("invalid or duplicate WO projection shard");
                    shards |= 1ull << projection;
                    for (unsigned field = 0; field < 6; ++field)
                        view[field + 1] = args.tensor(2 * Slots + selected * 6 + field).ref();
                    ++selected;
                }
                const auto size = arenas[slot].nbytes();
                if (projection == Projections ?
                        size != layout::PARTIAL :
                        size != layout::SCRATCH && (!exchange || size != layout::SCRATCH + layout::ACTIVATION))
                    throw std::invalid_argument("WO frame differs from projection role");
                blocks[slot].add_inout(arenas[slot]);
                for (unsigned field = 0; field < view.size(); ++field) {
                    auto &source = view[projection < Projections ? field : 0];
                    source.manual_dep = true;
                    blocks[slot].add_input(source);
                }
                blocks[slot].add_scalar(slot, projection, group, exchange);
                launch.placement.emplace_back(core);
                launch.block_args.push_back(&blocks[slot]);
            }
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(Slots);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(101, invocation, launch);
        },
        incoming
    );
}

}  // namespace dsv41::wo_projection
