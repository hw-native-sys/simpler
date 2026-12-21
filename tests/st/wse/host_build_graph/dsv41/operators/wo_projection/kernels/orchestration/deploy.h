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
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <array>

namespace dsv41::wo_projection {
#include "layout.h"
inline constexpr unsigned Tensors = 40 + 16 * 6;
inline constexpr unsigned Scalars = 9 + 4 * CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != Scalars) throw std::invalid_argument("WO ABI");
    const unsigned child = args.scalar<unsigned>(0), id = args.scalar<unsigned>(5);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(1 + i);
    const auto roles = args.scalar<uint64_t>(8);
    const unsigned mask = roles >> 1;
    if (child >= 4 || devices[child] != rt_wse_device_id() || id >= 8 || roles >> 21 ||
        __builtin_popcount(mask) != 16 || args.scalar<uint64_t>(6) >> 48 || args.scalar<uint64_t>(7) >> 48)
        throw std::invalid_argument("invalid WO projection roles or Device");
    const auto physical = [&](unsigned device, unsigned block) {
        return core_at(args, 9 + device * CoreListWords, block);
    };
    std::vector<wse::GroupEndpoint> members;
    for (unsigned rank = 0; rank < 80; ++rank)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({devices[rank % 4], physical(rank % 4, rank / 4), pe});
    orchestration::define_group(id, members, true);
    std::array<CoreTaskArgs, 20> blocks;
    std::array<std::array<Tensor, 7>, 20> inputs;
    std::array<Tensor, 20> arenas;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    unsigned selected = 0;
    uint64_t shards = 0;
    for (unsigned block = 0; block < 20; ++block) {
        arenas[block] = args.tensor(block).ref();
        arenas[block].manual_dep = true;
        const unsigned rank = 4 * block + child;
        auto &view = inputs[block];
        view[0] = args.tensor(20 + block).ref();
        unsigned projection = 64;
        if (mask & (1u << block)) {
            projection = (args.scalar<uint64_t>(6 + selected / 8) >> (6 * (selected % 8))) & 63;
            if (shards & (1ull << projection)) throw std::invalid_argument("duplicate WO projection shard");
            shards |= 1ull << projection;
            for (unsigned field = 0; field < 6; ++field)
                view[field + 1] = args.tensor(40 + selected * 6 + field).ref();
            ++selected;
        }
        const auto size = arenas[block].nbytes();
        if (projection == 64 ?
                size != layout::PARTIAL :
                size != layout::SCRATCH && (!(roles & 1) || size != layout::SCRATCH + layout::ACTIVATION))
            throw std::invalid_argument("WO frame differs from projection role");
        blocks[block].add_inout(arenas[block]);
        for (unsigned field = 0; field < view.size(); ++field) {
            auto &source = view[projection < 64 ? field : 0];
            source.manual_dep = true;
            blocks[block].add_input(source);
        }
        blocks[block].add_scalar(rank, projection, id, static_cast<unsigned>(roles & 1));
        launch.placement.emplace_back(physical(child, block));
        launch.block_args.push_back(&blocks[block]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(101, invocation, launch);
}
}  // namespace dsv41::wo_projection
