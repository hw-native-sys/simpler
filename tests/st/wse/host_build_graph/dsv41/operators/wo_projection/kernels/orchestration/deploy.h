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
inline constexpr unsigned Tensors = 40 + 16 * 6;
inline constexpr unsigned Scalars = 9 + 4 * CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != Scalars) throw std::invalid_argument("WO ABI");
    const unsigned child = args.scalar<unsigned>(0), id = args.scalar<unsigned>(5);
    unsigned devices[4];
    for (unsigned i = 0; i < 4; ++i)
        devices[i] = args.scalar<unsigned>(1 + i);
    const auto physical = [&](unsigned device, unsigned block) {
        return core_at(args, 9 + device * CoreListWords, block);
    };
    std::vector<wse::GroupMember> members;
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
    for (unsigned block = 0; block < 20; ++block) {
        arenas[block] = args.tensor(block).ref();
        arenas[block].manual_dep = true;
        const unsigned rank = 4 * block + child;
        auto &view = inputs[block];
        view[0] = args.tensor(20 + block).ref();
        unsigned projection = 64;
        if (block < 16) {
            projection = (args.scalar<uint64_t>(6 + block / 8) >> (6 * (block % 8))) & 63;
            for (unsigned field = 0; field < 6; ++field)
                view[field + 1] = args.tensor(40 + block * 6 + field).ref();
        }
        blocks[block].add_inout(arenas[block]);
        for (unsigned field = 0; field < view.size(); ++field) {
            auto &source = view[block < 16 ? field : 0];
            source.manual_dep = true;
            blocks[block].add_input(source);
        }
        blocks[block].add_scalar(rank, projection, id, args.scalar<unsigned>(8));
        launch.placement.emplace_back(physical(child, block));
        launch.block_args.push_back(&blocks[block]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(101, invocation, launch);
}
}  // namespace dsv41::wo_projection
