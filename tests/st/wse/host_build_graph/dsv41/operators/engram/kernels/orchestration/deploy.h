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
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <vector>

namespace dsv41::engram {
inline constexpr unsigned Owners = 80;

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args,
    const orchestration::Tasks &incoming = {}
) {
    const auto device = rt_wse_device_id();
    if (args.tensor_count() != 4 * Owners || (args.scalar_count() != 2 && args.scalar_count() != 2 + Owners / 8))
        throw std::invalid_argument("invalid Engram stage views");
    const auto group = args.scalar<unsigned>(0), observe = args.scalar<unsigned>(1);
    if (group >= WSE_GROUP_COUNT || observe > 1) throw std::invalid_argument("invalid Engram Group or observe flag");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(Owners);
    std::vector<std::array<Tensor, 4>> views(Owners);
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
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1], v[2]);
        block.add_inout(v[3]);
        block.add_scalar(group, rank, device, observe);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(104, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::engram
