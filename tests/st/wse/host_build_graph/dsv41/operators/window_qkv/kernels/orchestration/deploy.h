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

namespace dsv41::window_qkv {
inline constexpr unsigned QueryKernel = 17, CompensatedKernel = 137, KvKernel = 18;

inline void validate(const ChipTaskArgs &root) {
    if (root.tensor_count() != 144 || root.scalar_count() != 15 || root.scalar<unsigned>(0) >= WSE_GROUP_COUNT ||
        root.scalar<unsigned>(1) > 1)
        throw std::invalid_argument("invalid QKV root arguments");
}

inline void deploy_query(const ChipTaskArgs &root) {
    validate(root);
    std::vector<CoreTaskArgs> blocks(64);
    std::vector<Tensor> queries(64);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 64; ++rank) {
        queries[rank] = root.tensor(rank).ref();
        queries[rank].manual_dep = true;
        blocks[rank].add_inout(queries[rank]);
        launch.placement.emplace_back(physical_core_id(root, 2, rank, interleaved_owner(rank)));
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs args;
    args.launch_spec.set_block_num(blocks.size());
    orchestration::submit(root.scalar<unsigned>(1) ? CompensatedKernel : QueryKernel, args, launch);
}

inline void deploy_kv(const ChipTaskArgs &root) {
    validate(root);
    const auto device = rt_wse_device_id();
    const auto group = root.scalar<unsigned>(0);
    std::vector<CoreTaskArgs> blocks(40);
    std::vector<Tensor> keys(40), tables(40);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < 40; ++rank) {
        const auto core =
            physical_core_id(root, 2, 64 + rank, region_owner(rank % ReticleCount, 20 + rank / ReticleCount));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        keys[rank] = root.tensor(64 + rank).ref();
        tables[rank] = root.tensor(104 + rank).ref();
        keys[rank].manual_dep = tables[rank].manual_dep = true;
        blocks[rank].add_inout(keys[rank]);
        blocks[rank].add_input(tables[rank]);
        blocks[rank].add_scalar(rank, device, group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs args;
    args.launch_spec.set_block_num(blocks.size());
    args.launch_spec.set_require_sync_start(true);
    orchestration::define_group(group, members, true);
    orchestration::submit(KvKernel, args, launch);
}

}  // namespace dsv41::window_qkv
