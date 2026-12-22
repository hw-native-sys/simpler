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
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <vector>

namespace dsv41::engram {
inline constexpr unsigned Tensors = 80, Scalars = 26 + 4 * CoreListWords;

inline void deploy(const ChipTaskArgs &args) {
    if (args.scalar_count() != Scalars || args.tensor_count() != Tensors) __builtin_trap();
    const unsigned group_id = args.scalar<unsigned>(0), observe = args.scalar<unsigned>(1);
    if (group_id >= 8 || observe > 1) __builtin_trap();
    const auto device = rt_wse_device_id();
    unsigned child = 4;
    std::vector<wse::GroupEndpoint> members;
    for (unsigned c = 0; c < 4; ++c) {
        const auto id = args.scalar<unsigned>(22 + c);
        if (id == device) child = c;
        const CoreList row(args, 26 + CoreListWords * c);
        for (unsigned i = 0; i < 20; ++i)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({id, row.core_at(i), pe});
    }
    if (child == 4) __builtin_trap();
    orchestration::define_group(group_id, members, true);
    const CoreList cores(args, 26 + CoreListWords * child);
    std::array<std::array<Tensor, 4>, 20> views;
    std::array<CoreTaskArgs, 20> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group_id};
    for (unsigned i = 0; i < 20; ++i) {
        const unsigned rank = args.scalar<unsigned>(2 + i);
        if (rank >= 80) __builtin_trap();
        auto &v = views[i];
        for (unsigned j = 0; j < 4; ++j) {
            v[j] = args.tensor(i * 4 + j).ref();
            v[j].manual_dep = true;
        }
        blocks[i].add_inout(v[0]);
        blocks[i].add_input(v[1]);
        blocks[i].add_input(v[2]);
        blocks[i].add_inout(v[3]);
        blocks[i].add_scalar(group_id, rank, device, observe);
        launch.placement.emplace_back(cores.core_at(i));
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(104, invocation, launch);
}
}  // namespace dsv41::engram
