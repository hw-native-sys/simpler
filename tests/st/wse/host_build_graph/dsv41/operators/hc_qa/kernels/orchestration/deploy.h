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

namespace dsv41::hc_qa {
inline constexpr unsigned Tensors = 80, GroupIdScalar = 7 + 4 * CoreListWords, Scalars = GroupIdScalar + 1;
inline constexpr unsigned Projection = 1, Norm = 201;

template <unsigned Kernel>
inline void submit(const ChipTaskArgs &args) {
    const auto child = args.scalar<unsigned>(0), mask = args.scalar<unsigned>(2);
    if (child >= 4 || (mask & ~3u) || args.scalar_count() != Scalars || args.tensor_count() != Tensors)
        __builtin_trap();
    const CoreList cores(args, 7 + CoreListWords * child);
    if (args.scalar<unsigned>(3 + child) != rt_wse_device_id()) __builtin_trap();
    const auto group_id = args.scalar<unsigned>(GroupIdScalar);
    if (group_id >= 8) __builtin_trap();
    std::vector<wse::GroupEndpoint> members;
    for (unsigned rank = 0; rank < 80; ++rank) {
        const unsigned owner = rank % 4, local = rank / 4;
        const CoreList row(args, 7 + CoreListWords * owner);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({args.scalar<unsigned>(3 + owner), row.core_at(local), pe});
    }
    orchestration::define_group(group_id, members, true);
    std::array<std::array<Tensor, 4>, 20> views;
    std::array<CoreTaskArgs, 20> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group_id};
    for (unsigned local = 0; local < 20; ++local) {
        const unsigned rank = 4 * local + child, core = cores.core_at(local);
        auto &v = views[local];
        auto &task = blocks[local];
        v[0] = args.tensor(local).ref();
        v[1] = args.tensor(20 + local).ref();
        v[0].manual_dep = v[1].manual_dep = true;
        task.add_inout(v[0]);
        task.add_input(v[1]);
        if constexpr (Kernel == Norm) {
            for (unsigned i = 0; i < 2; ++i) {
                v[2 + i] = args.tensor(40 + 2 * local + i).ref();
                v[2 + i].manual_dep = true;
                task.add_input(v[2 + i]);
            }
        }
        task.add_scalar(rank, rt_wse_device_id(), group_id);
        if constexpr (Kernel == Norm) task.add_scalar(args.scalar<uint32_t>(1), mask);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&task);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
inline void deploy_norm(const ChipTaskArgs &args) { submit<Norm>(args); }
inline void deploy_projection(const ChipTaskArgs &args) { submit<Projection>(args); }
inline void deploy(const ChipTaskArgs &args) {
    deploy_norm(args);
    deploy_projection(args);
}
}  // namespace dsv41::hc_qa
