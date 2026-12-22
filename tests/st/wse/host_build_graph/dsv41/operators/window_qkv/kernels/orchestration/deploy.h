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

namespace dsv41::window_qkv {
inline constexpr unsigned Tensors = 36, KvBase = 7 + 4 * CoreListWords;
inline constexpr unsigned Scalars = KvBase + 4 * CoreListWords;
inline constexpr unsigned QueryKernel = 17, CompensatedKernel = 137, KvKernel = 18;
// Rank r maps to Device r%4 and that Device's KV CoreList entry r/4, four PEs each.
inline std::vector<wse::GroupEndpoint>
kv_group_members(const ChipTaskArgs &args, unsigned device_base, unsigned cores_base) {
    std::vector<wse::GroupEndpoint> members;
    members.reserve(160);
    for (unsigned rank = 0; rank < 40; ++rank) {
        const unsigned device = rank % 4;
        const CoreList cores(args, cores_base + CoreListWords * device);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({args.scalar<unsigned>(device_base + device), cores.core_at(rank / 4), pe});
    }
    return members;
}
inline void deploy_query(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.tensor_count() != Tensors || args.scalar_count() != Scalars ||
        args.scalar<unsigned>(3 + child) != rt_wse_device_id())
        __builtin_trap();
    const CoreList query(args, 7 + CoreListWords * child);
    std::array<Tensor, 16> q;
    std::array<CoreTaskArgs, 16> q_compute;
    WseLaunchSpec q_launch;
    q_launch.thread_num = 4;
    for (unsigned local = 0; local < 16; ++local) {
        q[local] = args.tensor(local).ref();
        q[local].manual_dep = true;
        q_compute[local].add_inout(q[local]);
        q_launch.placement.emplace_back(query.core_at(local));
        q_launch.block_args.push_back(&q_compute[local]);
    }
    CoreTaskArgs project_q;
    project_q.launch_spec.set_block_num(16);
    orchestration::submit(args.scalar<unsigned>(2) ? CompensatedKernel : QueryKernel, project_q, q_launch);
}
inline void deploy_kv(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.tensor_count() != Tensors || args.scalar_count() != Scalars ||
        args.scalar<unsigned>(3 + child) != rt_wse_device_id())
        __builtin_trap();
    const CoreList kv(args, KvBase + CoreListWords * child);
    const auto members = kv_group_members(args, 3, KvBase);
    orchestration::define_group(group, members, true);
    std::array<Tensor, 10> k, tables;
    WseLaunchSpec k_launch;
    std::array<CoreTaskArgs, 10> tasks;
    k_launch.thread_num = 4;
    k_launch.group_ids = {group};
    for (unsigned local = 0; local < 10; ++local) {
        k_launch.placement.emplace_back(kv.core_at(local));
        k[local] = args.tensor(16 + local).ref();
        tables[local] = args.tensor(26 + local).ref();
        k[local].manual_dep = tables[local].manual_dep = true;
        tasks[local].add_inout(k[local]);
        tasks[local].add_input(tables[local]);
        tasks[local].add_scalar(4 * local + child, rt_wse_device_id(), group);
        k_launch.block_args.push_back(&tasks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(10);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(KvKernel, invocation, k_launch);
}
inline void deploy(const ChipTaskArgs &args) {
    deploy_query(args);
    deploy_kv(args);
}
}  // namespace dsv41::window_qkv
