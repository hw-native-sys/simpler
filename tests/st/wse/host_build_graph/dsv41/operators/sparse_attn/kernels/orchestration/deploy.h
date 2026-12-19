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
#include "../../../../common/orchestration/composition.h"
#include "layout.h"
#include "../../../../common/core_placement.h"
#include <array>
#include <vector>

namespace dsv41::sparse_attn {
inline constexpr unsigned Kernel = 134;
inline constexpr unsigned BoundScalars = 6 + 4 * CoreListWords;
inline constexpr unsigned BoundArgs = 20 * sparse_attn_layout::FIELDS + BoundScalars;
using AttentionFields = std::array<std::array<Tensor, sparse_attn_layout::FIELDS>, 20>;
inline void submit_attention(
    AttentionFields &fields, const std::array<std::array<unsigned, 20>, 4> &cores,
    const std::array<unsigned, 4> &devices, unsigned child, unsigned group
) {
    std::vector<wse::GroupMember> members;
    for (unsigned device = 0; device < 4; ++device)
        for (unsigned local = 0; local < 20; ++local)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({devices[device], cores[device][local], pe});
    orchestration::define_group(group, members, true);
    std::array<CoreTaskArgs, 20> tasks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned local = 0; local < 20; ++local) {
        for (auto &view : fields[local])
            view.manual_dep = true;
        tasks[local].add_inout(fields[local][0]);
        for (unsigned field = 1; field < sparse_attn_layout::FIELDS; ++field)
            tasks[local].add_input(fields[local][field]);
        tasks[local].add_scalar(local % 5, group);
        for (unsigned lane = 0; lane < 5; ++lane) {
            const auto &peer = fields[5 * (local / 5) + lane][0];
            tasks[local].add_scalar(peer.buffer.addr + peer.start_offset);
        }
        launch.placement.emplace_back(cores[child][local]);
        launch.block_args.push_back(&tasks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
inline void deploy_bound(const ChipTaskArgs &args) {
    if (args.tensor_count() != 20 * sparse_attn_layout::FIELDS || args.scalar_count() != BoundScalars) __builtin_trap();
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.scalar<unsigned>(2 + child) != rt_wse_device_id()) __builtin_trap();
    std::array<unsigned, 4> devices;
    std::array<std::array<unsigned, 20>, 4> cores;
    for (unsigned device = 0; device < 4; ++device) {
        devices[device] = args.scalar<unsigned>(2 + device);
        const CoreList row(args, 6 + CoreListWords * device);
        for (unsigned local = 0; local < 20; ++local)
            cores[device][local] = row.core_at(local);
    }
    AttentionFields fields;
    for (unsigned local = 0; local < 20; ++local)
        for (unsigned field = 0; field < sparse_attn_layout::FIELDS; ++field)
            fields[local][field] = args.tensor(local * sparse_attn_layout::FIELDS + field).ref();
    submit_attention(fields, cores, devices, child, group);
}
inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &storage, const orchestration::Tasks &dependencies = {}) {
    return graph.call(storage, deploy_bound, dependencies);
}
}  // namespace dsv41::sparse_attn
