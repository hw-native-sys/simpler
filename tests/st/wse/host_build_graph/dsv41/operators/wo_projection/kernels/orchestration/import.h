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
#include <algorithm>
#include <array>
#include <vector>
#include "orchestration_api.h"

namespace dsv41::wo_projection {
constexpr unsigned Owners = 20, Producers = 16, Fields = 6;
constexpr unsigned ArgumentCount = Owners + 1 + Producers * Fields + 6;

// A resident panel already carries its producer's physical address. Select
// panels from whole operands only here, in logical (group, part) order.
inline Tensor panel(const Tensor &input, unsigned field, unsigned rank) {
    if (input.ndims == 2) return input;
    const unsigned group = rank / 8, part = rank % 8;
    if (field < 2) return input.slice(0, group, group + 1, 1, true);
    if (field < 4) return input.slice(0, group, group + 1).slice(1, part, part + 1, 1, true);
    return input.slice(0, rank, rank + 1, 1, true);
}

inline TaskId deploy(const ChipTaskArgs &args) {
    const auto child = args.scalar<unsigned>(0), id = args.scalar<unsigned>(5);
    std::array<unsigned, 4> devices;
    for (unsigned i = 0; i < devices.size(); ++i)
        devices[i] = args.scalar<unsigned>(1 + i);
    // Physical barrier order is independent of payload rank and Worker order.
    std::sort(devices.begin(), devices.end());
    std::vector<wse::GroupMember> members;
    for (unsigned device : devices)
        for (unsigned core = 0; core < Owners; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
    rt_define_wse_group(id, members);

    std::array<CoreTaskArgs, Owners> blocks;
    std::array<std::array<Tensor, Fields>, Owners> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    for (unsigned core = 0; core < Owners; ++core) {
        const unsigned rank = 4 * core + child;
        blocks[core].add_inout(args.tensor(core).ref());
        blocks[core].add_input(args.tensor(Owners).ref());
        for (unsigned field = 0; field < Fields; ++field) {
            // Output-only owners participate in both barriers without projecting.
            const auto &input = args.tensor(Owners + 1 + field * Producers + core % Producers).ref();
            views[core][field] = core < Producers ? panel(input, field, rank) : input;
            blocks[core].add_input(views[core][field]);
        }
        blocks[core].add_scalar(rank, rt_wse_device_id(), id);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Owners);
    invocation.launch_spec.set_require_sync_start(true);
    std::vector<TaskId> dependencies;
    for (uint32_t i = 0; i < args.explicit_dep_count(); ++i)
        dependencies.push_back(args.explicit_dep(i));
    invocation.set_dependencies(dependencies.data(), dependencies.size());
    return rt_submit_wse_task(101, invocation, launch).task_id();
}
}  // namespace dsv41::wo_projection
