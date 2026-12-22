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
#include <stdexcept>
#include <vector>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::weights {
inline constexpr unsigned Blocks = 20, Tensors = 2 * Blocks, Scalars = 8 + 4 * CoreListWords;
inline void submit(const ChipTaskArgs &a) {
    if (a.tensor_count() != Tensors || a.scalar_count() != Scalars || a.scalar<unsigned>(0) != Blocks ||
        a.scalar<unsigned>(1) != 0 || a.scalar<unsigned>(3) >= 8)
        throw std::invalid_argument("invalid weights projection arguments");
    const auto group = a.scalar<unsigned>(3);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<CoreTaskArgs, Blocks> block_args;
    std::array<std::array<Tensor, 2>, Blocks> views;
    for (unsigned child = 0; child < 4; ++child) {
        const auto device = a.scalar<unsigned>(4 + child);
        const CoreList cores(a, 8 + child * CoreListWords);
        for (unsigned i = 0; i < Blocks; ++i) {
            const auto core = cores.core_at(i);
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            if (device != rt_wse_device_id()) continue;
            auto &v = views[i];
            v[0] = a.tensor(2 * i).ref();
            v[1] = a.tensor(2 * i + 1).ref();
            v[0].manual_dep = v[1].manual_dep = true;
            auto &task = block_args[i];
            task.add_inout(v[0]);
            task.add_input(v[1]);
            task.add_scalar(a.scalar<unsigned>(1), group);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&task);
        }
    }
    if (launch.block_args.size() != Blocks) throw std::invalid_argument("invalid weights Device order");
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(a.scalar<unsigned>(2), invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming = {}) {
    return graph.call(args, submit, incoming);
}
}  // namespace dsv41::weights
