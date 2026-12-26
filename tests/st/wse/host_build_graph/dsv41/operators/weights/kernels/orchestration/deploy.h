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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::weights {
inline constexpr unsigned Blocks = 20, Tensors = 2 * Blocks;
inline constexpr struct Submit {
    template <class Args>
    void operator()(const Args &args) const {
        constexpr unsigned Ranks = 4 * Blocks;
        const auto scalars = args.scalar_count();
        if (args.tensor_count() != 2 * Ranks || (scalars != 2 && scalars != 2 + Ranks / 8))
            throw std::invalid_argument("invalid weights arguments");
        const auto group = args.template scalar<unsigned>(1);
        if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid weights Group");
        const auto device = rt_wse_device_id();
        std::vector<wse::GroupEndpoint> members;
        std::vector<CoreTaskArgs> blocks(Ranks);
        std::vector<std::array<Tensor, 2>> views(Ranks);
        WseLaunchSpec launch;
        launch.thread_num = 4;
        launch.group_ids = {group};
        for (unsigned rank = 0; rank < Ranks; ++rank) {
            const auto core = physical_core_id(args, 2, rank, interleaved_owner(rank));
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            auto &v = views[rank];
            v[0] = args.tensor(2 * rank).ref();
            v[1] = args.tensor(2 * rank + 1).ref();
            v[0].manual_dep = v[1].manual_dep = true;
            auto &task = blocks[rank];
            task.add_inout(v[0]);
            task.add_input(v[1]);
            task.add_scalar(0, group);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&task);
        }
        orchestration::define_group(group, members, true);
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(Ranks);
        invocation.launch_spec.set_require_sync_start(true);
        orchestration::submit(args.template scalar<unsigned>(0), invocation, launch);
    }
} submit{};

}  // namespace dsv41::weights
