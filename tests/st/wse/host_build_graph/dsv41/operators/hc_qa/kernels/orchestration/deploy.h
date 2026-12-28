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

namespace dsv41::hc_qa {
inline constexpr unsigned Owners = 80, Projection = 1, Norm = 201;

inline void deploy_phase(
    const ChipTaskArgs &args, bool normalizing, const std::array<Tensor, 80> *x = nullptr,
    const std::array<Tensor, 80> *pre_mix = nullptr
) {
    if (args.scalar_count() != 3 + Owners / 8) throw std::invalid_argument("invalid HC QA arguments");
    const auto device = rt_wse_device_id();
    const auto group = args.scalar<unsigned>(0), mask = args.scalar<unsigned>(2);
    if (group >= WSE_GROUP_COUNT || mask & ~3u) throw std::invalid_argument("invalid HC QA Group or mask");
    unsigned operand = 2 * Owners;
    if (args.tensor_count() != operand + Owners * ((mask & 1u) + (mask >> 1)))
        throw std::invalid_argument("invalid HC QA operand count");
    std::vector<CoreTaskArgs> blocks(Owners);
    std::vector<std::array<Tensor, 4>> views(Owners);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const unsigned core = physical_core_id(args, 3, rank, interleaved_owner(rank));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = args.tensor(rank).ref();
        v[1] = args.tensor(Owners + rank).ref();
        v[0].manual_dep = v[1].manual_dep = true;
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1]);
        if (normalizing) {
            v[2] = (mask & 1u) ? args.tensor(operand++).ref() : v[0].slice(0, 0, 4096);
            v[3] = (mask & 2u) ? args.tensor(operand++).ref() : v[0].slice(0, 4096, 4224);
            if (x && pre_mix) {
                v[2] = (*x)[rank];
                v[3] = (*pre_mix)[rank];
            }
            v[2].manual_dep = v[3].manual_dep = !x;
            block.add_input(v[2], v[3]);
            block.add_scalar(rank, device, group, args.scalar<uint32_t>(1), mask);
        } else {
            block.add_scalar(rank, device, group);
        }
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Owners);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(normalizing ? Norm : Projection, invocation, launch);
}

inline void deploy_norm(const ChipTaskArgs &args) { deploy_phase(args, true); }
inline void deploy_projection(const ChipTaskArgs &args) { deploy_phase(args, false); }

}  // namespace dsv41::hc_qa
