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
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <array>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::wo_input {
#include "layout.h"
inline constexpr unsigned Scalars = 8 + 4 * CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    if (args.scalar_count() != Scalars) throw std::invalid_argument("WO input ABI");
    const auto child = args.scalar<unsigned>(0), collect = args.scalar<unsigned>(5);
    const unsigned attention_count = args.scalar<unsigned>(6);
    const uint64_t transfers = args.scalar<uint64_t>(7);
    const unsigned remote_rotation = transfers & 0xffffu;
    if (child >= 4 || collect >= 8 || args.scalar<unsigned>(1 + child) != rt_wse_device_id() || transfers >> 16)
        throw std::invalid_argument("invalid WO input Device, Group or transfer plan");
    if (attention_count != 0 && attention_count != 1 && attention_count != 16)
        throw std::invalid_argument("WO input attention requires local heads, a complete source or 16 roots");
    if (args.tensor_count() != static_cast<int>(62 + attention_count)) throw std::invalid_argument("WO input ABI");
    const CoreList local(args, 8 + child * CoreListWords);
    std::vector<wse::GroupEndpoint> members;
    for (unsigned device = 0; device < 4; ++device) {
        for (unsigned core = 0; core < 30; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({args.scalar<unsigned>(1 + device), core, pe});
    }
    orchestration::define_group(collect, members, true);
    std::array<CoreTaskArgs, 30> blocks;
    std::array<std::array<Tensor, 3>, 30> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {collect};
    for (unsigned block = 0; block < 30; ++block) {
        const unsigned core = local.core_at(block);
        auto &v = views[block];
        v[2] = args.tensor(32 + attention_count + core).ref();
        // Source-only Cores have no compute frame or rotation operand.
        v[0] = block < 16 ? args.tensor(block).ref() : v[2];
        v[1] = block < 16 ? args.tensor(16 + block).ref() : views[0][1];
        for (auto &view : v)
            view.manual_dep = true;
        blocks[block].add_inout(v[0]);
        blocks[block].add_input(v[1]);
        blocks[block].add_input(v[2]);
        blocks[block].add_scalar(collect, block < 16 ? ((remote_rotation >> block) & 1) : 2u);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[block]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    orchestration::submit(26, invocation, launch);
}
}  // namespace dsv41::wo_input
