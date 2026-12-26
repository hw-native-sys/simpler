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
#include "orchestration_api.h"
#include "wse/chip_arg_limits.h"
#include <vector>

namespace {
constexpr unsigned Tokens = 8, Stripes = 15, Lanes = 4;
constexpr unsigned Blocks = Tokens * Stripes;
constexpr unsigned Tensors = Blocks + 2 * Tokens;
constexpr unsigned PlacementWords = (Blocks + 7) / 8;
static_assert(
    Tensors <= wse::ChipArgLimits::kMaxTensorArgs && PlacementWords <= wse::ChipArgLimits::kMaxScalarArgs,
    "Retrieval exceeds the Chip argument budget"
);

// The same ordered byte list supplies physical placement and every lane's logical rank.
unsigned core_at(const ChipTaskArgs &args, unsigned index) {
    return (args.scalar<uint64_t>(index / 8) >> (8 * (index % 8))) & 0xff;
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = Tensors + PlacementWords};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    std::vector<CoreTaskArgs> blocks(Blocks);
    WseLaunchSpec launch;
    launch.thread_num = Lanes;
    for (unsigned token = 0; token < Tokens; ++token) {
        for (unsigned pe = 0; pe < Lanes; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned stripe = 0; stripe < Stripes; ++stripe)
                members.push_back({core_at(args, token * Stripes + stripe), pe});
            const auto id = token * Lanes + pe;
            rt_define_wse_group(id, members);
            launch.group_ids.push_back(id);
        }
        for (unsigned stripe = 0; stripe < Stripes; ++stripe) {
            const auto index = token * Stripes + stripe;
            auto &block = blocks[index];
            block.add_inout(args.tensor(index).ref());
            block.add_input(args.tensor(Blocks + 2 * token).ref());
            block.add_input(args.tensor(Blocks + 2 * token + 1).ref());
            block.add_scalar(token * Lanes);
            launch.placement.emplace_back(core_at(args, index));
            launch.block_args.push_back(&block);
        }
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(138, invocation, launch);
}
