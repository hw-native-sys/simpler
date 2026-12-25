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

#include "deploy.h"
#if __has_include("bindings.h")
#include "../../../sparse_attn/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
#else
#include "../../../../common/core_map.h"
#include "orchestration_api.h"
#include <stdexcept>
#include <vector>
#endif

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
#if __has_include("bindings.h")
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
#else
    return {.expected_arg_count = 120 + 16 + 15};
#endif
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
#if __has_include("bindings.h")
    using namespace dsv41;
    const auto scan = native_bindings::scan(root);
    orchestration::Composition graph;
    const auto selected = retrieval::deploy(graph, *scan);
    const auto attention = native_bindings::attention(root);
    if (attention->tensor_count()) {
        sparse_attn::deploy<false>(graph, *attention, selected);
    }
#else
    constexpr unsigned Tokens = 8, Stripes = 15, Lanes = 4;
    constexpr unsigned Blocks = Tokens * Stripes;
    constexpr unsigned Tensors = Blocks + 2 * Tokens;
    if (root.tensor_count() != Tensors || root.scalar_count() != Stripes)
        throw std::invalid_argument("invalid Retrieval tensor or placement arity");
    auto physical_core_at = [&](unsigned index) {
        const unsigned token = index / Stripes, stripe = index % Stripes;
        const unsigned owner = token / 2 * 30 + stripe % 5 * 6 + token % 2 * 3 + stripe / 5;
        return dsv41::physical_core_id(root, 0, index, owner);
    };
    std::vector<CoreTaskArgs> blocks(Blocks);
    WseLaunchSpec launch;
    launch.thread_num = Lanes;
    for (unsigned token = 0; token < Tokens; ++token) {
        for (unsigned pe = 0; pe < Lanes; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned stripe = 0; stripe < Stripes; ++stripe)
                members.push_back({physical_core_at(token * Stripes + stripe), pe});
            const auto id = token * Lanes + pe;
            rt_define_wse_group(id, members);
            launch.group_ids.push_back(id);
        }
        for (unsigned stripe = 0; stripe < Stripes; ++stripe) {
            const auto index = token * Stripes + stripe;
            auto &block = blocks[index];
            block.add_inout(root.tensor(index).ref());
            block.add_input(root.tensor(Blocks + 2 * token).ref());
            block.add_input(root.tensor(Blocks + 2 * token + 1).ref());
            block.add_scalar(token * Lanes);
            launch.placement.emplace_back(physical_core_at(index));
            launch.block_args.push_back(&block);
        }
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(138, invocation, launch);
#endif
}
