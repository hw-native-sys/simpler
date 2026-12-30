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
#include "orchestration_api.h"
#include "vocabulary.h"
namespace dsv41::lm_head {
// ── Business Types ────────────────────

using Shards = std::array<Tensor, vocab::Ranks>;
using Cores = std::array<unsigned, vocab::Ranks>;

// ── Leaf Tasks ────────────────────────

template <bool Standalone = false>
inline void project(const Shards &source, const Shards &weight, const Shards &logits, const Cores &cores) {
    // Each rank reads its own X or completed K255 replica. Rank governs N16 bounds even on remapped cores.
    std::vector<CoreTaskArgs> blocks(vocab::Ranks);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < vocab::Ranks; ++rank) {
        auto &block = blocks[rank];
        block.add_input(source[rank]);
        if constexpr (Standalone) block.add_inout(logits[rank]);
        else block.add_output(logits[rank]);
        block.add_input(weight[rank]);
        block.add_scalar(rank);
        launch.placement.emplace_back(cores[rank]);
        launch.block_args.push_back(&block);
    }

    // K2 publishes all eight rows in BF16 for direct readback or the target sampler.
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(vocab::Ranks);
    rt_submit_wse_task(2, invocation, launch);
    if constexpr (!Standalone) {
        if (rt_is_fatal()) throw std::runtime_error("LM projection submission failed");
    }
}
}  // namespace dsv41::lm_head
