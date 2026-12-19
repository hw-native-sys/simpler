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
#include "layout.h"
#include <array>
#include <vector>

namespace dsv41::qa_norm {
inline constexpr unsigned Kernel = 14, Windows = 30, Scalars = 4 + 2 * CoreListWords;
// Tensors: 30 output windows, one complete QA or 30 physical source views,
// complete gamma. Scalars: child, publish, tokens, distributed, dst/source CoreLists.
inline unsigned tensor_count(bool distributed) { return Windows + (distributed ? Windows : 1) + 1; }

inline void deploy(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), tokens = args.scalar<unsigned>(2);
    const bool distributed = args.scalar<unsigned>(3) != 0;
    if (child >= 4 || !tokens || tokens > 8 || args.scalar_count() != Scalars ||
        args.tensor_count() != tensor_count(distributed))
        __builtin_trap();
    const CoreList cores(args, 4), sources(args, 4 + CoreListWords);
    const unsigned count = (tokens * 10 + 3 - child) / 4;
    std::vector<std::array<Tensor, 3>> views(count);
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned local = 0; local < count; ++local) {
        const unsigned rank = 4 * local + child;
        auto &v = views[local];
        v[0] = args.tensor(Windows + (distributed ? sources.core_at(local) : 0)).ref();
        v[1] = args.tensor(tensor_count(distributed) - 1)
                   .ref()
                   .slice(0, 128 * (rank % 10), 128 * (rank % 10 + 1), 1, true);
        v[2] = args.tensor(cores.core_at(local)).ref();
        for (auto &view : v)
            view.manual_dep = true;
        blocks[local].add_input(v[0], v[1]);
        blocks[local].add_inout(v[2]);
        blocks[local].add_scalar(rank, args.scalar<unsigned>(1), distributed);
        launch.placement.emplace_back(cores.core_at(local));
        launch.block_args.push_back(&blocks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    orchestration::submit(Kernel, invocation, launch);
}
}  // namespace dsv41::qa_norm
