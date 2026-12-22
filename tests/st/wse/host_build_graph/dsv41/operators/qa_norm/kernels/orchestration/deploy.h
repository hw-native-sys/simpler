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
inline constexpr unsigned Kernel = 14, Tensors = 40, Scalars = 3 + CoreListWords;
inline void deploy(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), tokens = args.scalar<unsigned>(2);
    if (child >= 4 || !tokens || tokens > 8 || args.tensor_count() != Tensors || args.scalar_count() != Scalars)
        __builtin_trap();
    const CoreList cores(args, 3);
    const unsigned count = (tokens * 10 + 3 - child) / 4;
    std::vector<std::array<Tensor, 2>> views(count);
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned local = 0; local < count; ++local) {
        const unsigned rank = 4 * local + child;
        auto &v = views[local];
        v[0] = args.tensor(20 + local).ref();
        v[1] = args.tensor(local).ref();
        v[0].manual_dep = v[1].manual_dep = true;
        blocks[local].add_input(v[0]);
        blocks[local].add_inout(v[1]);
        blocks[local].add_scalar(rank, args.scalar<unsigned>(1));
        launch.placement.emplace_back(cores.core_at(local));
        launch.block_args.push_back(&blocks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    orchestration::submit(Kernel, invocation, launch);
}
}  // namespace dsv41::qa_norm
