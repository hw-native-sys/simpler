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
#include "../../../../common/indexer_exchange.h"

namespace dsv41::q {
inline constexpr unsigned Fields = 3;

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args,
    const orchestration::Tasks &incoming
) {
    constexpr unsigned MaxBlocks = 120;
    if (!args.scalar_count() && !args.tensor_count()) return incoming;
    const unsigned n = args.scalar<unsigned>(0), stage = args.scalar<unsigned>(1);
    const auto kernel = args.scalar<unsigned>(2);
    if (!n || n > MaxBlocks || args.tensor_count() != n * Fields || args.scalar_count() != 3 + (n + 7) / 8 ||
        (stage != 1 && stage != 2))
        throw std::invalid_argument("invalid Q stage views");
    std::vector<CoreTaskArgs> blocks(n);
    std::vector<std::array<Tensor, Fields>> views(n);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned i = 0; i < n; ++i) {
        auto &v = views[i];
        for (unsigned f = 0; f < Fields; ++f) {
            v[f] = args.tensor(Fields * i + f).ref();
            v[f].manual_dep = true;
        }
        auto &block = blocks[i];
        block.add_inout(v[0]);
        block.add_input(v[1]);
        block.add_input(v[2]);
        block.add_scalar(stage);
        launch.placement.emplace_back(physical_core_id(args, 3, i, 0));
        launch.block_args.push_back(&block);
    }
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(n);
            orchestration::submit(kernel, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::q
