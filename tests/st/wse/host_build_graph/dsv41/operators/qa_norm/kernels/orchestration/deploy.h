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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"
#include "layout.h"
#include <array>
#include <vector>

namespace dsv41::qa_norm {
inline constexpr unsigned Kernel = 14;
inline constexpr struct Deploy {
    template <class Args>
    void operator()(const Args &args) const {
        const unsigned tokens = args.template scalar<unsigned>(1), count = tokens * 10;
        if (!tokens || tokens > 8) throw std::invalid_argument("invalid QA Norm token count");
        const auto scalars = unsigned(args.scalar_count());
        if (args.tensor_count() != 2 * count || (scalars != 2 && scalars != 2 + (count + 7) / 8))
            throw std::invalid_argument("invalid QA Norm tensor or placement arity");
        std::vector<std::array<Tensor, 2>> views(count);
        std::vector<CoreTaskArgs> blocks(count);
        WseLaunchSpec launch;
        launch.thread_num = 4;
        for (unsigned local = 0; local < count; ++local) {
            auto &v = views[local];
            v[0] = args.tensor(count + local).ref();
            v[1] = args.tensor(local).ref();
            v[0].manual_dep = v[1].manual_dep = true;
            blocks[local].add_input(v[0]);
            blocks[local].add_inout(v[1]);
            blocks[local].add_scalar(local, args.template scalar<unsigned>(0));
            launch.placement.emplace_back(physical_core_id(args, 2, local, interleaved_owner(local)));
            launch.block_args.push_back(&blocks[local]);
        }
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(count);
        orchestration::submit(Kernel, invocation, launch);
    }
} deploy{};
}  // namespace dsv41::qa_norm
