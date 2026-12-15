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

namespace qa_norm {
inline constexpr unsigned MaxCores = 20;

inline void submit(
    const ChipTaskArgs &args, unsigned tensor_base, int64_t child, unsigned count, bool publish_bf16,
    const dsv41::CoreList &cores
) {
    if (child < 0 || child >= 4 || !count || count > MaxCores) __builtin_trap();
    CoreTaskArgs blocks[MaxCores];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned b = 0; b < count; ++b) {
        const unsigned rank = 4 * b + static_cast<unsigned>(child);
        blocks[b].add_input(args.tensor(tensor_base + 2 * b).ref());
        blocks[b].add_inout(args.tensor(tensor_base + 2 * b + 1).ref());
        blocks[b].add_scalar(rank);
        blocks[b].add_scalar(publish_bf16);
        launch.placement.emplace_back(cores.core_at(b));
        launch.block_args.push_back(&blocks[b]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(14, invocation, launch);
}
}  // namespace qa_norm
