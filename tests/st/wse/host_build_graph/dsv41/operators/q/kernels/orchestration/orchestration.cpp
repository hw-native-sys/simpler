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
#include "../../../../common/core_placement.h"
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &a) {
    return {.expected_arg_count = 2 * a.scalar<unsigned>(0) + 3 + dsv41::CoreListWords};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &a) {
    const dsv41::CoreList cores(a, 3);
    const unsigned count = a.scalar<unsigned>(0), stage = a.scalar<unsigned>(1);
    if (!count || count > 30) __builtin_trap();
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned block = 0; block < count; ++block) {
        blocks[block].add_inout(a.tensor(2 * block).ref());
        blocks[block].add_input(a.tensor(2 * block + 1).ref());
        blocks[block].add_scalar(stage);
        launch.placement.emplace_back(cores.core_at(block));
        launch.block_args.push_back(&blocks[block]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(a.scalar<unsigned>(2), invocation, launch);
}
