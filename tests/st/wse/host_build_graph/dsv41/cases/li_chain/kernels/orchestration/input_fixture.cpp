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
#include <vector>

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 21}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    constexpr unsigned count = 20;
    const unsigned child = args.scalar<unsigned>(0);
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned core = 0; core < count; ++core) {
        blocks[core].add_inout(args.tensor(core).ref());
        blocks[core].add_scalar(4 * core + child);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(15, invocation, launch);
}
