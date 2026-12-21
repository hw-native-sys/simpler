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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = 2 * args.tensor_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    std::vector<CoreTaskArgs> blocks(args.tensor_count());
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (int i = 0; i < args.tensor_count(); ++i) {
        blocks[i].add_output(args.tensor(i).ref());
        launch.block_args.push_back(&blocks[i]);
        launch.placement.emplace_back(args.scalar<uint32_t>(i));
    }
    CoreTaskArgs task;
    task.launch_spec.set_block_num(args.tensor_count());
    rt_submit_wse_task(0, task, launch);
}
