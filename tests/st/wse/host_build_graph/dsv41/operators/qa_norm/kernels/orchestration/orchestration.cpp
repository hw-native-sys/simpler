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
#include "layout.h"
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 21}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<int64_t>(0);
    CoreTaskArgs blocks[20];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned b = 0; b < 20; ++b) {
        const unsigned rank = 4 * b + child;
        blocks[b].add_inout(args.tensor(b).ref());
        blocks[b].add_scalar(rank);
        launch.placement.emplace_back(b);
        launch.block_args.push_back(&blocks[b]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    rt_submit_wse_task(14, invocation, launch);
}
