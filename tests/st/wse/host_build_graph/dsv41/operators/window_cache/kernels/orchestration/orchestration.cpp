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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 10}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs blocks[8];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    const unsigned child = args.scalar<unsigned>(0), core_offset = args.scalar<unsigned>(1);
    for (unsigned local = 0; local < 8; ++local) {
        blocks[local].add_inout(args.tensor(local).ref());
        blocks[local].add_scalar(4 * local + child);
        launch.placement.emplace_back(core_offset + local);
        launch.block_args.push_back(&blocks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(8);
    rt_submit_wse_task(20, invocation, launch);
}
