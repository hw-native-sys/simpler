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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 20 * 4 + 5};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned phase = args.scalar<unsigned>(0), observe = args.scalar<unsigned>(1),
                   masked = args.scalar<unsigned>(2);
    const auto device = rt_wse_device_id();
    const unsigned count = phase == 0 ? 1 : 20;
    CoreTaskArgs blocks[20];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned i = 0; i < count; ++i) {
        blocks[i].add_inout(args.tensor(2 * i).ref());
        blocks[i].add_input(args.tensor(2 * i + 1).ref());
        blocks[i].add_input(args.tensor(40).ref());
        blocks[i].add_inout(args.tensor(41).ref());
        blocks[i].add_scalar(phase, args.scalar<unsigned>(3 + 2 * i), device, observe, masked);
        launch.placement.emplace_back(args.scalar<unsigned>(4 + 2 * i));
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(104, invocation, launch);
}
