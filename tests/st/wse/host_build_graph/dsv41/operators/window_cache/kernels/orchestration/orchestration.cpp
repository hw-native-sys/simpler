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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 8 * 4 + 2 + dsv41::CoreListWords};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs blocks[8];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    const unsigned child = args.scalar<unsigned>(0);
    const auto rms_epsilon_bits = args.scalar<uint32_t>(1);
    const dsv41::CoreList cores(args, 2);
    if (child >= 4) __builtin_trap();
    for (unsigned local = 0; local < 8; ++local) {
        for (unsigned input = 0; input < 3; ++input)
            blocks[local].add_input(args.tensor(4 * local + input).ref());
        blocks[local].add_inout(args.tensor(4 * local + 3).ref());
        blocks[local].add_scalar(4 * local + child, rms_epsilon_bits);
        launch.placement.emplace_back(cores.core_at(local));
        launch.block_args.push_back(&blocks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(8);
    rt_submit_wse_task(20, invocation, launch);
}
