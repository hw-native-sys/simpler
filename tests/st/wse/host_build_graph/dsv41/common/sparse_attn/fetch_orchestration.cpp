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
#include "../core_placement.h"
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 20 * 6 + 2 + dsv41::CoreListWords};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const dsv41::CoreList cores(args, 2);
    std::vector<CoreTaskArgs> blocks(20);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned token = 0; token < 2; ++token)
        for (unsigned half = 0; half < 2; ++half)
            for (unsigned lane = 0; lane < 5; ++lane) {
                const auto i = 10 * token + 5 * half + lane;
                for (unsigned field = 0; field < 6; ++field) {
                    if (field >= 2 && field <= 3) blocks[i].add_inout(args.tensor(6 * i + field).ref());
                    else blocks[i].add_input(args.tensor(6 * i + field).ref());
                }
                blocks[i].add_scalar(args.scalar<uint64_t>(0), args.scalar<uint64_t>(1));
                launch.placement.emplace_back(cores.core_at(i));
                launch.block_args.push_back(&blocks[i]);
            }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    rt_submit_wse_task(56, invocation, launch);
}
