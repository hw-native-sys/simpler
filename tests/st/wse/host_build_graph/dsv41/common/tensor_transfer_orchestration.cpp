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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = 3 * args.scalar<unsigned>(0) + 10};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned count = args.scalar<unsigned>(0), phase = args.scalar<unsigned>(1);
    if (!count || count > 80 || phase > 1) __builtin_trap();
    CoreTaskArgs tasks[80];
    for (unsigned i = 0; i < count; ++i) {
        const uint64_t packed = args.scalar<uint64_t>(2 + i / 12);
        const unsigned core = (packed >> (5 * (i % 12))) & 31;
        tasks[i].add_input(args.tensor(3 * i).ref());
        tasks[i].add_inout(args.tensor(3 * i + 1).ref());
        tasks[i].add_inout(args.tensor(3 * i + 2).ref());
        tasks[i].add_scalar(phase);
        WseLaunchSpec launch;
        launch.thread_num = 4;
        launch.placement.emplace_back(core);
        tasks[i].launch_spec.set_block_num(1);
        rt_submit_wse_task(120, tasks[i], launch);
    }
}
