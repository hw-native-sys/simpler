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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 5}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(3);
    CoreTaskArgs move, sender, receivers;
    move.add_input(args.tensor(0).ref());
    move.add_output(args.tensor(1).ref());
    const auto done = rt_submit_wse_task(1, move, {.placement = {{6}}}).task_id();

    // Only the sender depends on the copy kernel. The two
    // kernels synchronize their private buffer using its own DMA counter.
    sender.add_input(args.tensor(0).ref());
    sender.add_no_dep(args.tensor(2).ref());
    sender.add_scalar(args.scalar<uint32_t>(0));
    sender.set_dependencies(&done, 1);
    rt_submit_wse_task(0, sender, {.placement = {{6}}});

    receivers.add_input(args.tensor(0).ref());
    receivers.add_no_dep(args.tensor(2).ref());
    receivers.add_scalar(args.scalar<uint32_t>(0));
    WseLaunchSpec launch;
    launch.placement = {{2}};
    launch.thread_num = args.scalar<uint32_t>(1);
    rt_submit_wse_task(0, receivers, launch);
}
