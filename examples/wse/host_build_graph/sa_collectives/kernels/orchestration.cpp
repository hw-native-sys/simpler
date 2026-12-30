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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const WseLaunchSpec launch{.placement = {{0}, {1}, {2}, {3}}};
    CoreTaskArgs setup;
    setup.add_scalar(args.scalar(0));
    setup.launch_spec.set_block_num(4);
    const auto ready = rt_submit_wse_task(0, setup, launch).task_id();

    CoreTaskArgs task;
    task.add_input(args.tensor(0).ref());
    for (unsigned i = 1; i <= 4; ++i)
        task.add_inout(args.tensor(i).ref());
    task.add_output(args.tensor(5).ref());
    task.add_scalar(args.scalar(0));
    task.launch_spec.set_block_num(4);
    task.set_dependencies(&ready, 1);
    rt_submit_wse_task(1, task, launch);
}
