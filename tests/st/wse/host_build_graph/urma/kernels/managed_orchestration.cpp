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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 13}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(4);
    if (rt_is_fatal()) return;
    CoreTaskArgs task;
    if (args.scalar(1) == 10) task.add_output(args.tensor(0).ref());
    else task.add_input(args.tensor(0).ref());
    task.add_input(args.tensor(1).ref());
    task.add_inout(args.tensor(2).ref(), args.tensor(3).ref());
    task.add_scalar(rt_wse_device_id());
    for (unsigned i = 0; i < 8; ++i)
        task.add_scalar(args.scalar(i));
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.thread_num = 1, .placement = {{2, {0}}}});
}
