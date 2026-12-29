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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 11}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    if (args.scalar(2) == 4) task.add_output(args.tensor(0).ref());
    else task.add_inout(args.tensor(0).ref());
    task.add_inout(args.tensor(1).ref(), args.tensor(2).ref());
    task.add_scalar(rt_wse_device_id());
    for (unsigned i = 0; i < 8; ++i)
        task.add_scalar(args.scalar(i));
    task.launch_spec.set_block_num(2);
    rt_submit_wse_task(0, task, {.thread_num = 2, .placement = {{2, {0, 1}}, {8, {0, 1}}}});
}
