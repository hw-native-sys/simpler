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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto mode = args.scalar<uint32_t>(0);
    if (mode == 2) {
        const auto &source = args.tensor(0).ref();
        (void)rt_global_tensor(args.scalar<uint32_t>(1), args.scalar<uint64_t>(2), source.shapes, 1, DataType::INT32);
        return;
    }
    CoreTaskArgs task;
    if (mode == 1) task.add_inout(args.tensor(0).ref());
    else task.add_input(args.tensor(0).ref());
    task.add_inout(args.tensor(1).ref());
    task.add_inout(args.tensor(2).ref());
    task.add_scalar(rt_wse_device_id(), mode);
    rt_submit_wse_task(0, task, {.placement = {{6, {3}}}});
}
