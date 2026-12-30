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
    CoreTaskArgs task;
    task.add_input(args.tensor(0).ref());
    Tensor outputs[4];
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t shape[] = {1, 4, 128}, offset[] = {i, 0, 0};
        outputs[i] = args.tensor(1).ref().view(shape, offset, true);
        task.add_output(outputs[i]);
    }
    task.add_output(args.tensor(2).ref());
    task.add_scalar(args.scalar(0));
    rt_submit_wse_task(0, task, {.placement = {{static_cast<uint32_t>(args.scalar(1)), {0, 1, 2, 3}}}});
}
