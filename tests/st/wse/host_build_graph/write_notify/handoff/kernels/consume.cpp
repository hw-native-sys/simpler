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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 3}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(2);
    const uint32_t full[]{3072};
    auto scratch = rt_wse_tensor(72, TensorCreateInfo(full, 1, DataType::UINT8));
    if (rt_is_fatal()) return;
    CoreTaskArgs c, publish;
    c.add_input(args.tensor(0).ref());
    c.add_output(scratch);
    c.add_scalar(args.scalar(0), args.scalar(1));
    rt_submit_wse_task(0, c, {.placement = {{72}}});
    publish.add_input(scratch);
    publish.add_output(args.tensor(1).ref());
    rt_submit_wse_task(1, publish, {.placement = {{72}}});
}
