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
    rt_define_wse_group(0, {{114, 3}, {2, 2}, {114, 2}, {2, 3}});
    CoreTaskArgs producer, readers;
    // Both tasks must reach the same barriers. The source is published and retired by Group 0.
    producer.add_no_dep(args.tensor(0).ref());
    producer.add_no_dep(args.tensor(1).ref());
    producer.add_scalar(args.scalar<uint32_t>(0));
    const auto writer = rt_submit_wse_task(0, producer, {.placement = {{2, {2, 3}}}, .group_ids = {0}}).task_id();

    readers.add_inout(args.tensor(1).ref());
    readers.add_output(args.tensor(2).ref());
    if (args.scalar<uint32_t>(1)) readers.set_dependencies(&writer, 1);
    rt_submit_wse_task(1, readers, {.placement = {{114, {2, 3}}}, .group_ids = {0}});
}
