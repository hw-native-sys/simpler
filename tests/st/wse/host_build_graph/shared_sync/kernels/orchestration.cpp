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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 8}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const uint32_t producer = args.scalar<uint32_t>(0), consumer = args.scalar<uint32_t>(1);
    const uint64_t epoch = args.scalar<uint64_t>(2);
    const uint32_t invalid = args.scalar<uint32_t>(3);
    const uint64_t offset = invalid == 4 ? UINT64_MAX - 7 : invalid == 2 ? 1 : 0;
    const uint32_t width = invalid == 5 ? 0 : invalid == 3 ? 3 : 8;
    const auto ready = rt_wse_kernel_sync_address(invalid == 1 ? producer + 4 : producer, offset, width);
    const auto ack = rt_wse_kernel_sync_address(consumer, 0, 8);
    CoreTaskArgs task;
    for (uint32_t t = 0; t < 4; ++t)
        task.add_inout(args.tensor(t).ref());
    const bool produces = rt_wse_device_id() == producer;
    task.add_scalar(ready, ack, epoch, uint32_t(produces));
    WseLaunchSpec launch;
    launch.placement = produces ? std::vector<WseBlockPlacement>{{2, {2}}} : std::vector<WseBlockPlacement>{{6, {3}}};
    rt_submit_wse_task(0, task, launch);
}
