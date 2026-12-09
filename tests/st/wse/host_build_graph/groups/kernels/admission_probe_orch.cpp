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
    const auto device = uint32_t(rt_wse_device_id());
    const bool grouped = (device % 2) == 0;
    WseLaunchSpec launch;
    launch.placement = {{2, {0}}};
    if (grouped) {
        const uint32_t pe = device == args.scalar<uint32_t>(0) ? 1 : 0;
        if (pe && args.scalar<uint32_t>(1)) {
            rt_define_wse_group(0, {{device, 2, pe}, {device, 2, pe}});
        } else {
            rt_define_wse_group(0, {{device, 2, pe}});
        }
        launch.group_ids = {0};
    }
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref());
    task.add_scalar(grouped);
    rt_submit_wse_task(0, task, launch);
}
