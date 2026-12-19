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
    std::vector<wse::GroupMember> members;
    uint32_t index = 4;
    for (uint32_t i = 0; i < 4; ++i) {
        const auto device = args.scalar<uint32_t>(i);
        if (device == uint32_t(rt_wse_device_id())) index = i;
        members.push_back({device, 2, 1});
        members.push_back({device, 6, 3});
    }
    rt_define_wse_group(0, members);
    TaskId tails[2];
    for (uint32_t use = 0; use < 2; ++use) {
        for (uint32_t role = 0; role < 2; ++role) {
            CoreTaskArgs task;
            task.add_no_dep(args.tensor(role ? 2 : 0).ref());
            task.add_no_dep(args.tensor(role ? 3 : 1).ref());
            task.add_scalar(role, use, 2 * index + role);
            if (use) task.set_dependencies(&tails[role], 1);
            WseLaunchSpec launch;
            launch.placement = {{role ? 6u : 2u, {role ? 3u : 1u}}};
            launch.group_ids = {0};
            tails[role] = rt_submit_wse_task(0, task, launch).task_id();
        }
    }
}
