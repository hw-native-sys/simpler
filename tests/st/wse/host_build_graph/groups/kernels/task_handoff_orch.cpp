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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 9}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    std::vector<wse::GroupEndpoint> members;
    uint32_t index = 4;
    for (uint32_t i = 0; i < 4; ++i) {
        const auto device = args.scalar<uint32_t>(i);
        if (device == uint32_t(rt_wse_device_id())) index = i;
        members.push_back({device, 2, 1});
        members.push_back({device, 6, 3});
    }
    auto *ctx = current_orch_context();
    const bool separate = args.scalar<uint32_t>(4);
    const auto *ops = static_cast<const WseOrchOps *>(ctx->ops);
    ops->define_group(ctx, 0, members);
    if (separate) ops->define_group(ctx, 1, members);
    TaskId tails[2];
    for (uint32_t use = 0; use < 2; ++use) {
        const uint32_t group = separate ? use : 0;
        for (uint32_t role = 0; role < 2; ++role) {
            CoreTaskArgs task;
            task.add_no_dep(args.tensor(role ? 2 : 0).ref());
            task.add_no_dep(args.tensor(role ? 3 : 1).ref());
            task.add_scalar(role, use, 2 * index + role, group);
            if (use) task.set_dependencies(separate ? tails : &tails[role], separate ? 2 : 1);
            WseLaunchSpec launch;
            launch.placement = {{role ? 6u : 2u, {role ? 3u : 1u}}};
            launch.group_ids = {group};
            auto id = rt_submit_wse_task(0, task, launch).task_id();
            if (!use) tails[role] = id;
        }
    }
}
