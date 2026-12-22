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
#include <algorithm>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const uint32_t left = args.scalar<uint32_t>(0), right = args.scalar<uint32_t>(1);
    const uint32_t other = args.scalar<uint32_t>(2), mode = args.scalar<uint32_t>(3);
    const uint32_t device = rt_wse_device_id();
    const bool grouped = device != other && !(mode == 1 && device == right);
    WseLaunchSpec launch;
    launch.placement = {{2, {2, 3}}};
    if (grouped) {
        std::vector<wse::GroupEndpoint> members{{left, 2, 2}, {left, 2, 3}, {right, 2, 2}, {right, 2, 3}};
        if (mode == 2 && device == right) members.push_back(members.back());
        if (mode == 3) members.back().device_id = other;
        if (mode == 4 && device == right) members.back().pe_id = 1;
        if (mode == 5 && device == right) std::swap(members[0], members[1]);
        // Exercise the multi-Device admission protocol directly on the shared-domain test profile.
        auto *ctx = current_orch_context();
        static_cast<const WseOrchOps *>(ctx->ops)->define_group(ctx, 0, std::move(members));
        launch.group_ids = {0};
    }
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref());
    task.add_inout(args.tensor(1).ref());
    task.add_scalar(grouped);
    rt_submit_wse_task(0, task, launch);
}
