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
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 5}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto mode = args.scalar<uint32_t>(0);
    const auto device = args.scalar<uint32_t>(1);
    std::vector<wse::GroupMember> members;
    const uint32_t members_count = mode == 13 ? 4 : 2;
    for (uint32_t pe = 0; pe < members_count; ++pe)
        members.push_back({2, pe});
    if (mode == 9) members[0].pe_id = 3;
    if (mode == 2) members.push_back(members.front());
    const uint32_t groups = mode == 1 ? 8 : 1;
    if (mode == 3 || mode == 10) {
        // Inject invalid physical endpoints below the Device-local API.
        std::vector<wse::GroupEndpoint> endpoints{{device, 2, 0}, {device, 2, 1}};
        if (mode == 3) endpoints.front().device_id = (device + 1) % 2;
        else endpoints.push_back({3, 2, 0});
        auto *ctx = current_orch_context();
        static_cast<const WseOrchOps *>(ctx->ops)->define_group(ctx, 0, std::move(endpoints));
    } else {
        for (uint32_t g = 0; g < groups; ++g)
            rt_define_wse_group(g, members);
    }
    if (mode == 5) rt_define_wse_group(WSE_GROUP_COUNT, members);
    CoreTaskArgs task;
    task.add_inout(args.tensor(0).ref());
    task.add_output(args.tensor(1).ref());
    task.add_scalar(mode, device, members_count, groups);
    WseLaunchSpec launch;
    launch.placement =
        mode == 13 ? std::vector<WseBlockPlacement>{{2, {0, 1, 2, 3}}} : std::vector<WseBlockPlacement>{{2, {0, 1}}};
    for (uint32_t g = 0; g < groups; ++g)
        launch.group_ids.push_back(g);
    rt_submit_wse_task(0, task, launch);
}
