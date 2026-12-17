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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 4}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto device = rt_wse_device_id();
    for (uint32_t pe = 0; pe < 4; ++pe) {
        std::vector<wse::GroupMember> members;
        for (uint32_t c : {2u, 6u})
            members.push_back({device, c, pe});
        rt_define_wse_group(pe, members);
    }
    CoreTaskArgs blocks[2];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {0, 1, 2, 3};
    for (uint32_t b = 0; b < 2; ++b) {
        blocks[b].add_inout(args.tensor(0).ref());
        blocks[b].add_output(args.tensor(1 + b).ref());
        blocks[b].add_scalar(b, 2);
        launch.placement.emplace_back(b ? 6 : 2);
        launch.block_args.push_back(&blocks[b]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(2);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(0, invocation, launch);
}
