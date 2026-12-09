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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    std::vector<wse::GroupMember> members;
    for (uint32_t core : {2u, 6u})
        for (uint32_t pe : {1u, 3u})
            members.push_back({uint32_t(rt_wse_device_id()), core, pe});
    rt_define_wse_group(0, members);
    CoreTaskArgs blocks[2], invocation;
    WseLaunchSpec launch;
    launch.group_ids = {0};
    for (uint32_t b = 0; b < 2; ++b) {
        blocks[b].add_inout(args.tensor(b).ref());
        blocks[b].add_inout(args.tensor(2).ref());
        blocks[b].add_scalar(
            rt_wse_device_id(), b, args.scalar<uint32_t>(0), args.scalar<uint32_t>(1), args.scalar<uint32_t>(2)
        );
        launch.placement.emplace_back(b ? 6 : 2, std::vector<uint32_t>{1, 3});
        launch.block_args.push_back(&blocks[b]);
    }
    invocation.launch_spec.set_block_num(2);
    rt_submit_wse_task(0, invocation, launch);
}
