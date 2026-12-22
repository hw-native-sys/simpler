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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 8}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    std::vector<wse::GroupMember> members;
    CoreTaskArgs blocks[8], invocation;
    WseLaunchSpec launch;
    for (unsigned i = 0; i < 8; ++i) {
        auto core = 2 * i + 1;
        members.push_back({core, 0});
        blocks[i].add_inout(args.tensor(i).ref());
        launch.placement.emplace_back(core, std::vector<uint32_t>{0});
        launch.block_args.push_back(&blocks[i]);
    }
    launch.group_ids = {0, 1};
    rt_define_wse_group(0, members);
    members.resize(6);
    rt_define_wse_group(1, members);
    invocation.launch_spec.set_block_num(8);
    rt_submit_wse_task(0, invocation, launch);
}
