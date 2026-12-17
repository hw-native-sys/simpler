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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 20 * 5 + 2};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned phase = args.scalar<unsigned>(0);
    const auto device = rt_wse_device_id();
    for (unsigned id = 0; id < 4; ++id) {
        std::vector<wse::GroupMember> members;
        for (unsigned i = 0; i < 20; ++i)
            members.push_back({device, args.scalar<unsigned>(2 + 2 * i), id});
        rt_define_wse_group(id, members);
    }
    CoreTaskArgs blocks[20];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned id = 0; id < 4; ++id)
        launch.group_ids.push_back(id);
    for (unsigned i = 0; i < 20; ++i) {
        blocks[i].add_inout(args.tensor(3 * i).ref());
        blocks[i].add_input(args.tensor(3 * i + 1).ref());
        blocks[i].add_inout(args.tensor(3 * 20).ref());
        blocks[i].add_input(args.tensor(3 * i + 2).ref());
        blocks[i].add_scalar(phase, args.scalar<unsigned>(1 + 2 * i), device);
        launch.placement.emplace_back(args.scalar<unsigned>(2 + 2 * i));
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(phase, invocation, launch);
}
