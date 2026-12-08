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
#include "../../../../common/group_mapping.h"
#include "orchestration_api.h"
#include <vector>
extern "C" OrchestrationConfig bridge_config(const ChipTaskArgs &) { return {.expected_arg_count = 34}; }
extern "C" void bridge_entry(const ChipTaskArgs &args) {
    std::vector<wse::GroupMember> members;
    const unsigned device = dsv41::logical_device_id();
    if (args.scalar<uint32_t>(1) > 1) throw std::invalid_argument("layer bridge publication/consumption phase");
    for (unsigned core = 0; core < 30; ++core)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
    dsv41::define_group(0, members);
    std::vector<CoreTaskArgs> blocks(30);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {0};
    for (unsigned core = 0; core < 30; ++core) {
        blocks[core].add_inout(args.tensor(core).ref(), args.tensor(30).ref());
        blocks[core].add_input(args.tensor(31).ref());
        blocks[core].add_scalar(device, args.scalar<uint32_t>(0), args.scalar<uint32_t>(1));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    rt_submit_wse_task(0, invocation, launch);
}
