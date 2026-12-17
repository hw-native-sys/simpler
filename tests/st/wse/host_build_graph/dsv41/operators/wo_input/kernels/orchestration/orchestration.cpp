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
#include "../../../../common/core_placement.h"
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 16 * 2 + 3 + dsv41::CoreListWords};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const dsv41::CoreList cores(args, 2);
    const unsigned phase = args.scalar<unsigned>(0), child = args.scalar<unsigned>(1);
    const auto device = rt_wse_device_id();
    for (unsigned id = 0; id < 8; ++id) {
        std::vector<wse::GroupMember> members;
        for (unsigned i = 0; i < 16; ++i) {
            if (i / 8 != id / 4) continue;
            members.push_back({device, cores.core_at(i), id % 4});
        }
        rt_define_wse_group(id, members);
    }
    CoreTaskArgs blocks[16];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned id = 0; id < 8; ++id)
        launch.group_ids.push_back(id);
    for (unsigned i = 0; i < 16; ++i) {
        blocks[i].add_inout(args.tensor(2 * i).ref());
        blocks[i].add_input(args.tensor(2 * i + 1).ref());
        blocks[i].add_inout(args.tensor(2 * 16).ref());
        blocks[i].add_scalar(phase, (i / 8) * 32 + child * 8 + i % 8, device);
        launch.placement.emplace_back(cores.core_at(i));
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(16);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(phase, invocation, launch);
}
