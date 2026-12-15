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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    const unsigned count = 20;
    return {.expected_arg_count = 4 * count + 5 + dsv41::CoreListWords};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), phase = args.scalar<unsigned>(1), mode = 1;
    const unsigned count = 20;
    const dsv41::CoreList cores(args, 3);
    const auto device = rt_wse_device_id();
    const bool collective = true;
    if (collective)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned local = 0; local < count; ++local)
                members.push_back({device, cores.core_at(local), pe});
            rt_define_wse_group(pe, members);
        }
    CoreTaskArgs blocks[20];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (collective) launch.group_ids = {0, 1, 2, 3};
    for (unsigned local = 0; local < count; ++local) {
        blocks[local].add_inout(args.tensor(4 * local).ref());
        blocks[local].add_input(args.tensor(4 * count).ref());
        blocks[local].add_inout(args.tensor(4 * local + 1).ref());
        blocks[local].add_inout(args.tensor(4 * count + 1).ref());
        blocks[local].add_input(args.tensor(4 * local + 2).ref());
        blocks[local].add_input(args.tensor(4 * local + 3).ref());
        blocks[local].add_scalar(4 * local + child, phase, device, args.scalar<uint32_t>(2));
        launch.placement.emplace_back(cores.core_at(local));
        launch.block_args.push_back(&blocks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    if (collective) invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(mode, invocation, launch);
}
