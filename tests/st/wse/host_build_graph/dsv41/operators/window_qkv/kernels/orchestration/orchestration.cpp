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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    const unsigned mode = args.scalar<unsigned>(2);
    const unsigned count = (mode == 18 ? 10u : 16u);
    return {.expected_arg_count = 2 * count + 6};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), phase = args.scalar<unsigned>(1), mode = args.scalar<unsigned>(2);
    const unsigned count = (mode == 18 ? 10u : 16u);
    const auto device = rt_wse_device_id();
    const auto core_offset = args.scalar<unsigned>(3);
    const bool collective = mode == 18;
    if (collective)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned local = 0; local < count; ++local)
                members.push_back({device, core_offset + local, pe});
            rt_define_wse_group(pe, members);
        }
    CoreTaskArgs blocks[20];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (collective) launch.group_ids = {0, 1, 2, 3};
    for (unsigned local = 0; local < count; ++local) {
        blocks[local].add_inout(args.tensor(2 * local).ref());
        blocks[local].add_input(args.tensor(2 * count).ref());
        blocks[local].add_inout(args.tensor(2 * local + 1).ref());
        if (collective) blocks[local].add_inout(args.tensor(2 * count + 1).ref());
        else blocks[local].add_no_dep(args.tensor(2 * count + 1).ref());  // Q never accesses KV transport.

        blocks[local].add_scalar(4 * local + child, phase, device, mode);
        launch.placement.emplace_back(core_offset + local);
        launch.block_args.push_back(&blocks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    if (collective) invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(mode, invocation, launch);
}
