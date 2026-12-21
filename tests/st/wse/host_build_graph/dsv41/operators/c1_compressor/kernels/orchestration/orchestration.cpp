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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 34}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto device = rt_wse_device_id();
    for (uint32_t pe = 0; pe < 4; ++pe) {
        std::vector<wse::GroupMember> members;
        for (uint32_t slot = 0; slot < 20; ++slot) {
            const auto word = args.scalar<uint64_t>(6 + slot / 12);
            const auto core = uint32_t((word >> (5 * (slot % 12))) & 31);
            members.push_back({device, core, pe});
        }
        rt_define_wse_group(pe, members);
    }
    CoreTaskArgs blocks[20], invocation;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {0, 1, 2, 3};

    for (uint32_t core = 0; core < 20; ++core) {
        blocks[core].add_inout(args.tensor(core).ref());
        blocks[core].add_input(args.tensor(20).ref());
        blocks[core].add_inout(args.tensor(21).ref());
        blocks[core].add_inout(args.tensor(22).ref());
        const auto physical = uint32_t((args.scalar<uint64_t>(6 + core / 12) >> (5 * (core % 12))) & 31);
        const auto rank = uint32_t((args.scalar<uint64_t>(8 + core / 9) >> (7 * (core % 9))) & 127);
        blocks[core].add_scalar(rank, device);
        blocks[core].add_scalar(args.scalar<uint64_t>(1));
        blocks[core].add_scalar(args.scalar<uint64_t>(2));
        blocks[core].add_scalar(args.scalar<uint64_t>(3));
        blocks[core].add_scalar(args.scalar<uint64_t>(4));
        blocks[core].add_scalar(args.scalar<uint64_t>(5));

        launch.placement.emplace_back(physical);
        launch.block_args.push_back(&blocks[core]);
    }
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(0, invocation, launch);
}
