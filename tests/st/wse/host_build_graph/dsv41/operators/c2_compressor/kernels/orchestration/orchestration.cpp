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
    return {.expected_arg_count = 32 + dsv41::CoreListWords};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const dsv41::CoreList cores(args, 6);
    const auto device = rt_wse_device_id();
    for (uint32_t pe = 0; pe < 4; ++pe) {
        std::vector<wse::GroupMember> members;
        for (uint32_t block = 0; block < 20; ++block) {
            const auto core = cores.core_at(block);
            members.push_back({device, core, pe});
        }
        rt_define_wse_group(pe, members);
    }
    CoreTaskArgs blocks[20], invocation;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {0, 1, 2, 3};

    for (uint32_t block = 0; block < 20; ++block) {
        blocks[block].add_inout(args.tensor(block).ref());
        blocks[block].add_input(args.tensor(20).ref());
        blocks[block].add_inout(args.tensor(21).ref());
        blocks[block].add_inout(args.tensor(22).ref());
        const auto core = cores.core_at(block);
        const auto rank =
            uint32_t((args.scalar<uint64_t>(6 + dsv41::CoreListWords + block / 9) >> (7 * (block % 9))) & 127);
        blocks[block].add_scalar(rank, device);
        blocks[block].add_scalar(args.scalar<uint64_t>(1));
        blocks[block].add_scalar(args.scalar<uint64_t>(2));
        blocks[block].add_scalar(args.scalar<uint64_t>(3));
        blocks[block].add_scalar(args.scalar<uint64_t>(4));
        blocks[block].add_scalar(args.scalar<uint64_t>(5));

        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[block]);
    }
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(0, invocation, launch);
}
