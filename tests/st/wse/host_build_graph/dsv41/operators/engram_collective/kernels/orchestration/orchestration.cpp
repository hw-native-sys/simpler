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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 40 + 26};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned phase = args.scalar<unsigned>(0), write_lookup = args.scalar<unsigned>(1);
    const auto device = rt_wse_device_id();
    const unsigned count = phase == 0 ? 1 : 20;
    CoreTaskArgs blocks[20];
    WseLaunchSpec launch;
    launch.thread_num = 4;
    std::vector<wse::GroupMember> members;
    unsigned local = 0;
    for (unsigned rank = 0; rank < 80; ++rank) {
        // Four logical placements per word, in the original shard order.
        const unsigned place = (args.scalar<unsigned>(6 + rank / 4) >> (8 * (rank % 4))) & 255;
        const unsigned owner = args.scalar<unsigned>(2 + place % 4);
        const unsigned core = place / 4;
        members.push_back({owner, core, 0});
        if (owner != device || (phase == 0 && rank >= 4)) continue;
        if (local >= count) __builtin_trap();
        blocks[local].add_inout(args.tensor(2 * local).ref());
        blocks[local].add_input(args.tensor(2 * local + 1).ref());
        blocks[local].add_scalar(phase, rank, write_lookup);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[local++]);
    }
    if (local != count) __builtin_trap();
    CoreTaskArgs invocation;
    if (phase == 1 || phase == 2) {
        rt_define_wse_group(0, members);
        launch.group_ids.push_back(0);
        invocation.launch_spec.set_require_sync_start(true);
    }
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(104, invocation, launch);
}
