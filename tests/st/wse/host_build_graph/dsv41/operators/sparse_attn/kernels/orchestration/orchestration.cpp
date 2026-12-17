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
#include "layout.h"
#include <vector>

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 20 * sparse_attn_layout::FIELDS + dsv41::CoreListWords};
}
static void launch_attention(const ChipTaskArgs &args, unsigned entry) {
    using namespace sparse_attn_layout;
    const auto device = rt_wse_device_id();
    const dsv41::CoreList cores(args, 0);
    for (unsigned group = 0; group < 4; ++group) {
        std::vector<wse::GroupMember> members;
        for (unsigned lane = 0; lane < 5; ++lane)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, cores.core_at(5 * group + lane), pe});
        rt_define_wse_group(group, members);
    }
    std::vector<CoreTaskArgs> blocks(20);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {0, 1, 2, 3};
    for (unsigned group = 0; group < 4; ++group) {
        for (unsigned lane = 0; lane < 5; ++lane) {
            const auto index = 5 * group + lane;
            blocks[index].add_inout(args.tensor(index * FIELDS).ref());
            for (unsigned field = 1; field < FIELDS; ++field)
                blocks[index].add_input(args.tensor(index * FIELDS + field).ref());
            blocks[index].add_scalar(lane, group);
            for (unsigned rank = 0; rank < 5; ++rank) {
                const auto &workspace = args.tensor((5 * group + rank) * FIELDS).ref();
                blocks[index].add_scalar(workspace.buffer.addr + workspace.start_offset);
            }
            launch.placement.emplace_back(cores.core_at(index));
            launch.block_args.push_back(&blocks[index]);
        }
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(entry, invocation, launch);
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) { launch_attention(args, 134); }

extern "C" void standalone_attention(const ChipTaskArgs &args) { launch_attention(args, 1); }
