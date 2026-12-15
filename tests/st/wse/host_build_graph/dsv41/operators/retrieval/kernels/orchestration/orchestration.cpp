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
#include "../../../../common/core_map.h"
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 30 * 6 + 4 + 3};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto device = rt_wse_device_id();
    for (unsigned token = 0; token < 2; ++token)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned stripe = 0; stripe < 15; ++stripe)
                members.push_back({device, dsv41::core_at(args, 0, 15 * token + stripe), pe});
            rt_define_wse_group(4 * token + pe, members);
        }
    std::vector<CoreTaskArgs> blocks(30);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {0, 1, 2, 3, 4, 5, 6, 7};
    for (unsigned token = 0; token < 2; ++token)
        for (unsigned stripe = 0; stripe < 15; ++stripe) {
            const auto i = 15 * token + stripe;
            blocks[i].add_inout(args.tensor(6 * i).ref());
            for (unsigned f = 1; f < 4; ++f)
                blocks[i].add_input(args.tensor(6 * i + f).ref());
            for (unsigned f = 0; f < 4; ++f)
                blocks[i].add_input(args.tensor(30 * 6 + f).ref());
            for (unsigned f = 4; f < 6; ++f)
                blocks[i].add_inout(args.tensor(6 * i + f).ref());
            blocks[i].add_scalar(4 * token);
            launch.placement.emplace_back(dsv41::core_at(args, 0, i));
            launch.block_args.push_back(&blocks[i]);
        }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(138, invocation, launch);
}
