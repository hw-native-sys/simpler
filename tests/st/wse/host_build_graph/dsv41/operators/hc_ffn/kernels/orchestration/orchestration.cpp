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
#include <array>
#include <stdexcept>
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 22}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto device = rt_wse_device_id();
    const auto control = args.scalar<uint32_t>(0);
    const unsigned stage = control % 3, part = control / 3;
    if (part > 2 || (part && stage != 1) || rt_available_core_count() != 30)
        throw std::invalid_argument("HC_FFN requires thirty Cores and declared communication phases");
    if (stage == 1)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned core = 0; core < 20; ++core)
                members.push_back({device, core, pe});
            rt_define_wse_group(pe, members);
        }
    std::array<CoreTaskArgs, 20> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (stage == 1) launch.group_ids = {0, 1, 2, 3};
    for (unsigned core = 0; core < 20; ++core) {
        blocks[core].add_inout(args.tensor(core).ref(), args.tensor(20).ref());
        blocks[core].add_scalar(4 * core + device % 4, part);
        launch.placement.emplace_back(core, std::vector<uint32_t>{0, 1, 2, 3});
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs task;
    task.launch_spec.set_block_num(20);
    rt_submit_wse_task(stage, task, launch);
}
