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
#include "../contract.h"
#include <array>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 35}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const uint32_t device = dsv41::logical_device_id(), phase = args.scalar<uint32_t>(0);
    if (phase == 0) {
        std::vector<wse::GroupMember> members;
        for (unsigned owner = 0; owner < 119; ++owner)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({owner / 30, owner % 30, pe});
        dsv41::define_group(0, members);
    }
    if (phase == 2)
        for (uint32_t g = 0; g < 8; ++g) {
            std::vector<wse::GroupMember> members;
            for (uint32_t half = 0; half < 2; ++half)
                for (uint32_t lane = 0; lane < 5; ++lane)
                    for (uint32_t pe = 0; pe < 4; ++pe) {
                        const uint32_t logical = 2 * g + half;
                        members.push_back({c1::device(logical), c1::local_core(logical, lane), pe});
                    }
            dsv41::define_group(g, members);
        }
    std::array<CoreTaskArgs, 30> blocks;
    WseLaunchSpec launch, idle;
    launch.thread_num = idle.thread_num = 4;
    unsigned count = 0;
    for (unsigned core = 0; core < 30; ++core) {
        const unsigned col = core % 6;
        bool active = col == 0 || col == 1 || col == 3 || col == 4;
        unsigned local = col < 2 ? col : col - 1;
        unsigned group = 4 * device + (active ? local : 0), lane = active ? core / 6 : 5;
        if (phase == 0 && 30 * device + core >= 119)
            continue;
        auto &block = blocks[count++];
        block.add_inout(args.tensor(2 + core).ref());
        block.add_input(args.tensor(0).ref());
        block.add_inout(args.tensor(1).ref());
        block.add_scalar(group, lane, args.scalar<uint32_t>(1), args.scalar<uint32_t>(2));
        auto &spec = phase == 2 && !active ? idle : launch;
        spec.placement.emplace_back(core);
        spec.block_args.push_back(&block);
    }
    if (phase == 0)
        launch.group_ids = {0};
    if (phase == 2)
        launch.group_ids = {2 * device, 2 * device + 1};
    if (!launch.placement.empty()) {
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(launch.placement.size());
        rt_submit_wse_task(phase, invocation, launch);
    }
    if (!idle.placement.empty()) {
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(idle.placement.size());
        rt_submit_wse_task(phase, invocation, idle);
    }
}
