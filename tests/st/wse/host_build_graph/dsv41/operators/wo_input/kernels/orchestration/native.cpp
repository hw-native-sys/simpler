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
#include <vector>
extern "C" OrchestrationConfig wo_input_config(const ChipTaskArgs &args) {
    const auto stage = args.scalar<uint32_t>(0) % 3, device = dsv41::logical_device_id();
    const uint32_t count = stage ? 16 : (device == 3 ? 23 : 24);
    return {.expected_arg_count = (stage ? 18u : 26u)};
}
extern "C" void wo_input_orchestration(const ChipTaskArgs &args) {
    const unsigned part = args.scalar<uint32_t>(0) / 3;
    if (part > 1 || (args.scalar<uint32_t>(0) % 3 == 1 && part))
        throw std::invalid_argument("WO_input communication phase");
    const auto stage = args.scalar<uint32_t>(0) % 3, device = dsv41::logical_device_id();
    const uint32_t count = stage ? 16 : (device == 3 ? 23 : 24);
    if (stage == 0)
        for (uint32_t pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (uint32_t r = 0; r < 95; ++r)
                if (r % 4 == device) members.push_back({device, r / 4, pe});
            dsv41::define_group(pe, members);
        }
    if (stage == 2)
        for (uint32_t g = 0; g < 8; ++g) {
            std::vector<wse::GroupMember> members;
            for (uint32_t r = 8 * g; r < 8 * (g + 1); ++r)
                for (uint32_t pe = 0; pe < 4; ++pe)
                    if (r % 4 == device) members.push_back({device, r / 4, pe});
            dsv41::define_group(g, members);
        }
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (stage == 0) launch.group_ids = {0, 1, 2, 3};
    if (stage == 2) launch.group_ids = {0, 1, 2, 3, 4, 5, 6, 7};
    for (uint32_t c = 0; c < count; ++c) {
        blocks[c].add_inout(args.tensor(c).ref(), args.tensor(stage ? 16 : 24).ref());
        blocks[c].add_scalar(4 * c + device, part);
        launch.block_args.push_back(&blocks[c]);
        launch.placement.emplace_back(c);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(stage, invocation, launch);
}
