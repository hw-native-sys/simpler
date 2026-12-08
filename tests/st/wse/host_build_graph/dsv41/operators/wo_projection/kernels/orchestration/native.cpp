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
extern "C" OrchestrationConfig wo_config(const ChipTaskArgs &args) {
    const auto code = args.scalar<uint32_t>(0), stage = code % 4, phase = code / 4;
    if (phase > 3 || (stage != 2 && phase)) throw std::invalid_argument("invalid WO native stage/communication phase");
    return {.expected_arg_count = static_cast<uint32_t>((stage == 3 ? 20 : 16) + 2)};
}
extern "C" void wo_orchestration(const ChipTaskArgs &args) {
    const auto code = args.scalar<uint32_t>(0), stage = code % 4, phase = code / 4;
    const auto device = dsv41::logical_device_id();
    const uint32_t total = stage == 3 ? 80 : 64, local = total / 4;
    if (stage >= 2) {
        for (uint32_t pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (uint32_t core = 0; core < local; ++core)
                members.push_back({device, core, pe});
            dsv41::define_group(pe, members);
        }
    }
    std::vector<CoreTaskArgs> blocks(local);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (stage >= 2) launch.group_ids = {0, 1, 2, 3};
    for (uint32_t c = 0; c < local; ++c) {
        blocks[c].add_inout(args.tensor(c).ref(), args.tensor(local).ref());
        blocks[c].add_scalar(4 * c + device, phase);
        launch.placement.emplace_back(c);
        launch.block_args.push_back(&blocks[c]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(local);
    rt_submit_wse_task(stage, invocation, launch);
}
