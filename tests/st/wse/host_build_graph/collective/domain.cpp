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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    std::vector<wse::GroupEndpoint> members;
    CoreTaskArgs blocks[2], invocation;
    WseLaunchSpec launch;
    for (unsigned r = 0; r < 8; ++r) {
        const auto device = args.scalar<uint32_t>(r % 4);
        const unsigned core = 1 + 2 * (r / 4);
        members.push_back({device, core, 0});
        if (device != rt_wse_device_id()) continue;
        auto &block = blocks[r / 4];
        block.add_inout(args.tensor(r / 4).ref());
        launch.placement.emplace_back(core, std::vector<uint32_t>{0});
        launch.block_args.push_back(&block);
    }
    rt_define_wse_domain_group(0, members);
    members.resize(6);
    rt_define_wse_domain_group(1, members);
    launch.group_ids = {0, 1};
    invocation.launch_spec.set_block_num(2);
    rt_submit_wse_task(0, invocation, launch);
}
