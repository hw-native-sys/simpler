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

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto size = args.scalar<unsigned>(0);
    std::vector<wse::GroupMember> members;
    WseLaunchSpec launch;
    CoreTaskArgs blocks[30], invocation;
    unsigned local = 0;
    for (unsigned rank = 0; rank < size; ++rank) {
        const auto position = (args.scalar<uint32_t>(5 + rank / 4) >> (8 * (rank % 4))) & 255;
        const auto device = args.scalar<uint32_t>(1 + position % 4);
        const auto core = position / 4;
        members.push_back({device, core, 0});
        if (device != rt_wse_device_id()) continue;
        blocks[local].add_inout(args.tensor(local).ref());
        launch.placement.emplace_back(core, std::vector<uint32_t>{0});
        launch.block_args.push_back(&blocks[local++]);
    }
    rt_define_wse_group(0, members);
    launch.group_ids = {0};
    invocation.launch_spec.set_block_num(local);
    if (local > 1) invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(0, invocation, launch);
}
