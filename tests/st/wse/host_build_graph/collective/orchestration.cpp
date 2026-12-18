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
    constexpr unsigned cores = 10;
    constexpr unsigned devices = 4;
    const bool across_devices = args.scalar<unsigned>(0) != 0;
    std::vector<wse::GroupMember> members;
    CoreTaskArgs blocks[cores], invocation;
    WseLaunchSpec launch;
    for (unsigned i = 0; i < cores; ++i) {
        const auto core = args.scalar<unsigned>(1 + devices + i);
        for (unsigned child = 0; child < devices; ++child) {
            const auto device = args.scalar<unsigned>(1 + child);
            if (across_devices || device == rt_wse_device_id()) members.push_back({device, core, 0});
        }
        blocks[i].add_inout(args.tensor(i).ref());
        launch.placement.emplace_back(core, std::vector<uint32_t>{0});
        launch.block_args.push_back(&blocks[i]);
    }
    launch.group_ids = {0, 1};
    for (auto id : launch.group_ids)
        rt_define_wse_group(id, members);
    invocation.launch_spec.set_block_num(cores);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(0, invocation, launch);
}
