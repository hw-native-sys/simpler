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
#include "layout.h"
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    wse::CollectiveGroup<8> group{};
    for (unsigned r = 0; r < 8; ++r)
        group.members[r] = {args.scalar<uint32_t>(r % 4), 1 + 2 * (r / 4)};
    CoreTaskArgs blocks[2], invocation;
    WseLaunchSpec launch;
    for (unsigned r = 0; r < 8; ++r) {
        const auto [device, core] = group.members[r];
        if (device != rt_wse_device_id()) {
            launch.collective_peers.push_back(group.members[r]);
            continue;
        }
        group.local_rank = r;
        store_tables(rt_wse_local_sram(core).base, group);
        auto &block = blocks[r / 4];
        block.add_inout(args.tensor(r / 4).ref());
        launch.placement.emplace_back(core, std::vector<uint32_t>{0});
        launch.block_args.push_back(&block);
    }
    invocation.launch_spec.set_block_num(2);
    rt_submit_wse_task(0, invocation, launch);
}
