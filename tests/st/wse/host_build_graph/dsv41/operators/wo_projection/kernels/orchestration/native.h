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
#pragma once
#include "orchestration_api.h"
#include "../incore/layout.h"
#include <stdexcept>
#include <vector>
namespace wo_projection {
inline void launch(const ChipTaskArgs &args, unsigned child, unsigned cores, bool collective) {
    const unsigned ordinal = rt_wse_device_id() % 4;
    if (ordinal >= 4) throw std::invalid_argument("WO reticle ordinal must be in [0,4)");
    if (collective) {
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned core = 0; core < cores; ++core)
                members.push_back({uint32_t(rt_wse_device_id()), core, pe});
            rt_define_wse_group(pe, members);
        }
    }
    CoreTaskArgs blocks[20], invocation;
    WseLaunchSpec launch;
    for (unsigned core = 0; core < cores; ++core) {
        blocks[core].add_inout(args.tensor(core).ref());
        blocks[core].add_inout(args.tensor(cores).ref());
        blocks[core].add_scalar(4 * core + ordinal);
        launch.placement.emplace_back(core, std::vector<uint32_t>{0, 1, 2, 3});
        launch.block_args.push_back(&blocks[core]);
    }
    if (collective) launch.group_ids = {0, 1, 2, 3};
    invocation.launch_spec.set_block_num(cores);
    rt_submit_wse_task(child, invocation, launch);
}
}  // namespace wo_projection
