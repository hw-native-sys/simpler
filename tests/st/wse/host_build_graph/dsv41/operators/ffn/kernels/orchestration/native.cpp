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
#include "../incore/layout.h"
#include <vector>
extern "C" OrchestrationConfig ffn_config(const ChipTaskArgs &) { return {.expected_arg_count = 33}; }
extern "C" void ffn_orchestration(const ChipTaskArgs &args) {
    const unsigned control = args.scalar<uint32_t>(1);
    const bool remapped = control % 2;
    const unsigned part = control / 2;
    if (part > 6) throw std::invalid_argument("ffn phase outside source communication sequence");
    const unsigned device = dsv41::logical_device_id();
    std::vector<unsigned> local_groups;
    for (unsigned g = 0; g < 8; ++g) {
        std::vector<wse::GroupMember> members;
        unsigned count = g == 7 ? 120 : ffn::GroupCount[g];
        for (unsigned j = 0; j < count; ++j) {
            unsigned r = g == 7 ? j : ffn::GroupMembers[g][j];
            auto p = ffn::Placement[remapped ? 119 - r : r];
            if (p.device == device)
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({p.device, p.core, pe});
        }
        if (!members.empty()) {
            dsv41::define_group(g, members);
            local_groups.push_back(g);
        }
    }
    std::vector<CoreTaskArgs> blocks(30);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = local_groups;
    unsigned n = 0;
    for (unsigned r = 0; r < 120; ++r) {
        auto p = ffn::Placement[remapped ? 119 - r : r];
        if (p.device != device) continue;
        blocks[n].add_inout(args.tensor(p.core).ref(), args.tensor(30).ref());
        blocks[n].add_scalar(r, args.scalar<uint32_t>(0), unsigned(remapped));
        launch.placement.emplace_back(p.core);
        launch.block_args.push_back(&blocks[n]);
        ++n;
    }
    CoreTaskArgs task;
    task.launch_spec.set_block_num(n);
    rt_submit_wse_task(part, task, launch);
}
