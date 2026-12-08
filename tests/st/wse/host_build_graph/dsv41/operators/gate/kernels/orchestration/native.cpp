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
extern "C" OrchestrationConfig gate_config(const ChipTaskArgs &) { return {.expected_arg_count = 32}; }
extern "C" void gate_entry(const ChipTaskArgs &args) {
    unsigned device = dsv41::logical_device_id(), control = args.scalar<uint32_t>(0);
    const unsigned stage = control % 8, part = control / 8;
    const unsigned phases = stage == 1 ? 3 : stage == 3 || stage == 6 ? 2 : 1;
    if (part >= phases) throw std::invalid_argument("gate communication phase");
    if (stage > 7) throw std::invalid_argument("gate stage");
    unsigned count = stage < 2 ? 80 : stage == 2 ? 8 : stage == 3 ? 91 : 120;
    unsigned threads = stage == 2 || stage == 4 ? 1 : 4;
    bool grouped = stage == 1 || stage == 3 || stage == 6;
    if (grouped)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned r = 0; r < count; ++r)
                if (gate::Placement[r].device == device) members.push_back({device, gate::Placement[r].core, pe});
            dsv41::define_group(pe, members);
        }
    std::vector<CoreTaskArgs> blocks(30);
    WseLaunchSpec launch;
    launch.thread_num = threads;
    if (grouped) launch.group_ids = {0, 1, 2, 3};
    unsigned n = 0;
    for (unsigned r = 0; r < count; ++r) {
        auto p = gate::Placement[r];
        if (p.device != device) continue;
        blocks[n].add_inout(args.tensor(p.core).ref(), args.tensor(30).ref());
        blocks[n].add_scalar(r, part);
        launch.placement.emplace_back(p.core);
        launch.block_args.push_back(&blocks[n]);
        ++n;
    }
    CoreTaskArgs task;
    task.launch_spec.set_block_num(n);
    rt_submit_wse_task(stage, task, launch);
}
