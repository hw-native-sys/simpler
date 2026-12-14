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
#include "../../../../common/peer_binding.h"
#include <vector>
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 34}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    namespace L = index_qw_layout;
    const unsigned child = args.scalar<unsigned>(0), phase = args.scalar<unsigned>(1), device = rt_wse_device_id();
    unsigned owners = phase == 65 ? 80 : (phase == 165 ? 72 : 120);
    if (phase == 69 || phase == 169 || phase == 168 || phase == 268) owners = 8;
    const unsigned cores = owners / 4;
    if (phase == 65) {
        for (unsigned pe = 0; pe < 2; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned core = 0; core < cores; ++core)
                members.push_back({device, core, pe});
            rt_define_wse_group(pe, members);
        }
    }
    CoreTaskArgs blocks[30];
    simpler::hbg::Tensor slots[30];
    WseLaunchSpec launch;
    launch.thread_num = phase == 69 || phase == 169 ? 1 : 4;
    if (phase == 65) launch.group_ids = {0, 1};
    for (unsigned core = 0; core < cores; ++core) {
        const unsigned owner = 4 * core + child;
        const unsigned reticle = owner / 30, column = owner % 6;
        const unsigned query = 2 * reticle + column / 3;
        blocks[core].add_inout(args.tensor(core).ref());
        slots[core] = peer::publication_slot(args.tensor(30).ref(), owner, L::ArenaBytes);
        blocks[core].add_inout(slots[core]);
        blocks[core].add_scalar(owner, phase, device, query);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(cores);
    invocation.launch_spec.set_require_sync_start(true);
    const unsigned entry = phase == 69 || phase == 169 ? 69 : (phase == 65 || phase == 165 ? 65 : 68);
    rt_submit_wse_task(entry == 68 && args.scalar<unsigned>(2) ? 168 : entry, invocation, launch);
}
