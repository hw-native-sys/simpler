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
#include <vector>

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = c1_reuse_fa_layout::CORES * c1_reuse_fa_layout::FIELDS};
}
static void launch(const ChipTaskArgs &args, unsigned child) {
    using namespace c1_reuse_fa_layout;
    const auto device = rt_wse_device_id();
    if (child == 0) {
        std::vector<wse::GroupMember> members;
        for (unsigned core = 0; core < CORES; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
        rt_define_wse_group(0, members);
    }
    std::vector<CoreTaskArgs> blocks(CORES);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (child == 0) launch.group_ids = {0};
    for (unsigned core = 0; core < CORES; ++core) {
        blocks[core].add_inout(args.tensor(core * FIELDS).ref());
        if (child == 1) blocks[core].add_input(args.tensor(core * FIELDS + 1).ref());
        if (child == 0) {
            blocks[core].add_scalar(core);
            const auto &local = args.tensor(core * FIELDS).ref();
            auto *bases = reinterpret_cast<uint64_t *>(
                local.buffer.addr + local.start_offset * get_element_size(local.dtype) + PEER_BASES
            );
            for (unsigned peer = 0; peer < CORES; ++peer) {
                const auto &arena = args.tensor(peer * FIELDS).ref();
                bases[peer] = arena.buffer.addr + arena.start_offset * get_element_size(arena.dtype);
            }
        }
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(CORES);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(child, invocation, launch);
}
extern "C" void gather_orchestration_entry(const ChipTaskArgs &args) { launch(args, 0); }
extern "C" void fetch_orchestration_entry(const ChipTaskArgs &args) { launch(args, 1); }
