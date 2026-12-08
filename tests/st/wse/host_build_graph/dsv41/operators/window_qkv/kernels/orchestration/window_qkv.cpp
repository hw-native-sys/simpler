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
namespace {
void launch(const ChipTaskArgs &args, bool query) {
    const uint32_t count = query ? 16 : 10;
    const uint32_t phase = query ? 0 : args.scalar<uint32_t>(0);
    if (phase > 2) throw std::invalid_argument("invalid window KV communication phase");
    const auto device = dsv41::logical_device_id();
    if (!query)
        for (uint32_t pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (uint32_t core = 0; core < count; ++core)
                members.push_back({device, core, pe});
            dsv41::define_group(pe, members);
        }
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec spec;
    spec.thread_num = 4;
    if (!query) spec.group_ids = {0, 1, 2, 3};
    for (uint32_t core = 0; core < count; ++core) {
        blocks[core].add_inout(args.tensor(core).ref());
        if (!query) blocks[core].add_inout(args.tensor(count).ref());
        blocks[core].add_scalar(4 * core + device);
        spec.placement.emplace_back(core);
        spec.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(query ? 17 : 18 + phase, invocation, spec);
}
}  // namespace
extern "C" OrchestrationConfig project_window_q_config(const ChipTaskArgs &) { return {.expected_arg_count = 16}; }
extern "C" OrchestrationConfig project_window_kv_config(const ChipTaskArgs &) { return {.expected_arg_count = 12}; }
extern "C" void project_window_q(const ChipTaskArgs &args) { launch(args, true); }
extern "C" void project_window_kv(const ChipTaskArgs &args) { launch(args, false); }
