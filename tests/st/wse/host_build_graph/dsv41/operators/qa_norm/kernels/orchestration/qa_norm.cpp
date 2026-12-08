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
constexpr uint64_t offsets[] = {0, 20480, 20736, 24832, 25856, 26368, 26496, 27264, 27904, 511616, 512000};
constexpr uint64_t extents[] = {20480, 256, 4096, 1024, 512, 16, 768, 528, 483648, 324, 128};
}  // namespace
extern "C" OrchestrationConfig qa_norm_config(const ChipTaskArgs &) { return {.expected_arg_count = 22}; }
extern "C" void qa_norm_orchestration(const ChipTaskArgs &args) {
    const uint32_t device = dsv41::logical_device_id(), control = args.scalar<uint32_t>(0);
    const uint32_t stage = control % 3, part = control / 3;
    if (part > 1 || (stage == 0 && part)) throw std::invalid_argument("QA packet phase invalid");
    if (device >= 4 || stage > 2) throw std::invalid_argument("QA device/stage invalid");
    if (stage != 0)
        for (uint32_t pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (uint32_t core = 0; core < 20; ++core)
                members.push_back({device, core, pe});
            dsv41::define_group(pe, members);
        }
    std::vector<CoreTaskArgs> blocks(20);
    std::vector<simpler::hbg::Tensor> views;
    views.reserve(220);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (stage != 0) launch.group_ids = {0, 1, 2, 3};
    for (uint32_t core = 0; core < 20; ++core) {
        for (uint32_t field = 0; field < 11; ++field) {
            views.push_back(args.tensor(core).ref().slice(0, offsets[field], offsets[field] + extents[field]));
            blocks[core].add_inout(views.back());
        }
        blocks[core].add_inout(args.tensor(20).ref());
        blocks[core].add_scalar(4 * core + device, part);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    rt_submit_wse_task(stage, invocation, launch);
}
