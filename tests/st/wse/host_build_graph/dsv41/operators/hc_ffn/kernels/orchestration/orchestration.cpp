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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 23}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace hc_ffn_layout;
    std::vector<CoreTaskArgs> blocks(local_owners);
    std::vector<Tensor> views;
    views.reserve(local_owners * 12);
    WseLaunchSpec launch;
    for (uint32_t core = 0; core < local_owners; ++core) {
        blocks[core].add_inout(args.tensor(local_owners).ref());
        for (uint32_t field = 0; field < offsets.size(); ++field) {
            views.push_back(args.tensor(core).ref().slice(0, offsets[field], offsets[field] + sizes[field]));
            if (field < 7) blocks[core].add_input(views.back());
            else blocks[core].add_inout(views.back());
        }
        blocks[core].add_scalar(
            uint64_t(0), uint64_t(4 * core + args.scalar<uint32_t>(1)), uint64_t(args.scalar<uint32_t>(0))
        );
        launch.block_args.push_back(&blocks[core]);
        launch.placement.emplace_back(core, std::vector<uint32_t>{0, 1, 2, 3});
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(local_owners);
    rt_submit_wse_task(0, invocation, launch);
}
