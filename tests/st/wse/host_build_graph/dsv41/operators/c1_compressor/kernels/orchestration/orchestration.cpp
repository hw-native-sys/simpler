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
#include <memory>
#include <vector>
#include "../../../common/peer_binding.h"
#include "layout.h"
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 63}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto phase = args.scalar<uint32_t>(0);
    std::vector<unsigned> cores;
    for (unsigned core = 0; core < 30; ++core)
        if (args.scalar<uint32_t>(2 + core) < 80) cores.push_back(core);
    auto blocks = std::make_unique<CoreTaskArgs[]>(cores.size());
    CoreTaskArgs invocation;
    WseLaunchSpec launch;
    std::vector<simpler::hbg::Tensor> slots;
    slots.reserve(cores.size());
    for (unsigned index = 0; index < cores.size(); ++index) {
        const auto core = cores[index];
        blocks[index].add_inout(args.tensor(core).ref());
        if (phase == 0) {
            slots.push_back(peer::publication_slot(
                args.tensor(30).ref(), args.scalar<uint32_t>(2 + core), dsv41::compressor_wkv::layout::Extent
            ));
            blocks[index].add_output(slots.back());
        } else {
            blocks[index].add_inout(args.tensor(30).ref());
        }
        blocks[index].add_scalar(args.scalar<uint32_t>(2 + core), phase, args.scalar<uint32_t>(1));
        launch.placement.emplace_back(core, std::vector<uint32_t>{0, 1, 2, 3});
        launch.block_args.push_back(&blocks[index]);
    }
    invocation.launch_spec.set_block_num(cores.size());
    rt_submit_wse_task(phase, invocation, launch);
}
