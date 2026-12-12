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
#include "../../../common/peer_binding.h"
#include <memory>

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 23}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), phase = args.scalar<unsigned>(1);
    const unsigned blocks = phase == 0 ? 16 : 20;
    auto storage = std::make_unique<CoreTaskArgs[]>(blocks);
    std::vector<simpler::hbg::Tensor> publications;
    publications.reserve(blocks);
    CoreTaskArgs invocation;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned core = 0; core < blocks; ++core) {
        const unsigned rank = 4 * core + child;
        auto &task = storage[core];
        task.add_inout(args.tensor(core).ref());
        if (phase == 0) {
            publications.push_back(peer::publication_slot(args.tensor(20).ref(), rank, wo_layout::PartialBytes));
            task.add_output(publications.back());
        } else {
            task.add_input(args.tensor(20).ref());
        }
        task.add_scalar(rank, phase);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&task);
    }
    invocation.launch_spec.set_block_num(blocks);
    rt_submit_wse_task(phase == 0 ? 101 : 201, invocation, launch);
}
