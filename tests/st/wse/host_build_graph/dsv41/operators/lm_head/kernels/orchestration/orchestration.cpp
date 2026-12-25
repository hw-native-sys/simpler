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
#include "../../../../common/core_map.h"
#include <array>
#include <vector>

#include "../../../../common/core_map.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    constexpr unsigned PerShard = 30, Blocks = 4 * PerShard;
    if (root.tensor_count() != 2 * Blocks || root.scalar_count() != 15)
        throw std::invalid_argument("invalid LM root arguments");
    const auto device = rt_wse_device_id();
    std::vector<CoreTaskArgs> blocks(Blocks);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto frame = root.tensor(2 * rank).ref();
        const auto weight = root.tensor(2 * rank + 1).ref();
        const unsigned width = 16 * (((rank + 1) * (129280 / 16)) / Blocks - (rank * (129280 / 16)) / Blocks);
        const auto source = frame.slice(0, 0, 8 * 5120 * 2);
        const auto partial = frame.slice(0, 8 * 5120 * 2, 8 * 5120 * 2 + 16 * width);
        const auto directory = frame.slice(0, 8 * 5120 * 2 + 16 * width, 8 * 5120 * 2 + 16 * width + 40);
        auto &block = blocks[rank];
        block.add_input(source);
        block.add_inout(partial);
        block.add_input(weight);
        block.add_input(directory);
        block.add_scalar(rank, device);
        const auto core = dsv41::physical_core_id(root, 0, rank, dsv41::interleaved_owner(rank));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    rt_submit_wse_task(2, invocation, launch);
}
