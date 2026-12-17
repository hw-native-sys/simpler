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
#include <array>

namespace {
constexpr unsigned publish_entry = 120;
constexpr unsigned combine_entry = 136;
constexpr unsigned cores_per_device = 30;
constexpr unsigned combine_cores = 20;
constexpr unsigned block_tensors = 3;
constexpr unsigned first_shared = combine_cores * block_tensors;
}  // namespace

extern "C" OrchestrationConfig publish_config(const ChipTaskArgs &) { return {.expected_arg_count = 3}; }

extern "C" void publish_inputs(const ChipTaskArgs &args) {
    CoreTaskArgs task;
    task.add_input(args.tensor(0).ref());
    task.add_inout(args.tensor(1).ref());
    task.add_scalar(rt_wse_device_id(), args.scalar<unsigned>(0));
    task.launch_spec.set_block_num(cores_per_device);

    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned core = 0; core < cores_per_device; ++core)
        launch.placement.emplace_back(core);
    rt_submit_wse_task(publish_entry, task, launch);
}

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = first_shared + 2};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto device = rt_wse_device_id();
    const auto &endpoints = args.tensor(first_shared).ref();
    const auto &transport = args.tensor(first_shared + 1).ref();
    std::array<CoreTaskArgs, combine_cores> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned core = 0; core < combine_cores; ++core) {
        const auto first = core * block_tensors;
        auto &block = blocks[core];
        block.add_inout(args.tensor(first).ref());
        block.add_input(args.tensor(first + 1).ref(), args.tensor(first + 2).ref());
        block.add_input(endpoints, transport);
        block.add_scalar(device);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs task;
    task.launch_spec.set_block_num(combine_cores);
    rt_submit_wse_task(combine_entry, task, launch);
}
