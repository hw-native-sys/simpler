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
#include "core_map.h"

constexpr unsigned MaxBatch = 80;

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = 2 * args.scalar<unsigned>(0) + 2 + dsv41::core_words(MaxBatch)};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned count = args.scalar<unsigned>(0), phase = args.scalar<unsigned>(1);
    // count is the number of transfer operations, not the number of physical cores.
    const auto available = rt_available_core_count();
    if (available <= 0 || !count || count > MaxBatch || phase > 1) __builtin_trap();
    CoreTaskArgs tasks[MaxBatch];
    for (unsigned i = 0; i < count; ++i) {
        const unsigned core = dsv41::physical_core_id(args, 2, i, i);
        if (core >= unsigned(available)) __builtin_trap();
        tasks[i].add_input(args.tensor(2 * i).ref());
        tasks[i].add_inout(args.tensor(2 * i + 1).ref());
        tasks[i].add_scalar(phase);
        WseLaunchSpec launch;
        launch.thread_num = 4;
        launch.placement.emplace_back(core);
        tasks[i].launch_spec.set_block_num(1);
        rt_submit_wse_task(120, tasks[i], launch);
    }
}
