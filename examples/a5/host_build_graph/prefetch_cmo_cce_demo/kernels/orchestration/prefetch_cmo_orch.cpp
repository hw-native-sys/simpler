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

#include <cstdint>

#include "orchestration_api.h"

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    OrchestrationConfig config{};
    config.expected_arg_count = 7;
    return config;
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto mode = args.scalar<int64_t>(0);
    const auto posts = args.scalar<int64_t>(1);
    const auto offset = args.scalar<int64_t>(2);
    const auto tiles = args.scalar<int64_t>(3);
    const int blocks = posts > 1 ? 1 : rt_available_aiv_count();
    rt_set_outer_calendar_hash(blocks);
    const uint64_t elements = static_cast<uint64_t>(blocks) * 16384;
    const uint64_t input_elements = args.tensor(0).ref().numel();
    const uint64_t start = static_cast<uint64_t>(offset);
    if (mode < 0 || mode > 3 || posts < 1 || posts > INT32_MAX || tiles < 1 || tiles > 32 || offset < 0 ||
        start > input_elements || elements * tiles > input_elements - start ||
        args.tensor(1).ref().numel() < elements || args.tensor(2).ref().numel() < static_cast<uint64_t>(blocks) * 16) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "invalid CMO prefetch example arguments");
        return;
    }
    CoreTaskArgs task;
    task.add_input(args.tensor(0).ref());
    task.add_inout(args.tensor(1).ref());
    task.add_inout(args.tensor(2).ref());
    task.add_scalar(mode);
    task.add_scalar(posts);
    task.add_scalar(offset);
    task.add_scalar(tiles);
    // The Worker resolves its cluster budget before building this task.
    task.add_scalar(rt_available_cluster_count() * 2);
    task.launch_spec.set_block_num(blocks);
    task.launch_spec.set_require_sync_start(true);
    rt_submit_aiv_task(0, task);
}
