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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 11}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(4);
    enum Mode : unsigned { DISTINCT, SAME_CORE, SYNC_START, SHARED };
    const auto mode = args.scalar<unsigned>(0);
    const bool shared = mode == SHARED, sync = mode == SYNC_START;
    const bool split = mode == SAME_CORE || shared;
    const uint32_t full[]{1024}, half[]{512}, zero[]{0};
    const auto x = rt_wse_tensor(2, TensorCreateInfo(split ? full : half, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    // One Core can read a partial view and its whole root in consecutive Blocks.
    const auto first = x.view(half, zero);
    const auto second =
        split ? x.view(half, half) : rt_wse_tensor(3, TensorCreateInfo(half, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    // Keep both writers and the completion gate on independent Core queues.
    CoreTaskArgs writer, writers[2];
    writer.launch_spec.set_block_num(2);
    for (unsigned i = 0; i < 2; ++i) {
        writers[i].add_input(args.tensor(i).ref());
        writers[i].add_output(i ? second : first);
        writers[i].add_scalar(i && !sync && !shared ? args.scalar<int32_t>(1) : 0);
        writers[i].add_scalar(args.scalar<int32_t>(3));
    }
    rt_submit_wse_task(0, writer, {.placement = {{6, {0}}, {7, {1}}}, .block_args = {writers, writers + 1}});

    CoreTaskArgs reader, readers[2];
    reader.launch_spec.set_block_num(2);
    reader.launch_spec.set_require_sync_start(sync);
    WseLaunchSpec launch;
    launch.placement = {{2, {0}}, {split ? 2u : 3u, {1}}};
    if (shared) {
        reader.add_input(x, x);
        reader.add_output(args.tensor(2).ref());
        reader.add_scalar(0);
        reader.add_scalar(1);
    } else {
        const auto &other = split ? x : second;
        readers[0].add_input(first, first);
        readers[1].add_input(other, other);
        for (unsigned i = 0; i < 2; ++i) {
            readers[i].add_output(args.tensor(2 + i).ref());
            readers[i].add_scalar(!i && !sync ? args.scalar<int32_t>(2) : 0);
            readers[i].add_scalar(0);
            launch.block_args.push_back(readers + i);
        }
    }
    const auto consumed = rt_submit_wse_task(1, reader, launch).task_id();
    CoreTaskArgs finish;
    finish.add_scalar(args.scalar<int32_t>(4));
    finish.set_dependencies(&consumed, 1);
    rt_submit_wse_task(2, finish, {.placement = {{4, {2, 3}}}});
}
