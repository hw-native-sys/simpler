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

namespace {
using View = simpler::hbg::Tensor;

TaskId move_rows(uint32_t core, const View &source, const View &destination) {
    CoreTaskArgs transfer;
    transfer.add_input(source);
    transfer.add_output(destination);
    return rt_submit_wse_task(1, transfer, {.placement = {{core}}}).task_id();
}

void gemm(uint32_t core, const View &input, const View &output, const TaskId *after = nullptr) {
    CoreTaskArgs compute;
    compute.add_input(input);
    compute.add_output(output);
    if (after) compute.set_dependencies(after, 1);
    rt_submit_wse_task(0, compute, {.placement = {{core}}});
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 10}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(7);
    const uint32_t tile[]{64}, pair[]{128}, zero[]{0};
    auto y = rt_wse_tensor(6, TensorCreateInfo(tile, 1, DataType::FLOAT32));
    auto u = rt_wse_tensor(6, TensorCreateInfo(tile, 1, DataType::FLOAT32));
    auto x = rt_wse_tensor(2, TensorCreateInfo(pair, 1, DataType::FLOAT32));
    auto reverse = rt_wse_tensor(6, TensorCreateInfo(tile, 1, DataType::FLOAT32));
    auto next = rt_wse_tensor(36, TensorCreateInfo(tile, 1, DataType::FLOAT32));
    auto forwarded = rt_wse_tensor(72, TensorCreateInfo(pair, 1, DataType::FLOAT32));
    if (rt_is_fatal()) return;

    move_rows(6, args.tensor(0).ref(), y);
    const auto first = move_rows(6, y, x.view(tile, zero));
    move_rows(2, args.tensor(1).ref(), reverse);
    gemm(6, args.tensor(0).ref(), u);
    move_rows(6, u, args.tensor(3).ref());
    gemm(6, reverse, args.tensor(4).ref());

    // The next tile is control-dependent on the first transfer and does not read X.
    gemm(36, args.tensor(2).ref(), next, &first);
    move_rows(36, next, x.view(tile, tile));
    move_rows(2, x, forwarded);
    gemm(2, x, args.tensor(5).ref());
    gemm(72, forwarded, args.tensor(6).ref());
}
