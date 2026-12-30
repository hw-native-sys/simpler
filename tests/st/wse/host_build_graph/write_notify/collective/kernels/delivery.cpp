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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 12}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(5);
    const uint32_t slow = args.scalar<uint32_t>(0);
    const uint32_t half[]{512}, full[]{1024}, zero[]{0}, right[]{512};
    auto tensor = [](uint32_t core, const uint32_t *shape) {
        return rt_wse_tensor(core, TensorCreateInfo(shape, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    };
    auto a = tensor(0, half), c = tensor(slow, half);
    auto x = tensor(2, full), y = tensor(3, full);
    const auto &b = args.tensor(1).ref();

    // The second writer can publish only after the first reader acknowledges X.
    CoreTaskArgs first, last;
    first.add_input(args.tensor(0).ref());
    first.add_output(a);
    first.add_scalar(0, 0);
    rt_submit_wse_task(0, first, {.placement = {{6}}});
    last.add_input(args.tensor(2).ref());
    last.add_output(c);
    last.add_scalar(args.scalar<int32_t>(1), 0);
    rt_submit_wse_task(0, last, {.placement = {{7}}});

    WseCommTaskSpec transfer;
    auto left = transfer.output(x);
    auto other = transfer.output(y);
    auto both = transfer.block(1);
    transfer.copy(both, b, x.view(half, right), left);
    transfer.copy(both, b, y.view(half, zero), other);
    transfer.copy(transfer.block(0), a, x.view(half, zero), left);
    transfer.copy(transfer.block(slow), c, y.view(half, right), other);
    auto done = rt_submit_wse_comm_task(transfer).task_id();

    CoreTaskArgs invocation, fast, delayed;
    invocation.launch_spec.set_block_num(2);
    fast.add_input(x, x);
    fast.add_output(args.tensor(3).ref());
    fast.add_scalar(args.scalar<int32_t>(2), 0);
    delayed.add_input(y, y);
    delayed.add_output(args.tensor(4).ref());
    delayed.add_scalar(0, 0);
    rt_submit_wse_task(1, invocation, {.placement = {{2}, {3}}, .block_args = {&fast, &delayed}});

    CoreTaskArgs join;
    join.set_dependencies(&done, 1);
    join.add_scalar(0);
    rt_submit_wse_task(2, join, {.placement = {{8}}});
}
