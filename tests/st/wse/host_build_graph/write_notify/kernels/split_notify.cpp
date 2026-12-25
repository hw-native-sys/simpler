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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 8}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(3);
    const uint32_t shape[]{1024}, half[]{512}, zero[]{0};
    const auto x = rt_wse_tensor(2, TensorCreateInfo(shape, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    const auto left = x.view(half, zero), right = x.view(half, half);
    const auto &src = args.tensor(0).ref();
    const auto first = src.view(half, zero), second = src.view(half, half);

    auto produce = [&](const auto &input, const auto &output, uint32_t pe, int32_t before) {
        CoreTaskArgs writer;
        writer.add_input(input);
        writer.add_output(output);
        writer.add_scalar(before);
        writer.add_scalar(args.scalar<int32_t>(2));
        rt_submit_wse_task(0, writer, {.placement = {{6, {pe}}}});
    };
    produce(second, right, 0, 0);
    produce(first, left, 1, args.scalar<int32_t>(0));

    auto consume = [&](const auto &input, uint32_t pe) {
        CoreTaskArgs reader;
        reader.add_input(input);
        reader.add_output(args.tensor(1 + pe).ref());
        reader.add_input(input);  // The same arrival can cover several arguments.
        return rt_submit_wse_task(1, reader, {.placement = {{2, {pe}}}}).task_id();
    };
    const auto slice = consume(right, 0);
    const auto whole = consume(x, 1);

    // The right reader releases the left write. Both writers remain in their
    // kernels until the whole reader finishes.
    CoreTaskArgs start, finish;
    start.add_scalar(args.scalar<int32_t>(1));
    start.set_dependencies(&slice, 1);
    rt_submit_wse_task(2, start, {.placement = {{2, {2}}}});
    finish.add_scalar(args.scalar<int32_t>(3));
    finish.set_dependencies(&whole, 1);
    rt_submit_wse_task(2, finish, {.placement = {{6, {2, 3}}}});
}
