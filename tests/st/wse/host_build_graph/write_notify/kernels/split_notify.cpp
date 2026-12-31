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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 9}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(4);
    const uint32_t shape[]{1024}, half[]{512}, zero[]{0};
    const auto x = rt_wse_tensor(2, TensorCreateInfo(shape, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    const auto left = x.view(half, zero), right = x.view(half, half);
    // Both writers must stay live until the whole reader finishes. Each needs
    // its own Core and a local DMA source, even though they use different PEs.
    auto produce = [&](const auto &output, uint32_t pe, int32_t before) {
        CoreTaskArgs writer;
        writer.add_input(args.tensor(pe).ref());
        writer.add_output(output);
        writer.add_scalar(before);
        writer.add_scalar(args.scalar<int32_t>(2));
        rt_submit_wse_task(0, writer, {.placement = {{6 + pe, {pe}}}});
    };
    produce(right, 0, 0);
    produce(left, 1, args.scalar<int32_t>(0));

    auto consume = [&](const auto &input, uint32_t pe) {
        CoreTaskArgs reader;
        reader.add_input(input);
        auto dst = args.tensor(2 + pe).ref().view(input.shapes, zero);
        reader.add_output(dst);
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
    rt_submit_wse_task(2, start, {.placement = {{4, {2}}}});
    finish.add_scalar(args.scalar<int32_t>(3));
    finish.set_dependencies(&whole, 1);
    rt_submit_wse_task(2, finish, {.placement = {{4, {2, 3}}}});
}
