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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 14}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(7);
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto a = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
    const auto b = rt_wse_tensor(1, info, DepMode::DATA_DRIVEN);
    const auto c = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);

    CoreTaskArgs produce, read;
    produce.add_input(args.tensor(0).ref());
    produce.add_output(a);
    produce.add_scalar(0, 0);
    const auto produced = rt_submit_wse_task(0, produce, {.placement = {{2}}}).task_id();
    // Two shared Blocks, each with two views of A, contribute twice in total.
    const uint32_t half[]{256}, zero[]{0};
    const auto part = a.view(half, zero);
    read.add_input(part, a);
    read.add_output(args.tensor(3).ref());
    read.add_scalar(0, 0);
    read.launch_spec.set_block_num(2);
    const auto consumed = rt_submit_wse_task(1, read, {.placement = {{0}, {0}}}).task_id();

    // The first writer publishes B but cannot return until a reader of B runs.
    // Its sibling does not use A and cannot finish until C is written.
    CoreTaskArgs first, writer, sibling;
    writer.add_input(a);
    writer.add_output(b);
    writer.add_scalar(0, args.scalar<int32_t>(0));
    sibling.add_input(args.tensor(2).ref());
    sibling.add_output(args.tensor(4).ref());
    sibling.add_scalar(args.scalar<int32_t>(2), 0);
    first.launch_spec.set_block_num(2);
    const TaskId prior[]{produced, consumed};
    if (args.scalar<int32_t>(4)) first.set_dependencies(prior, 2);
    rt_submit_wse_task(0, first, {.placement = {{0}, {3}}, .block_args = {&writer, &sibling}});

    CoreTaskArgs second, consume, replace;
    consume.add_input(b, b);
    consume.add_output(args.tensor(5).ref());
    consume.add_scalar(args.scalar<int32_t>(1), 0);
    replace.add_input(b, args.tensor(1).ref());
    replace.add_output(c);
    replace.add_scalar(args.scalar<int32_t>(3), 1);
    second.launch_spec.set_block_num(2);
    rt_submit_wse_task(1, second, {.placement = {{1}, {1}}, .block_args = {&consume, &replace}});

    CoreTaskArgs result;
    result.add_input(c);
    result.add_output(args.tensor(6).ref());
    rt_submit_wse_task(2, result, {.placement = {{0}}});
}
