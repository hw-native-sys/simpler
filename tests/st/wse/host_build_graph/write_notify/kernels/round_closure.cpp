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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    enum class Case : uint32_t { Closed, Early, Side, Forward, Joined, WrongBlock, ReaderBlock };
    const auto mode = static_cast<Case>(args.scalar<uint32_t>(0));
    rt_wse_bind_sram(4);
    const uint32_t shape[]{512}, zero[]{0};
    auto packet = [&](uint32_t core) {
        return rt_wse_tensor(core, TensorCreateInfo(shape, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    };
    auto push = [&](uint32_t core, const auto &input, const auto &output, TaskId after = TaskId::invalid()) {
        CoreTaskArgs writer;
        writer.add_input(input);
        writer.add_output(output);
        writer.add_scalar(0, 0);
        if (after.is_valid()) writer.set_dependencies(&after, 1);
        rt_submit_wse_task(0, writer, {.placement = {{core}}});
    };
    auto read = [&](const auto &input, const auto &gate, const uint32_t *start) {
        const auto output = args.tensor(2).ref().view(shape, start);
        CoreTaskArgs reader;
        reader.add_input(input);
        reader.add_output(output);
        reader.add_input(gate);
        rt_submit_wse_task(1, reader, {.placement = {{0}}});
    };
    // Only Block 0 participates in the return path from Core 0.
    auto pair = [&](const auto &input, const auto &output) {
        const auto spare = packet(2);
        CoreTaskArgs launch, left, right;
        left.add_input(input);
        left.add_output(mode == Case::WrongBlock ? spare : output);
        left.add_scalar(0, 0);
        right.add_input(args.tensor(1).ref());
        right.add_output(mode == Case::WrongBlock ? output : spare);
        right.add_scalar(0, 0);
        launch.launch_spec.set_block_num(2);
        rt_submit_wse_task(0, launch, {.placement = {{0}, {3}}, .block_args = {&left, &right}});
    };

    auto x = packet(0);
    auto token = packet(2);
    push(2, args.tensor(0).ref(), x);
    if (mode == Case::ReaderBlock) pair(x, token);
    else push(0, x, token);

    TaskId sent = TaskId::invalid();
    if (mode == Case::Forward || mode == Case::Joined) {
        CoreTaskArgs forward;
        forward.add_input(x);
        forward.add_output(args.tensor(3).ref());
        sent = rt_submit_wse_comm_task(forward).task_id();
    }
    // The first publication can race with the reader's last access to X.
    // A trip back to Core 0 forces a later row to run after the reader.
    if (mode != Case::Early) {
        const auto back = packet(0);
        push(2, token, back);
        token = packet(2);
        if (mode == Case::WrongBlock) pair(back, token);
        else push(0, back, token, mode == Case::Joined ? sent : TaskId::invalid());
    }
    if (mode == Case::Side) {
        const auto late = packet(0);
        push(2, token, late);
        read(x, late, shape);
    }
    x = rt_wse_next_round(x);
    push(2, token, x);
    read(x, x, zero);
}
