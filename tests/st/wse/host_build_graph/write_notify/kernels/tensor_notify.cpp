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
    rt_wse_bind_sram(4);
    const auto mode = args.scalar<uint32_t>(0);
    const uint32_t shape[]{1024}, half[]{512}, zero[]{0};
    if (mode == 20) {
        CoreTaskArgs copy;
        auto src = args.tensor(0).ref().view(half, zero);
        copy.add_input(src);
        copy.add_output(args.tensor(1).ref());
        rt_submit_wse_task(1, copy, {.placement = {{6}}});
        return;
    }
    TensorCreateInfo info(shape, 1, DataType::UINT8);
    // Create the two roots in the opposite order to their output argument slots.
    const bool direct = mode == 18 || mode == 19;
    const bool driven = mode && !direct;
    const bool mixed = mode == 8 || mode == 12;
    auto y = rt_wse_tensor(2, info, driven && !mixed ? DepMode::DATA_DRIVEN : DepMode::AUTO);
    auto x = driven ? rt_wse_tensor(2, info, DepMode::DATA_DRIVEN) : rt_wse_tensor(2, info);

    CoreTaskArgs writer;
    const auto partial = x.view(half, zero);
    writer.add_input(args.tensor(0).ref());
    writer.add_output(mode == 6 ? partial : x);
    writer.add_output(y);
    writer.add_scalar(args.scalar<int32_t>(1));
    writer.add_scalar(mode);
    WseLaunchSpec launch{.placement = {{6}}};
    if (mode == 11 || mode == 22) launch.placement = {{6, {0, 1}}};
    if (direct) launch.placement = {{6, {3}}};
    const auto sender = rt_submit_wse_task(0, writer, launch).task_id();
    if (rt_is_fatal() || direct) return;
    if (mode == 13 || mode == 14) {
        CoreTaskArgs remote;
        remote.add_input(x);
        remote.add_output(args.tensor(1).ref());
        if (mode == 14) remote.launch_spec.set_block_num(2);
        WseLaunchSpec placement{.placement = {{3}}};
        if (mode == 14) placement.placement.emplace_back(2);
        rt_submit_wse_task(1, remote, placement);
        return;
    }
    if (mode >= 9 && mode != 15 && mode != 16) {
        // Both views have exactly the same reader, including in the
        // failure cases where one writer under- or over-contributes.
        CoreTaskArgs together;
        together.add_input(x, y);
        together.add_output(args.tensor(1).ref());
        together.add_scalar(0, 0);
        rt_submit_wse_task(3, together, {.placement = {{2}}});
        return;
    }
    if (mode == 7) {
        rt_submit_wse_task(0, writer, {.placement = {{6}}});
        return;
    }

    auto consume = [&](const auto &input, uint32_t output, uint32_t pe, bool explicit_wait) {
        CoreTaskArgs args_b;
        args_b.add_input(input);
        auto dst = args.tensor(output).ref().view(input.shapes, zero);
        args_b.add_output(dst);
        if (explicit_wait) args_b.set_dependencies(&sender, 1);
        return rt_submit_wse_task(1, args_b, {.placement = {{2, {pe}}}}).task_id();
    };
    const auto right = x.view(half, half);
    const TaskId readers[]{consume(x, 1, 0, false), consume(right, 2, 1, false)};

    // Release the test gate only after both unmodified copy kernels finish.
    CoreTaskArgs signal;
    signal.add_scalar(args.scalar<int32_t>(2));
    signal.set_dependencies(readers, 2);
    rt_submit_wse_task(2, signal, {.placement = {{2, {2}}}});
    consume(y, 3, 3, !mixed);
}
