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
    rt_wse_bind_sram(6);
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto mode = args.scalar<int32_t>(0);
    const auto packet = rt_wse_tensor(6, info, mode == 3 ? DepMode::AUTO : DepMode::DATA_DRIVEN);
    CoreTaskArgs receive;
    receive.add_input(args.tensor(0).ref(), args.tensor(0).ref());
    receive.add_output(packet);
    receive.add_scalar(0, mode == 1 ? -1 : 1);
    rt_submit_wse_task(0, receive, {.placement = {{2}}});

    const auto first = rt_wse_tensor(6, info);
    TaskId previous_send{};
    for (int i = 0; i < 3; ++i) {
        const auto work = !i ? first : rt_wse_tensor(6, info);
        const auto &input = i ? args.tensor(i).ref() : packet;
        CoreTaskArgs writer, forward;
        writer.add_input(packet, input);
        writer.add_output(work);
        writer.add_scalar(0, 0);
        // In AUTO, order each new writer after the previous reader of its slot.
        if (mode == 3 && i) writer.set_dependencies(&previous_send, 1);
        rt_submit_wse_task(0, writer, {.placement = {{6}}});
        // A delayed first send leaves two live outputs at the second writer.
        if (mode < 0 && !i) continue;
        if (mode < 0 && i == 1) {
            CoreTaskArgs delayed;
            delayed.add_input(first);
            delayed.add_output(args.tensor(3).ref());
            rt_submit_wse_task(1, delayed, {.placement = {{6}}});
        }
        forward.add_input(work);
        forward.add_output(args.tensor(i + 3).ref());
        // Only the second send has an explicit control dependency.
        if (mode == 2 && i == 1) forward.set_dependencies(&previous_send, 1);
        // A later writer on PE 0 can reuse the source after PE 3 returns.
        previous_send = rt_submit_wse_task(1, forward, {.placement = {{6, {i == 1 ? 3u : 0u}}}}).task_id();
    }
    if (mode == -2) {
        // Longer receiver paths prioritize send 3 before writer 2, then send 4 before writer 5.
        for (int i = 0; i < 4; ++i) {
            const auto &dst = args.tensor(i < 3 ? 3 : 4).ref();
            CoreTaskArgs read;
            read.add_input(dst);
            read.add_output(dst);
            rt_submit_wse_task(1, read, {.placement = {{1}}});
        }
    }
}
