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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 4}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(2);
    const uint32_t size[]{512};
    const TensorCreateInfo info(size, 1, DataType::UINT8);
    const auto &src = args.tensor(0).ref();
    const auto &out = args.tensor(1).ref();
    const auto mode = args.scalar<unsigned>(0);
    if (mode == 9 || mode == 10) {
        // Both writers run on Core 2. Only the second mode waits for the reader on Core 0.
        TaskId consumed{};
        for (unsigned i = 0; i < 2; ++i) {
            const auto packet = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
            const auto input = src.slice(0, i * 512, (i + 1) * 512);
            const auto output = out.slice(0, i * 512, (i + 1) * 512);
            CoreTaskArgs send, read;
            send.add_input(input);
            send.add_output(packet);
            send.add_scalar(0, 0);
            if (i && mode == 10) send.set_dependencies(&consumed, 1);
            rt_submit_wse_task(0, send, {.placement = {{2}}});
            read.add_input(packet);
            read.add_output(output);
            consumed = rt_submit_wse_task(1, read, {.placement = {{0}}}).task_id();
        }
        return;
    }
    if (mode == 7 || mode == 8) {
        // Only the left half has a Ready reader. The right half stays live until the writer exits.
        const uint32_t full[]{1024};
        const TensorCreateInfo both(full, 1, DataType::UINT8);
        const auto packet = rt_wse_tensor(0, both, DepMode::DATA_DRIVEN);
        const auto left = packet.slice(0, 0, 512), right = packet.slice(0, 512, 1024);
        CoreTaskArgs publish, read, replace;
        publish.add_input(src);
        publish.add_output(left, right);
        publish.add_scalar(0, 11);
        const auto writer = rt_submit_wse_task(2, publish, {.placement = {{2}}}).task_id();
        read.add_input(left);
        read.add_output(out);
        rt_submit_wse_task(1, read, {.placement = {{0}}});
        const auto tmp = rt_wse_tensor(0, both);
        const auto tail = tmp.slice(0, 512, 1024);
        replace.add_input(out);
        replace.add_output(tail);
        if (mode == 8) replace.set_dependencies(&writer, 1);
        rt_submit_wse_task(1, replace, {.placement = {{0}}});
        return;
    }
    const auto a = rt_wse_tensor(0, info);
    const auto b = rt_wse_tensor(0, info);

    CoreTaskArgs first, next, result;
    first.add_input(src);
    first.add_output(a);
    if (mode) first.add_scalar(0, 0);
    const auto id = rt_submit_wse_task(mode ? 0 : 1, first, {.placement = {{2}}}).task_id();
    if (rt_is_fatal()) return;
    next.set_dependencies(&id, 1);
    next.add_input(src);
    next.add_output(b);
    rt_submit_wse_task(1, next, {.placement = {{2}}});
    result.add_input(b);
    result.add_output(out);
    rt_submit_wse_task(1, result, {.placement = {{0}}});
}
