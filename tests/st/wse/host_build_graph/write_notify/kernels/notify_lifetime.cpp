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
    const auto mode = args.scalar<unsigned>(0);
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto packet = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
    const auto work = rt_wse_tensor(0, info);
    const auto next = rt_wse_tensor(0, info);
    CoreTaskArgs receive, compute;
    receive.add_input(args.tensor(0).ref());
    receive.add_output(packet);
    receive.add_scalar(0, 0);
    rt_submit_wse_task(1, receive, {.placement = {{2}}});
    compute.add_input(packet);
    compute.add_output(work);
    rt_submit_wse_task(0, compute, {.placement = {{0}}});

    // Two different PEs push the same source. A single send cannot
    // establish that the entire slot is safe to overwrite.
    TaskId ordered[2];
    uint32_t count = 0;
    for (uint32_t i = 0; i < 2; ++i) {
        CoreTaskArgs send;
        send.add_input(work);
        send.add_output(args.tensor(i + 1).ref());
        const auto sent = rt_submit_wse_task(0, send, {.placement = {{0, {i}}}}).task_id();
        if (mode & (1u << i)) ordered[count++] = sent;
    }
    CoreTaskArgs replace, result;
    // Mode 4 keeps work live in the replacement itself.
    replace.add_input(packet, mode == 4 ? work : packet);
    replace.add_output(next);
    replace.add_scalar(0, 2);
    if (count) replace.set_dependencies(ordered, count);
    rt_submit_wse_task(2, replace, {.placement = {{0}}});
    result.add_input(next);
    result.add_output(args.tensor(3).ref());
    rt_submit_wse_task(0, result, {.placement = {{0}}});
}
