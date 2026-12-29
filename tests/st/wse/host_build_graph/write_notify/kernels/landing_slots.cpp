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
    const auto a = rt_wse_tensor(0, info);
    const auto b = rt_wse_tensor(0, info);

    // Two pitched writes may interleave in the same root but cannot share
    // a single byte, even when an explicit completion edge orders them.
    const auto &target = mode == 3 ? out : a;
    const WseCommSpec pitch{2, 128, 256, 256};
    CoreTaskArgs first, next, result;
    first.add_input(src);
    first.add_output(target);
    const bool separate = mode == 0 || mode == 4;
    // A remote AUTO output also needs a fixed slot, without a Tensor counter.
    if (mode == 4) first.add_scalar(0, 0);
    const auto id = mode == 4 ? rt_submit_wse_task(0, first, {.placement = {{2}}}).task_id() :
                                rt_submit_wse_comm_task(first, separate ? WseCommSpec{} : pitch).task_id();
    if (rt_is_fatal()) return;
    next.set_dependencies(&id, 1);
    if (separate) {
        next.add_input(src);
        next.add_output(b);
        rt_submit_wse_comm_task(next);
        result.add_input(b);
    } else {
        const uint32_t offset[]{mode == 1 ? 128u : 127u}, extent[]{384};
        const auto input = src.view(extent, offset), output = target.view(extent, offset);
        next.add_input(input);
        next.add_output(output);
        rt_submit_wse_comm_task(next, pitch);
        if (rt_is_fatal()) return;
        result.add_input(a);
    }
    result.add_output(out);
    rt_submit_wse_comm_task(result);
}
