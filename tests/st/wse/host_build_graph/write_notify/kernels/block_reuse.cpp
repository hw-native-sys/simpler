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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 5}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(2);
    const uint32_t half[]{512}, zero[]{0};
    const TensorCreateInfo info(half, 1, DataType::UINT8);
    const auto a = rt_wse_tensor(0, info), b = rt_wse_tensor(0, info);
    const auto &src = args.tensor(0).ref(), &out = args.tensor(1).ref();
    const auto x = src.view(half, zero), y = src.view(half, half);
    const auto left = out.view(half, zero), right = out.view(half, half);
    CoreTaskArgs first, read, write, last;
    first.add_input(x);
    first.add_output(a);
    rt_submit_wse_task(0, first, {.placement = {{0}}});
    read.add_input(a);
    read.add_output(left);
    last.add_input(b);
    last.add_output(right);
    const auto mode = args.scalar<uint32_t>(0);
    if (mode == 3) {
        rt_submit_wse_task(0, read, {.placement = {{0}}});
        rt_define_wse_group(0, {{0, 0}, {0, 1}});
        write.add_input(y, y);
        write.add_output(b);
        write.add_scalar(0, 2);
        rt_submit_wse_task(1, write, {.placement = {{0, {0, 1}}}, .group_ids = {0}});
        rt_submit_wse_task(0, last, {.placement = {{0}}});
        return;
    }
    write.add_input(y);
    write.add_output(b);
    if (!mode) {
        // Independent chains can be interleaved until a tight pool forces a retry.
        rt_submit_wse_task(0, read, {.placement = {{0}}});
        rt_submit_wse_task(0, write, {.placement = {{0}}});
    } else {
        // Both accesses belong to one Task. Only the read-first order fits a single slot.
        CoreTaskArgs pair;
        pair.launch_spec.set_block_num(2);
        rt_submit_wse_task(
            0, pair, {.placement = {{0}, {0}}, .block_args = {mode == 1 ? &read : &write, mode == 1 ? &write : &read}}
        );
    }
    rt_submit_wse_task(0, last, {.placement = {{0}}});
}
