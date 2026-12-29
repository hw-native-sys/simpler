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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(4);
    const auto mode = args.scalar<unsigned>(0);
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto next = rt_wse_tensor(0, info);
    const auto old = rt_wse_tensor(0, info);
    const bool sibling = mode == 1 || mode == 3;
    const auto packet = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
    const auto &source = args.tensor(0).ref();
    const auto &ready = args.tensor(1).ref();
    const auto &other = args.tensor(2).ref();

    CoreTaskArgs init, drain;
    init.add_input(source);
    init.add_output(old);
    rt_submit_wse_task(0, init, {.placement = {{0}}});
    drain.add_input(old, old);
    drain.add_output(ready);
    drain.add_scalar(0, 1);
    const auto drained = rt_submit_wse_task(1, drain, {.placement = {{1}}}).task_id();

    // Two independent Core lifetimes remain after the common prerequisites
    // are removed. Repeated views of old in the extra reader count once.
    if (mode == 5) {
        CoreTaskArgs extra;
        extra.add_input(old, old);
        extra.add_output(other);
        extra.add_scalar(0, 1);
        rt_submit_wse_task(1, extra, {.placement = {{3}}});
    }
    CoreTaskArgs writer;
    writer.add_input(mode == 2 || mode == 5 ? old : ready, ready);
    writer.add_output(packet);
    writer.add_scalar(0, 1);
    writer.set_dependencies(&drained, 1);
    rt_submit_wse_task(1, writer, {.placement = {{1}}});

    // Only the left Block reads packet. The right Block inherits that
    // wait only on a synchronized launch.
    CoreTaskArgs task, left, right;
    left.add_input(packet, packet);
    left.add_output(sibling ? other : next);
    left.add_scalar(0, sibling ? 1 : 2);
    if (mode == 5) {
        rt_submit_wse_task(1, left, {.placement = {{0}}});
    } else {
        right.add_input(mode == 4 ? old : source, source);
        right.add_output(sibling ? next : other);
        right.add_scalar(0, sibling ? 3 : 1);
        task.launch_spec.set_block_num(2);
        if (mode == 3) task.launch_spec.set_require_sync_start(true);
        const uint32_t lhs = sibling ? 3 : 0, rhs = sibling ? 0 : 3;
        rt_submit_wse_task(1, task, {.placement = {{lhs}, {rhs}}, .block_args = {&left, &right}});
    }
    CoreTaskArgs result;
    result.add_input(next);
    result.add_output(args.tensor(3).ref());
    rt_submit_wse_task(0, result, {.placement = {{0}}});
}
