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
    rt_wse_bind_sram(3);
    const uint32_t shape[]{64};
    auto y = rt_wse_tensor(6, TensorCreateInfo(shape, 1, DataType::UINT8));
    auto first = rt_wse_tensor(36, TensorCreateInfo(shape, 1, DataType::UINT8));
    auto next = rt_wse_tensor(6, TensorCreateInfo(shape, 1, DataType::UINT8));
    if (rt_is_fatal()) return;
    const auto fault = args.scalar<uint32_t>(0);
    auto arguments = [&](CoreTaskArgs &task, uint32_t role, const simpler::hbg::Tensor &result) {
        task.add_output(result);
        task.add_scalar(role, fault, args.scalar<uint32_t>(1), args.scalar<uint32_t>(2));
    };

    CoreTaskArgs pending, control, producer, publish, independent;
    pending.add_input(args.tensor(0).ref());
    pending.add_output(args.tensor(1).ref());
    if (fault == 2) {
        // The host observes PE 0's next send. The faulting producer runs independently on Core 36.
        arguments(control, 0, y);
        const auto armed = rt_submit_wse_task(0, control, {.placement = {{6}}}).task_id();
        pending.set_dependencies(&armed, 1);
        rt_submit_wse_task(1, pending, {.placement = {{6}}});
        arguments(producer, 2, first);
        rt_submit_wse_task(0, producer, {.placement = {{36, {0, 3}}}});
        publish.add_input(first);
        publish.add_output(args.tensor(2).ref());
        rt_submit_wse_task(1, publish, {.placement = {{36}}});
        return;
    }
    const auto transfer = rt_submit_wse_task(1, pending, {.placement = {{6}}}).task_id();
    arguments(control, 1, first);
    control.set_dependencies(&transfer, 1);
    rt_submit_wse_task(0, control, {.placement = {{36}}});

    arguments(producer, 2, y);
    const std::vector<uint32_t> participants = fault ? std::vector<uint32_t>{0, 2, 3} : std::vector<uint32_t>{0, 3};
    rt_submit_wse_task(0, producer, {.placement = {{6, participants}}});
    publish.add_input(y);
    publish.add_output(args.tensor(2).ref());
    rt_submit_wse_task(1, publish, {.placement = {{6, {1}}}});
    arguments(independent, 4, next);
    rt_submit_wse_task(0, independent, {.placement = {{6}}});
}
