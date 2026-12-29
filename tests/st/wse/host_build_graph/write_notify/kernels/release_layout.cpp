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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 3}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(1);
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto a = rt_wse_tensor(0, info);
    const auto b = rt_wse_tensor(0, info);
    const auto c = rt_wse_tensor(0, info);
    const auto d = rt_wse_tensor(0, info);
    const auto packet = rt_wse_tensor(2, info, DepMode::DATA_DRIVEN);
    const auto &source = args.tensor(0).ref();
    CoreTaskArgs ta, td, tc, writer, tb;
    ta.add_input(source);
    ta.add_output(a);
    const auto first = rt_submit_wse_task(0, ta, {.placement = {{0}}}).task_id();
    td.add_input(source);
    td.add_output(d);
    const auto second = rt_submit_wse_task(0, td, {.placement = {{0}}}).task_id();
    tc.add_input(source);
    tc.add_output(c);
    tc.set_dependencies(&first, 1);
    rt_submit_wse_task(0, tc, {.placement = {{0}}});
    writer.add_input(source);
    writer.add_output(packet);
    writer.add_scalar(0, 0);
    writer.set_dependencies(&first, 1);
    rt_submit_wse_task(1, writer, {.placement = {{0}}});
    tb.add_input(packet);
    tb.add_output(b);
    tb.add_scalar(0, 0);
    tb.set_dependencies(&second, 1);
    rt_submit_wse_task(1, tb, {.placement = {{0}}});
}
