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
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto wide = args.scalar<uint32_t>(0);
    const auto local = [&](uint32_t bytes) {
        return rt_wse_tensor(0, wide ? TensorCreateInfo(&bytes, 1, DataType::UINT8) : info).slice(0, 0, 512);
    };
    const auto a = local(2048), b = local(1280), c = local(512), d = local(1536);
    const auto packet = rt_wse_tensor(0, info, wide ? DepMode::AUTO : DepMode::DATA_DRIVEN);
    const auto &source = args.tensor(0).ref();
    CoreTaskArgs ta, td, tc, writer, tb;
    ta.add_input(source);
    ta.add_output(a);
    const auto first = rt_submit_wse_task(0, ta, {.placement = {{0}}}).task_id();
    td.add_input(source);
    td.add_output(d);
    const auto second = rt_submit_wse_task(0, td, {.placement = {{0}}}).task_id();
    if (!wide) {
        tc.add_input(source);
        tc.add_output(c);
        tc.set_dependencies(&first, 1);
        rt_submit_wse_task(0, tc, {.placement = {{0}}});
    }
    writer.add_input(args.tensor(1).ref());
    writer.add_output(packet);
    writer.set_dependencies(&first, 1);
    if (wide) rt_submit_wse_task(0, writer, {.placement = {{2}}});
    else {
        writer.add_scalar(0, 0);
        rt_submit_wse_task(1, writer, {.placement = {{2}}});
    }
    tb.add_input(packet);
    tb.add_output(b);
    if (!wide) tb.set_dependencies(&second, 1);
    rt_submit_wse_task(0, tb, {.placement = {{0}}});
}
