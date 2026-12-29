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
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto a = rt_wse_tensor(6, info);
    const auto c = rt_wse_tensor(6, info);
    const auto packet = rt_wse_tensor(2, info, DepMode::DATA_DRIVEN);
    const auto &source = args.tensor(0).ref();

    // The transfer holds a managed ticket on PE 0 but does not touch A or C.
    CoreTaskArgs move, produce, replace, send, result;
    move.add_input(source);
    move.add_output(args.tensor(1).ref());
    rt_submit_wse_comm_task(move);
    produce.add_input(source);
    produce.add_output(a);
    rt_submit_wse_task(0, produce, {.placement = {{6}}});

    // Only this Block can open the DMA gate. It first needs A's release.
    replace.add_input(source, source);
    replace.add_output(c);
    replace.add_scalar(args.scalar<int32_t>(0), 0);
    rt_submit_wse_task(1, replace, {.placement = {{6}}});
    send.add_input(c);
    send.add_output(packet);
    send.add_scalar(0, 0);
    rt_submit_wse_task(2, send, {.placement = {{6}}});
    result.add_input(packet);
    result.add_output(args.tensor(2).ref());
    rt_submit_wse_task(0, result, {.placement = {{2}}});
}
