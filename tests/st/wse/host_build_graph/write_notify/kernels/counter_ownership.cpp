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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(4);
    const uint32_t shape[]{1024};
    TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto x = rt_wse_tensor(2, info, DepMode::DATA_DRIVEN);
    const auto y = rt_wse_tensor(3, info, DepMode::DATA_DRIVEN);
    const auto dst = args.scalar<uint32_t>(0);
    const auto z = rt_wse_tensor(dst, info, DepMode::DATA_DRIVEN);
    CoreTaskArgs producer, move;
    producer.add_input(args.tensor(0).ref());
    producer.add_output(x, y);
    producer.add_scalar(0);
    producer.add_scalar(1);
    rt_submit_wse_task(0, producer, {.placement = {{6}}});
    move.add_input(args.tensor(0).ref());
    move.add_output(z);
    rt_submit_wse_task(1, move, {.placement = {{6}}});
    if (rt_is_fatal()) return;
    auto consume = [&](const auto &view, uint32_t out, uint32_t core, uint32_t pe) {
        CoreTaskArgs reader;
        reader.add_input(view);
        reader.add_output(args.tensor(out).ref());
        rt_submit_wse_task(1, reader, {.placement = {{core, {pe}}}});
    };
    consume(x, 1, 2, 0);
    consume(y, 2, 3, 0);
    consume(z, 3, dst, 1);
}
