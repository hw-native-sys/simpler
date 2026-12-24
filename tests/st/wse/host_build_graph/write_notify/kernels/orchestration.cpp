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
    const uint32_t receiver = args.scalar<uint32_t>(0);
    const uint32_t first[]{2048}, second[]{1024}, full[]{3072}, zero[]{0};
    TensorCreateInfo y_info(first, 1, DataType::UINT8);
    auto z = rt_wse_tensor(36, TensorCreateInfo(second, 1, DataType::UINT8));
    auto x = rt_wse_tensor(receiver, TensorCreateInfo(full, 1, DataType::UINT8));
    CoreTaskArgs a, b, m0, m1, c;
    a.add_input(args.tensor(0).ref());
    a.add_output(y_info);
    auto produced = rt_submit_wse_task(0, a, {.placement = {{0}}});
    if (rt_is_fatal()) return;
    b.add_input(args.tensor(1).ref());
    b.add_output(z);
    rt_submit_wse_task(0, b, {.placement = {{36}}});
    auto left = x.view(first, zero);
    auto right = x.view(second, first);
    m0.add_input(produced.get_ref(0));
    m0.add_output(left);
    rt_submit_wse_comm_task(m0);
    m1.add_input(z);
    m1.add_output(right);
    rt_submit_wse_comm_task(m1, {.rows = 4, .row_bytes = 256, .src_pitch = 256, .dst_pitch = 256});
    c.add_input(x);
    c.add_output(args.tensor(2).ref());
    rt_submit_wse_task(0, c, {.thread_num = 2, .placement = {{receiver, {2, 3}}}});
}
