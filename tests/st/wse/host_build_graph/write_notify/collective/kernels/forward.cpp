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
    rt_wse_bind_sram(3);
    const auto mode = args.scalar<uint32_t>(0);
    const uint32_t full[]{256}, half[]{128}, one[]{1}, zero[]{0};
    auto value = rt_wse_tensor(36, TensorCreateInfo(full, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
    auto left = value.view(half, zero);
    WseCommTaskSpec local;
    local.copy(local.block(36), args.tensor(1).ref(), left, local.output(left));
    rt_submit_wse_comm_task(local);

    WseCommTaskSpec gather;
    const auto output = gather.output(value);
    gather.copy(gather.block(36), left, left, output);
    const auto sender = gather.block(mode == 3 ? 1 : 0);
    // One output counter for all remote contributions, including more
    // endpoints than a compute kernel's argument table can hold.
    for (uint32_t i = 0; i < 128; ++i) {
        if (mode == 1 && i == 64) continue;
        const uint32_t src[]{i}, dst[]{mode == 2 && i == 63 ? 128u : 255 - i};
        WseCommSpec layout;
        if (mode == 5) layout.row_bytes = 2;
        gather.copy(sender, args.tensor(0).ref().view(one, src), value.view(one, dst), mode == 4 ? 1 : output, layout);
    }
    if (mode == 6) {
        // The last remote Move may still be reading byte 127.
        const uint32_t last[]{127};
        auto dst = args.tensor(0).ref().view(one, last);
        gather.copy(sender, args.tensor(0).ref().view(one, zero), dst, gather.output(dst));
    }
    rt_submit_wse_comm_task(gather);

    // A reader of the whole value needs the original delivery only once,
    // even though forwarding the middle leaves two disjoint slices.
    const uint32_t offset[]{64};
    auto middle = value.view(half, offset);
    WseCommTaskSpec relay;
    relay.copy(relay.block(36), middle, middle, relay.output(middle));
    rt_submit_wse_comm_task(relay);

    CoreTaskArgs read;
    read.add_input(value);
    read.add_output(args.tensor(2).ref());
    rt_submit_wse_comm_task(read);
}
