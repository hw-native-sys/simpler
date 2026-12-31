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
    rt_wse_bind_sram(2);
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    const auto packet = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
    CoreTaskArgs writer;
    writer.add_input(args.tensor(0).ref());
    writer.add_output(packet);
    writer.add_scalar(0, args.scalar<int32_t>(1));
    rt_submit_wse_task(1, writer, {.placement = {{2}}});

    simpler::hbg::Tensor chain[4];
    const uint32_t order[][4] = {{0, 1, 2, 3}, {0, 3, 1, 2}};
    for (auto i : order[args.scalar<uint32_t>(0) != 0])
        chain[i] = rt_wse_tensor(0, info);

    const auto copy = [](const auto &src, const auto &dst) {
        CoreTaskArgs task;
        task.add_input(src);
        task.add_output(dst);
        rt_submit_wse_task(0, task, {.placement = {{0}}});
    };
    const auto &[a, b, c, d] = chain;
    const auto &out = args.tensor(1).ref();
    copy(packet, a);
    // Let the remote producer exit only after B has overwritten the consumed packet.
    CoreTaskArgs replace;
    replace.add_input(a, a);
    replace.add_output(b);
    replace.add_scalar(args.scalar<int32_t>(2), 0);
    rt_submit_wse_task(2, replace, {.placement = {{0}}});
    // This extra reader of A has no dependency edge to the writer of C.
    if (out.nbytes() == 1024) copy(a, out.slice(0, 512, 1024));
    copy(b, c);
    copy(c, d);
    copy(d, out.slice(0, 0, 512));
}
