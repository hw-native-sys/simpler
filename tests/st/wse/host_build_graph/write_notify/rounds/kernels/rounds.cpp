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
    enum class Case : uint32_t { LeftFirst, RightFirst, LocalRight, Overlap };
    const auto mode = static_cast<Case>(args.scalar<uint32_t>(0));
    rt_wse_bind_sram(3);
    const bool overlap = mode == Case::Overlap;
    const uint32_t full[]{3072}, guard_size[]{overlap ? 2u : 1u};
    const uint32_t source[]{6145 - guard_size[0]}, target[]{source[0] + 1};
    auto x = rt_wse_tensor(72, TensorCreateInfo(full, 1, DataType::UINT8));
    if (rt_is_fatal()) return;

    // D writes a guard outside both readbacks. Only the later writer in round zero waits on D.
    const auto &result = args.tensor(2).ref();
    auto from = result.view(guard_size, source);
    auto to = result.view(guard_size, target);
    CoreTaskArgs guard;
    guard.add_input(from);
    guard.add_output(to);
    const auto d = rt_submit_wse_task(0, guard, {.placement = {{108}}}).task_id();
    if (overlap) return;

    TaskId first_left;
    for (uint32_t round = 0; round < 2; ++round) {
        const bool reversed = mode == Case::RightFirst || (mode == Case::LocalRight && round == 1);
        TaskId order[]{TaskId::invalid(), d};
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t part = reversed ? 1 - i : i;
            const uint32_t width[]{part ? 1024u : 2048u}, offset[]{round * width[0]}, slice[]{part * 2048};
            auto input = args.tensor(part).ref().view(width, offset);
            auto output = x.view(width, slice);
            CoreTaskArgs write;
            write.add_input(input);
            write.add_output(output);
            if (i) write.set_dependencies(order, round ? 1 : 2);
            const auto core = !part ? 0u : mode == Case::LocalRight ? 72u : 36u;
            const auto id = rt_submit_wse_task(0, write, {.placement = {{core}}}).task_id();
            if (rt_is_fatal()) return;
            if (!i) order[0] = id;
            if (!round && !part) first_left = id;
        }

        // X is overwritten in place. Both next writers must inherit this reader automatically.
        const uint32_t begin[]{round * full[0]};
        auto snapshot = result.view(full, begin);
        CoreTaskArgs reader;
        reader.add_input(x);
        reader.add_output(snapshot);
        // The second snapshot also depends on the first left writer.
        if (round) reader.set_dependencies(&first_left, 1);
        rt_submit_wse_task(0, reader, {.placement = {{72}}});
    }
}
