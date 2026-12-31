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

namespace {
constexpr int Heads = 32, Width = 512, Sources = 64, Receivers = 80;

void deliver(const ChipTaskArgs &args, uint32_t receiver, uint32_t token, int first_head, int output) {
    const uint32_t shape[]{Heads, Width}, row[]{1, Width}, source_offset[]{token, 0};
    // Projection ranks interleave the four Reticles. A dynamic invocation passes only its half.
    const auto first_rank = args.scalar_count() ? (args.scalar<uint32_t>(0) % 3) * Heads : first_head;
    const auto source_core = [first_rank](uint32_t head) {
        const auto rank = first_rank + head;
        return (rank % 4) * 30 + rank / 4;
    };
    // A local memcpy cannot contribute to a remote notification counter.
    auto mode = DepMode::DATA_DRIVEN;
    for (uint32_t head = 0; head < Heads; ++head)
        if (source_core(head) == receiver) mode = DepMode::AUTO;
    auto query = rt_wse_tensor(receiver, TensorCreateInfo(shape, 2, DataType::BFLOAT16), mode);
    if (rt_is_fatal()) return;
    for (uint32_t head = 0; head < Heads; ++head) {
        const uint32_t destination_offset[]{head, 0};
        auto source = args.tensor(first_head + head).ref().view(row, source_offset);
        auto destination = query.view(row, destination_offset);
        CoreTaskArgs copy;
        copy.add_input(source);
        copy.add_output(destination);
        rt_submit_wse_task(1, copy, {.placement = {{source_core(head)}}});
        if (rt_is_fatal()) return;
    }
    CoreTaskArgs consume;
    consume.add_input(query);
    if (args.scalar_count()) consume.add_inout(args.tensor(output).ref());
    else consume.add_output(args.tensor(output).ref());
    rt_submit_wse_task(0, consume, {.thread_num = 4, .placement = {{receiver}}});
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.scalar_count() ? Heads + 2 : Sources + 2 * Receivers};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    // A dynamic owner selects a single destination and a 32-head input slice.
    if (args.scalar_count()) {
        const auto owner = args.scalar<uint32_t>(0);
        const auto column = owner % 6;
        if (owner >= 120 || column == 2 || column == 5) throw std::invalid_argument("K216 expects an active FA owner");
        rt_wse_bind_sram(Heads + 1);
        deliver(args, args.scalar<uint32_t>(1), 2 * (owner / 30) + column / 3, 0, Heads);
        return;
    }

    rt_wse_bind_sram(Sources + Receivers);
    // Each token uses two head columns, with five receivers per column.
    for (int index = 0; index < Receivers; ++index) {
        const auto token = index / 10, half = index / 5 % 2, lane = index % 5;
        const auto receiver = 30 * (token / 2) + 6 * lane + 3 * (token % 2) + half;
        deliver(args, receiver, token, half * Heads, Sources + index);
        if (rt_is_fatal()) return;
    }
}
