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
    enum class Case : uint32_t { Whole, Split, Open, Stale, Partial, Missing, Unread, Automatic, Overflow };
    const auto mode = static_cast<Case>(args.scalar<uint32_t>(0));
    rt_wse_bind_sram(2);
    const uint32_t full[]{1024}, half[]{512}, zero[]{0};
    // A logical 2 GiB delivery must fail on the second threshold before SRAM allocation.
    const uint32_t target[]{mode == Case::Overflow ? 1u << 31 : full[0]}, part[]{target[0] / 2};
    auto x = rt_wse_tensor(
        0, TensorCreateInfo(target, 1, DataType::UINT8), mode == Case::Automatic ? DepMode::AUTO : DepMode::DATA_DRIVEN
    );
    TaskId readers[2];
    uint32_t count = 0;
    for (uint32_t r = 0; r < 3; ++r) {
        if (r) {
            const auto next = rt_wse_next_round(mode == Case::Partial ? x.view(half, zero) : x);
            if (rt_is_fatal()) return;
            if (mode != Case::Stale) x = next;
        }
        // Reverse producer order in the middle round.
        for (uint32_t p = 0; p < 2; ++p) {
            const auto side = p ^ (r & 1);
            const uint32_t offset[]{side * part[0]}, start[]{r * 1024 + side * 512};
            const auto src = args.tensor(0).ref().view(half, start);
            const auto dst = x.view(part, offset);
            CoreTaskArgs write;
            write.add_input(src);
            write.add_output(dst);
            write.add_scalar(0, 0);
            if (count && !(mode == Case::Open && p)) write.set_dependencies(readers, count);
            rt_submit_wse_task(0, write, {.placement = {{2}}});
            if (rt_is_fatal() || (r && mode == Case::Missing)) return;
        }
        if (mode == Case::Unread) continue;
        const uint32_t begin[]{r * 1024}, tail[]{3072};
        auto snapshot = [&](const auto &input, const auto &output) {
            CoreTaskArgs reader;
            reader.add_input(input);
            reader.add_output(output);
            return rt_submit_wse_task(1, reader, {.placement = {{0}}}).task_id();
        };
        readers[0] = snapshot(x, args.tensor(1).ref().view(full, begin));
        count = 1;
        if (mode == Case::Split && r == 1)
            readers[count++] = snapshot(x.view(half, zero), args.tensor(1).ref().view(half, tail));
    }
}
