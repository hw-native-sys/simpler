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
#include <vector>
#include "orchestration_api.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(2);
    const uint32_t bytes = 1024;
    const auto order = args.scalar<uint32_t>(0);
    std::vector<simpler::hbg::Tensor> roots(args.scalar<uint32_t>(1));
    const auto &source = args.tensor(0).ref();
    const uint32_t size = source.nbytes();
    for (size_t i = 0; i < roots.size(); ++i) {
        const auto extent = i == (order & 3) ? size : bytes;
        roots[i] = rt_wse_tensor(0, TensorCreateInfo(&extent, 1, DataType::UINT8));
    }
    const auto copy = [](const auto &src, const auto &dst, uint32_t core = 0) {
        CoreTaskArgs op;
        op.add_input(src);
        op.add_output(dst);
        rt_submit_wse_task(0, op, {.placement = {{core}}});
    };
    // Each two-bit field selects the declared root for the next logical buffer.
    const auto at = [&](uint32_t i) -> const auto & {
        return roots.at((order >> (2 * i)) & 3);
    };
    const auto &tmp = at(0);
    copy(source, tmp, size < bytes ? 2 : 0);
    if (roots.size() == 4) {
        for (uint32_t i = 1; i < 4; ++i)
            copy(at(i - 1), at(i));
        copy(at(3), args.tensor(1).ref());
        return;
    }
    const auto half = size / 2;
    for (uint32_t i = 0; i < 2; ++i) {
        const auto slot = at(i + 1).slice(0, 0, half);
        const auto dst = args.tensor(1).ref().slice(0, i * half, (i + 1) * half);
        copy(tmp.slice(0, i * half, (i + 1) * half), slot);
        copy(slot, dst);
    }
}
