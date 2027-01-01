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
    rt_wse_bind_sram(5);
    if (rt_is_fatal()) return;
    const auto copy = [](unsigned core, const auto &src, const auto &dst) {
        CoreTaskArgs op;
        op.add_input(src);
        op.add_output(dst);
        rt_submit_wse_task(0, op, {.placement = {{core}}});
    };
    const auto &src = args.tensor(0).ref();
    const auto &a = args.tensor(3).ref();
    const auto &dst = args.tensor(4).ref();
    // A and B have different bases and share exactly 1024 bytes. C touches
    // the end of B but has no byte in common with either writer or reader.
    copy(36, args.tensor(1).ref(), dst.slice(0, 9216, 11264));
    copy(0, src, a);
    copy(36, args.tensor(1).ref(), dst.slice(0, 0, 2048));
    copy(36, args.tensor(2).ref(), dst.slice(0, 2048, 3072));

    // Splitting the middle must retain the earlier readers on both tails.
    copy(36, a, dst.slice(0, 3072, 5120));
    copy(0, src.slice(0, 0, 1024), a.slice(0, 512, 1536));
    copy(36, a, dst.slice(0, 5120, 7168));
    copy(0, src.slice(0, 1024, 1536), a.slice(0, 0, 512));
    copy(0, src.slice(0, 1536, 2048), a.slice(0, 1024, 1536));
    copy(0, src.slice(0, 0, 512), a.slice(0, 1536, 2048));
    copy(36, a, dst.slice(0, 7168, 9216));
}
