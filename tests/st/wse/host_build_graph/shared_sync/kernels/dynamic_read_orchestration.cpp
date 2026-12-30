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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + 1};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto flags = args.scalar<unsigned>(0);
    const bool split = flags & 1;
    if (flags > 3 || args.tensor_count() != (split ? 10 : 6))
        throw std::invalid_argument("invalid dynamic source count");
    const auto &selector = args.tensor(0).ref();
    const auto &output = args.tensor(1).ref();
    if (selector.dtype != DataType::UINT32 || selector.nbytes() != ((flags & 2) ? 12u : 4u) ||
        output.dtype != DataType::UINT8 || output.nbytes() != (split ? 68u : 512u))
        throw std::invalid_argument("invalid dynamic selector or output");
    CoreTaskArgs task;
    task.add_input(selector);
    task.add_inout(output);
    for (int i = 2; i < args.tensor_count(); ++i) {
        const auto &view = args.tensor(i).ref();
        if (view.dtype != DataType::UINT8 || !view.is_contiguous ||
            view.nbytes() != (split ? (i % 2 ? 4u : 64u) : 512u))
            throw std::invalid_argument("invalid dynamic source span");
        task.add_input(view);
    }
    task.add_scalar(flags);
    rt_submit_wse_task(0, task, {.placement = {{6, {0}}}});
}
