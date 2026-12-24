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
#include <stdint.h>

#include "orchestration_api.h"

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig
prefetch_async_orchestration_config(const ChipTaskArgs &orch_args) {
    (void)orch_args;
    return OrchestrationConfig{2};
}

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &orch_args) {
    return prefetch_async_orchestration_config(orch_args);
}

__attribute__((visibility("default"))) void prefetch_async_orchestration(const ChipTaskArgs &orch_args) {
    if (orch_args.tensor_count() != 2 || orch_args.scalar_count() != 0) {
        LOG_ERROR("prefetch_async_demo: expected 2 tensor args (in, out) and no scalars");
        return;
    }

    const auto &in = orch_args.tensor(0).ref();
    const auto &out = orch_args.tensor(1).ref();
    constexpr int kBlockElements = 128;
    const auto elements = in.numel();
    if ((elements != kBlockElements && elements != 4 * kBlockElements) || out.numel() != elements ||
        in.dtype != DataType::FLOAT32 || out.dtype != DataType::FLOAT32 || !in.is_contiguous || !out.is_contiguous) {
        LOG_ERROR("prefetch_async_demo: expected contiguous FP32 tensors with 128 or 512 elements");
        return;
    }

    const auto blocks = elements / kBlockElements;
    rt_set_outer_calendar_hash(blocks);
    CoreTaskArgs task_args;
    task_args.add_input(in);
    task_args.add_output(out);
    task_args.launch_spec.set_block_num(static_cast<int16_t>(blocks));
    rt_submit_aiv_task(0, task_args);
}

}  // extern "C"
