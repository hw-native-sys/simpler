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

#include <cstddef>
#include <cstdint>
#include "device_runner_base.h"
#include "native_run_context.h"
#include "graph_execution.h"
#include "shared_memory.h"
using Context = NativeRunContext<DeviceRunnerBase>;
extern "C" uint64_t prestage_sm(uint64_t address) {
    auto *ctx = reinterpret_cast<Context *>(address);
    if (ctx->magic != Context::kMagic || !ctx->runtime) return 0;
    return reinterpret_cast<uint64_t>(ctx->runtime->dev.gm_sm_ptr_);
}
extern "C" uint64_t prestage_layout(int i) {
    static const uint64_t layout[] = {
        offsetof(SharedMemoryHeader, tasks) + offsetof(SharedMemoryTaskHeader, task_storage),
        sizeof(ChipTaskStorage),
        offsetof(ChipTaskStorage, slot) + offsetof(ChipTaskSlotState, graph_context),
        offsetof(GraphExecution, task_storage),
        offsetof(ChipTaskStorage, payload) + offsetof(TaskPayload, published_block_count),
        offsetof(ChipTaskStorage, payload) + offsetof(TaskPayload, staged_core_mask),
        offsetof(GraphExecution, admitted_tasks),
        offsetof(GraphExecution, prestage_notified),
        offsetof(GraphExecution, task_tensor_pool),
        sizeof(simpler::hbg::Tensor),
        offsetof(ChipTaskStorage, payload) + offsetof(TaskPayload, early_dispatch_state),
        offsetof(simpler::hbg::Tensor, buffer) + offsetof(decltype(simpler::hbg::Tensor::buffer), addr)
    };
    return layout[i];
}
