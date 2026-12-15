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
#include "../../../qa_norm/kernels/orchestration/submit.h"
#include "../../../window_qkv/kernels/orchestration/submit.h"

namespace {
constexpr unsigned KvMode = 18;
constexpr unsigned QaTensors = 2 * qa_norm::MaxCores;
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = QaTensors + 2 * window_qkv::KvCores + 2 + 1 + 2 * dsv41::CoreListWords};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0);
    const dsv41::CoreList qa_cores(args, 1);
    const dsv41::CoreList kv_cores(args, 1 + dsv41::CoreListWords);
    if (qa_cores.mask(qa_norm::MaxCores) & kv_cores.mask(window_qkv::KvCores)) __builtin_trap();
    qa_norm::submit(args, 0, child, qa_norm::MaxCores, false, qa_cores);
    window_qkv::submit(args, QaTensors, child, 0, KvMode, kv_cores);
}
