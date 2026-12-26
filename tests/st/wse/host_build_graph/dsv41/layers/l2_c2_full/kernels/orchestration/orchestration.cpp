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

#include "deploy.h"
#include "wse/chip_arg_limits.h"

namespace {
using namespace dsv41;
constexpr unsigned RootTensors = 4 * 30 + 1;
static_assert(RootTensors <= wse::ChipArgLimits::kMaxTensorArgs);
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = RootTensors};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.tensor_count() != RootTensors || root.scalar_count()) throw std::invalid_argument("invalid C2 layer root");
    orchestration::Composition graph;
    l2_c2_full::deploy(graph, root);
}
