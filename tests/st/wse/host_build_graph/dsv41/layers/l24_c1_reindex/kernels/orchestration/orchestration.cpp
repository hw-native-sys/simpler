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
#include "../../../l20_c1_full/kernels/orchestration/deploy.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 121}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.tensor_count() != 121 || root.scalar_count()) throw std::invalid_argument("invalid indexed layer root");
    orchestration::Composition graph;
    // The predecessor has already published every cache replica under its retained lease.
    auto publish = [](orchestration::Composition &, const ChipTaskArgs &, const orchestration::Tasks &) {
        return orchestration::Tasks{};
    };
    c1_layer::deploy(graph, root, publish);
}
