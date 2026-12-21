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
#include "../../../../operators/c1_compressor/kernels/orchestration/deploy.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 121}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.tensor_count() != 121 || root.scalar_count()) throw std::invalid_argument("invalid indexed layer root");
    orchestration::Composition graph;
    auto publish = [](orchestration::Composition &g, const ChipTaskArgs &args, const orchestration::Tasks &norm) {
        auto c1 = paged_bindings::c1_compress(args);
        const auto compressed = c1_compressor::deploy(g, c1->value, norm);
        if (c1->value.scalar<unsigned>(0) != 0) return compressed;
        auto key = paged_bindings::k_project(args);
        return k::deploy(g, key->value, compressed);
    };
    c1_layer::deploy(graph, root, publish);
}
