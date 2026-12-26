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
#include "../../../l0_l39/kernels/orchestration/arguments.h"
#include "bindings.h"
#include "sparse_bindings.h"
#include "../../../../layers/l0_swa/kernels/orchestration/deploy.h"
#include "../../../../layers/l20_c1_full/kernels/orchestration/publish.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::backbone::RootTensors};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    using namespace dsv41::backbone;
    using orchestration::joined;
    static_assert(
        Layers == 3 && RootTensors >= 121 && RootTensors <= wse::ChipArgLimits::kMaxSignatureArgs && DSV41_COMBINE
    );
    if (root.tensor_count() != RootTensors || root.scalar_count()) throw std::invalid_argument("invalid C1 chain root");
    orchestration::Composition graph(resolve_kernel);
    layer = 0;
    const auto full = c1_layer::deploy_indexed(graph, root, c1_layer::publish);

    // K138 fences the cache writers on entry and all candidate/selection replicas on exit.
    auto rescan = [&](orchestration::Composition &, const ChipTaskArgs &, const orchestration::Tasks &) {
        return joined(full.cache, full.selection);
    };
    // K136's closing group barrier publishes both x and pre_mix before the next HC norm.
    layer = 1;
    const auto reindexed = c1_layer::deploy_indexed(graph, root, rescan, full.activations);
    layer = 2;
    paged_layer::deploy(graph, root, reindexed.activations, joined(full.cache, reindexed.selection), false);
}
