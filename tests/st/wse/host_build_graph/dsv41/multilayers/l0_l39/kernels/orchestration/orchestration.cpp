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
#include "arguments.h"
#include "bindings.h"
#include "sparse_bindings.h"
#define DSV41_L0_WITH_SWA
#include "../../../../layers/l0_swa/kernels/orchestration/deploy.h"
#include "../../../../layers/l2_c2_full/kernels/orchestration/deploy.h"
#include "../../../../layers/l20_c1_full/kernels/orchestration/publish.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::backbone::RootTensors};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    using namespace dsv41::backbone;
    static_assert(RootTensors <= wse::ChipArgLimits::kMaxSignatureArgs);
    if (root.tensor_count() != RootTensors || root.scalar_count()) throw std::invalid_argument("invalid backbone root");
    orchestration::Composition graph(resolve_kernel);
    orchestration::Tasks ready;
    auto reuse_cache = [](orchestration::Composition &, const ChipTaskArgs &, const orchestration::Tasks &) {
        return orchestration::Tasks{};
    };
    for (layer = 0; layer < Layers; ++layer) {
        switch (Families[layer]) {
        case Family::swa:
            ready = l0_swa::deploy(graph, root, ready, Engram[layer]);
            break;
        case Family::c2_full:
            ready = l2_c2_full::deploy(graph, root, ready, Engram[layer]);
            break;
        case Family::c2_reuse:
        case Family::c1_reuse:
            ready = paged_layer::deploy(graph, root, ready, {}, Engram[layer]);
            break;
        case Family::c1_full:
            ready = c1_layer::deploy(graph, root, c1_layer::publish, ready);
            break;
        case Family::c1_reindex:
            ready = c1_layer::deploy(graph, root, reuse_cache, ready);
            break;
        }
        if (ready.empty()) throw std::logic_error("missing layer output dependency");
    }
}
