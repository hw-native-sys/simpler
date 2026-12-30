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
#include <cstdio>
#include "arguments.h"
#include "bindings.h"
#if DSV41_TARGET_HIDDEN
#include "../../../../operators/dspark_target_hidden/kernels/orchestration/deploy.h"
#endif
#include "sparse_bindings.h"
#if DSV41_HAS_SWA
#define DSV41_L0_WITH_SWA
#include "../../../../layers/l0_swa/kernels/orchestration/deploy.h"
#endif
#if DSV41_HAS_C2_FULL
#include "../../../../layers/l2_c2_full/kernels/orchestration/deploy.h"
#endif
#if DSV41_HAS_C2_REUSE || DSV41_HAS_C1_REUSE
#include "../../../../layers/l3_c2_reuse/kernels/orchestration/deploy.h"
#endif
#if DSV41_HAS_C1_FULL
#include "../../../../layers/l20_c1_full/kernels/orchestration/publish.h"
#elif DSV41_HAS_C1_REINDEX
#include "../../../../layers/l20_c1_full/kernels/orchestration/deploy.h"
#endif

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::backbone::RootTensors + 120};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) try {
    using namespace dsv41;
    using namespace dsv41::backbone;
    static_assert(RootTensors + 120 <= wse::ChipArgLimits::kMaxSignatureArgs);
    if (root.tensor_count() != RootTensors + 120 || root.scalar_count())
        throw std::invalid_argument("invalid backbone root");
    rt_wse_bind_sram(RootTensors);
    if (rt_is_fatal()) throw std::runtime_error("missing receiver pools");
    orchestration::Composition graph(resolve_kernel);
    orchestration::Tasks ready;
#if DSV41_HAS_C1_REINDEX
    auto reuse_cache = [](orchestration::Composition &, const ChipTaskArgs &, const orchestration::Tasks &) {
        return orchestration::Tasks{};
    };
#endif
    for (layer = 0; layer < Layers; ++layer) {
        switch (Families[layer]) {
#if DSV41_HAS_SWA
        case Family::swa:
            ready = l0_swa::deploy(graph, root, ready, Engram[layer]);
            break;
#endif
#if DSV41_HAS_C2_FULL
        case Family::c2_full:
            ready = l2_c2_full::deploy(graph, root, ready, Engram[layer]);
            break;
#endif
#if DSV41_HAS_C2_REUSE || DSV41_HAS_C1_REUSE
        case Family::c2_reuse:
        case Family::c1_reuse:
            ready = paged_layer::deploy(graph, root, ready, {}, Engram[layer]);
            break;
#endif
#if DSV41_HAS_C1_FULL
        case Family::c1_full:
            ready = c1_layer::deploy(graph, root, c1_layer::publish, ready);
            break;
#endif
#if DSV41_HAS_C1_REINDEX
        case Family::c1_reindex:
            ready = c1_layer::deploy(graph, root, reuse_cache, ready);
            break;
#endif
        default:
            throw std::logic_error("unexpected layer in backbone schedule");
        }
        if (ready.empty()) throw std::logic_error("missing layer output dependency");
#if DSV41_TARGET_HIDDEN
        if (Capture[layer]) {
            target_hidden::Shards x, features;
            target_hidden::Cores cores{};
            for (unsigned r = 0; r < cores.size(); ++r) {
                const auto &[slot, core, src, dst] = FeatureOffsets[Capture[layer] - 1][r];
                const auto &window = root.tensor(slot).ref();
                cores[r] = core;
                x[r] = window.slice(0, src, src + 4096);
                features[r] = window.slice(0, dst, dst + 1024);
            }
            target_hidden::preflight(x, features, cores);
            // The legacy Combine publishes its completion explicitly.
            target_hidden::deploy(x, features, cores, ready);
        }
#endif
    }
} catch (const std::exception &error) {
    std::fprintf(stderr, "DSv4.1 backbone at layer index %u failed with %s\n", dsv41::backbone::layer, error.what());
    throw;
}
