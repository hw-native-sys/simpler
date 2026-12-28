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
#pragma once
#include "layer_features.h"
#if DSV41_ENGRAM
#include "../../../../operators/engram/kernels/orchestration/deploy.h"
#endif
#include "../../../../operators/mla_prolog/kernels/orchestration/deploy.h"
#include "mla_bindings.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
#if !DSV41_L0_FRONT_ONLY
#include "output.h"
#endif
#if defined(DSV41_L0_WITH_SWA)
#include "sparse_bindings.h"
#endif

namespace dsv41::l0_swa {
inline auto deploy_input_window(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &incoming = {},
    [[maybe_unused]] bool use_engram = true
) {
    namespace b = l0_bindings;
    auto ready = incoming;
#if DSV41_ENGRAM
    if (use_engram) {
        const auto stage = b::engram(root);
        ready = graph.call(stage->value, engram::deploy, incoming);
    }
#endif
    const auto front = b::front(root);
    namespace mla = mla_prolog::bindings;
    const auto hc = mla::hc(front->value);
    const auto qa = mla::qa(front->value);
    const auto qkv = mla::qkv(front->value);
    const auto cache = mla::cache(front->value);
    const auto hidden = mla::hidden(front->value);
    const auto qr = mla::qr(front->value);
    const auto query = mla::query(front->value);
    return mla_prolog::deploy(
        graph, {hc->value, qa->value, qkv->value, cache->value, hidden->value, qr->value, query->value}, ready
    );
}
#if defined(DSV41_L0_WITH_SWA)
inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &incoming = {},
    bool use_engram = true
) {
    const auto [front, query] = deploy_input_window(graph, root, incoming, use_engram);
    const auto attention = l0_bindings::swa(root);
    const auto stage = sparse_attn::bindings::attention(attention->value);
    const auto attended = graph.call(stage->value, sparse_attn::deploy_with_query, front, query);
    return deploy_output_ffn(graph, root, attended);
}
#endif
}  // namespace dsv41::l0_swa
