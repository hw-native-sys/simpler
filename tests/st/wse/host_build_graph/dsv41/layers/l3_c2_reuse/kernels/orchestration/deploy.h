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
#include "../../../../operators/mla_prolog/kernels/orchestration/deploy.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/deploy.h"
#include "../../../l0_swa/kernels/orchestration/output_chain.h"
#include "bindings.h"
#include "mla_bindings.h"
#include "layer_features.h"

namespace dsv41::paged_layer {
inline orchestration::Tasks
tail(orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &ready) {
    auto attn = paged_bindings::attention(root);
    const auto result = sparse_attn::deploy_paged<true>(graph, attn->value, 0, 0, ready);
    auto input = paged_bindings::wo_input(root);
    auto wo = paged_bindings::wo(root);
    auto mixed = paged_bindings::hc_ffn(root);
    auto gate = paged_bindings::gate(root);
    auto ffn = paged_bindings::ffn(root);
    const auto done =
        l0_swa::deploy_output_ffn(graph, {input->value, wo->value, mixed->value, gate->value, ffn->value}, result);
#if DSV41_COMBINE
    auto combine = paged_bindings::combine(root);
    return graph.call(combine->value, ffn::deploy_combine, done);
#else
    return done;
#endif
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &dependencies = {},
    const orchestration::Tasks &attention_inputs = {}
) {
    auto front = paged_bindings::front(root);
    auto hc = mla_prolog::bindings::hc(front->value);
    auto qa = mla_prolog::bindings::qa(front->value);
    auto qkv = mla_prolog::bindings::qkv(front->value);
    auto cache = mla_prolog::bindings::cache(front->value);
    auto hidden = mla_prolog::bindings::hidden(front->value);
    auto qr = mla_prolog::bindings::qr(front->value);
    auto query = mla_prolog::bindings::query(front->value);
    const auto ready = mla_prolog::deploy(
        graph, {hc->value, qa->value, qkv->value, cache->value, hidden->value, qr->value, query->value}, dependencies
    );
    return tail(graph, root, orchestration::joined(ready, attention_inputs));
}
}  // namespace dsv41::paged_layer
