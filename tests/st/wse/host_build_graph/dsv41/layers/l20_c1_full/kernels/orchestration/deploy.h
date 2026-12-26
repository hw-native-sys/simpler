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
#include "../../../../common/indexer_qw.h"
#include "../../../../operators/retrieval/kernels/orchestration/deploy.h"
#include "../../../l3_c2_reuse/kernels/orchestration/deploy.h"

namespace dsv41::c1_layer {
struct Outputs {
    orchestration::Tasks cache, selection, activations;
};

template <class Publish>
inline Outputs deploy_indexed(
    orchestration::Composition &graph, const ChipTaskArgs &root, Publish publish,
    const orchestration::Tasks &dependencies = {}
) {
    using orchestration::joined;
    auto front = paged_bindings::front(root);
    auto hc = mla_prolog::bindings::hc(front->value);
    auto qa = mla_prolog::bindings::qa(front->value);
    auto qkv = mla_prolog::bindings::qkv(front->value);
    auto cache = mla_prolog::bindings::cache(front->value);
    auto hidden = mla_prolog::bindings::hidden(front->value);
    auto qr = mla_prolog::bindings::qr(front->value);
    auto query = mla_prolog::bindings::query(front->value);

    const auto norm = graph.call(hc->value, hc_qa::deploy_norm, dependencies);
    const auto delivered = graph.call(hidden->value, mla_prolog::deploy_hidden, norm);
    const auto kv = graph.call(qkv->value, window_qkv::deploy_kv, delivered);
    const auto updated = graph.call(cache->value, window_cache::deploy_prepare, kv);

    const auto stored = publish(graph, root, norm);
    auto idx_weights = paged_bindings::idx_weights(root);
    const auto weights = index_qw::deploy_weights(graph, idx_weights->value, norm);
    const auto projected = graph.call(hc->value, hc_qa::deploy_projection, delivered);
    const auto normalized = graph.call(qa->value, qa_norm::deploy, projected);
    const auto replicas = graph.call(qr->value, mla_prolog::deploy_qr, normalized);
    const auto q = graph.call(qkv->value, window_qkv::deploy_query, replicas);
    auto idx_qb = paged_bindings::idx_qb(root);
    const auto qb = index_qw::deploy_qb(graph, idx_qb->value, replicas);

    // The full-die Query gather also publishes the completed W and QB writes.
    const auto visible = graph.call(query->value, mla_prolog::deploy_query, joined(q, joined(qb, weights)));
    const auto window = graph.call(cache->value, window_cache::deploy_replicas, updated);
    auto idx_post = paged_bindings::idx_post(root);
    const auto post = index_qw::deploy_post(graph, idx_post->value, qb, weights, visible);
    auto scan = paged_bindings::scan(root);
    const auto selected = retrieval::deploy_layer(graph, scan->value, joined(stored, post));
    return {stored, selected, paged_layer::tail(graph, root, joined(selected, joined(visible, window)))};
}

template <class Publish>
inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root, Publish publish,
    const orchestration::Tasks &dependencies = {}
) {
    return deploy_indexed(graph, root, publish, dependencies).activations;
}
}  // namespace dsv41::c1_layer
