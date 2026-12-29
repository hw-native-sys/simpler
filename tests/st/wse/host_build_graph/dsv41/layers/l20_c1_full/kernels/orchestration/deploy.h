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
    const auto front_args = paged_bindings::front(root);
    const auto hc_args = mla_prolog::bindings::hc(front_args->value);
    const auto hidden_args = mla_prolog::bindings::hidden(front_args->value);
    const auto qkv_args = mla_prolog::bindings::qkv(front_args->value);
    const auto cache_args = mla_prolog::bindings::cache(front_args->value);
    const auto qa_args = mla_prolog::bindings::qa(front_args->value);
    const auto qr_args = mla_prolog::bindings::qr(front_args->value);
    const auto query_args = mla_prolog::bindings::query(front_args->value);

    std::vector<Tensor> hidden, qr, query;
    const auto norm = graph.call(hc_args->value, hc_qa::deploy_norm, dependencies);
    const auto delivered = graph.call(hidden_args->value, mla_prolog::deploy_hidden, norm, hidden);
    const auto kv = graph.call(qkv_args->value, window_qkv::project_kv, delivered, hidden);
    const auto updated = graph.call(cache_args->value, window_cache::deploy_compute, kv);

    const auto stored = publish(graph, root, norm);
    auto idx_weights = paged_bindings::idx_weights(root);
    const auto weights = index_qw::deploy_weights(graph, idx_weights->value, norm);
    const auto projected = graph.call(hc_args->value, hc_qa::deploy_projection, norm);
    const auto normalized = graph.call(qa_args->value, qa_norm::deploy, projected);
    const auto replicas = graph.call(qr_args->value, mla_prolog::deploy_qr, normalized, qr);
    const auto q = graph.call(qkv_args->value, window_qkv::project_query, replicas, qr);
    auto idx_qb = paged_bindings::idx_qblock(root);
    const auto qb = index_qw::deploy_qb(graph, idx_qb->value, qr, replicas);

    // The full-die Query gather also publishes the completed W and QB writes.
    const auto visible = graph.call(query_args->value, mla_prolog::deploy_query, joined(q, joined(qb, weights)), query);
    const auto window = graph.call(cache_args->value, window_cache::deploy_replicas, updated);
    auto idx_post = paged_bindings::idx_postblock(root);
    const auto post = index_qw::deploy_post(graph, idx_post->value, qb, weights, visible);
    auto scan = paged_bindings::scan(root);
    const auto selected = graph.call(scan->value, retrieval::deploy<true>, joined(stored, post));
    return {stored, selected, paged_layer::tail(graph, root, joined(selected, joined(visible, window)), query)};
}

template <class Publish>
inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root, Publish publish,
    const orchestration::Tasks &dependencies = {}
) {
    return deploy_indexed(graph, root, publish, dependencies).activations;
}
}  // namespace dsv41::c1_layer
