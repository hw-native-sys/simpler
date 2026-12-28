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
#include "../../../l0_swa/kernels/orchestration/deploy.h"
#include "cache_producers.h"
#include "../../../../common/indexer_qw.h"
#include "scan_attention.h"

namespace dsv41::l2_c2_full {
inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &dependencies = {},
    [[maybe_unused]] bool use_engram = true
) {
    using orchestration::joined;
    const auto front_args = l2_bindings::front(root);
    const auto hc_args = mla_prolog::bindings::hc(front_args->value);
    const auto hidden_args = mla_prolog::bindings::hidden(front_args->value);
    const auto qkv_args = mla_prolog::bindings::qkv(front_args->value);
    const auto cache_args = mla_prolog::bindings::cache(front_args->value);
    const auto qa_args = mla_prolog::bindings::qa(front_args->value);
    const auto qr_args = mla_prolog::bindings::qr(front_args->value);
    const auto query_args = mla_prolog::bindings::query(front_args->value);

    auto ready = dependencies;
#if DSV41_ENGRAM
    if (use_engram) {
        auto engram_args = l2_bindings::engram(root);
        ready = graph.call(engram_args->value, engram::deploy, dependencies);
    }
#endif
    std::vector<Tensor> hidden, qr, query;
    const auto norm = graph.call(hc_args->value, hc_qa::deploy_norm, ready);
    const auto delivered = graph.call(hidden_args->value, mla_prolog::deploy_hidden, norm, hidden);
    const auto kv = graph.call(qkv_args->value, window_qkv::project_kv, delivered, hidden);
    const auto updated = graph.call(cache_args->value, window_cache::deploy_compute, kv);

    const auto compressed = deploy_compress(graph, root, norm);
    auto idx_weights = l2_bindings::idx_weights(root);
    const auto weights = index_qw::deploy_weights(graph, idx_weights->value, norm);
    const auto projected = graph.call(hc_args->value, hc_qa::deploy_projection, norm);
    const auto normalized = graph.call(qa_args->value, qa_norm::deploy, projected);
    const auto replicas = graph.call(qr_args->value, mla_prolog::deploy_qr, normalized, qr);
    const auto q = graph.call(qkv_args->value, window_qkv::project_query, replicas, qr);
    auto idx_qb = l2_bindings::idx_qblock(root);
    const auto qb = index_qw::deploy_qb(graph, idx_qb->value, qr, replicas);

    // The full-die Query gather also publishes the completed W and QB writes.
    const auto visible = graph.call(query_args->value, mla_prolog::deploy_query, joined(q, joined(qb, weights)), query);
    const auto window = graph.call(cache_args->value, window_cache::deploy_replicas, updated);
    auto idx_post = l2_bindings::idx_postblock(root);
    const auto post = index_qw::deploy_post(graph, idx_post->value, qb, weights, visible);
    // Only Scan consumes the key. Its eight Cores are shared with the dense Query path.
    const auto key = deploy_key(graph, root, compressed);
    const auto attention = deploy_scan_attention(graph, root, key, post, visible, window, query);
    return l0_swa::deploy_output_ffn(graph, root, attention);
}
}  // namespace dsv41::l2_c2_full
