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

#include "layer_features.h"
#if DSV41_ENGRAM
#include "../../../../operators/engram/kernels/orchestration/deploy.h"
#endif
#include "../../../../operators/mla_prolog/kernels/orchestration/deploy.h"
#include "../../../l0_swa/kernels/orchestration/output_chain.h"
#include "bindings.h"
#include "mla_bindings.h"
#include "cache_producers.h"
#include "../../../../common/indexer_qw.h"
#include "scan_attention.h"

namespace {
using namespace dsv41;
constexpr unsigned RootTensors = 4 * 30 + 1;
static_assert(RootTensors <= CHIP_MAX_TENSOR_ARGS);
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = RootTensors};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    using orchestration::joined;
    if (root.tensor_count() != RootTensors || root.scalar_count()) throw std::invalid_argument("invalid C2 layer root");
    orchestration::Composition graph;
    auto front = l2_bindings::front(root);
    auto hc = mla_prolog::bindings::hc(front->value);
    auto qa = mla_prolog::bindings::qa(front->value);
    auto qkv = mla_prolog::bindings::qkv(front->value);
    auto cache = mla_prolog::bindings::cache(front->value);
    auto hidden = mla_prolog::bindings::hidden(front->value);
    auto qr = mla_prolog::bindings::qr(front->value);
    auto query = mla_prolog::bindings::query(front->value);

    orchestration::Tasks ready;
#if DSV41_ENGRAM
    auto engram_args = l2_bindings::engram(root);
    ready = graph.call(engram_args->value, engram::deploy);
#endif
    const auto norm = graph.call(hc->value, hc_qa::deploy_norm, ready);
    const auto delivered = graph.call(hidden->value, mla_prolog::deploy_hidden, norm);
    const auto kv = graph.call(qkv->value, window_qkv::deploy_kv, delivered);
    const auto updated = graph.call(cache->value, window_cache::deploy_prepare, kv);

    auto c2 = l2_bindings::c2_compress(root);
    const auto compressed = l2_c2_full::deploy_compress(graph, c2->value, norm);
    auto idx_weights = l2_bindings::idx_weights(root);
    const auto weights = index_qw::deploy_weights(graph, idx_weights->value, norm);
    const auto projected = graph.call(hc->value, hc_qa::deploy_projection, delivered);
    const auto normalized = graph.call(qa->value, qa_norm::deploy, projected);
    const auto replicas = graph.call(qr->value, mla_prolog::deploy_qr, normalized);
    const auto q = graph.call(qkv->value, window_qkv::deploy_query, replicas);
    auto idx_qb = l2_bindings::idx_qb(root);
    const auto qb = index_qw::deploy_qb(graph, idx_qb->value, replicas);

    // The full-die Query gather also publishes the completed W and QB writes.
    const auto visible = graph.call(query->value, mla_prolog::deploy_query, joined(q, joined(qb, weights)));
    const auto window = graph.call(cache->value, window_cache::deploy_replicas, updated);
    auto idx_post = l2_bindings::idx_post(root);
    const auto post = index_qw::deploy_post(graph, idx_post->value, qb, weights, visible);
    // Only Scan consumes the key. Its eight Cores are shared with the dense Query path.
    const auto key = l2_c2_full::deploy_key(graph, root, c2->value.scalar<unsigned>(0), compressed);
    const auto attention =
        l2_c2_full::deploy_scan_attention(graph, root, query->value, joined(key, post), joined(visible, window));

    auto input = l2_bindings::wo_input(root);
    auto wo = l2_bindings::wo(root);
    auto mixed = l2_bindings::hc_ffn(root);
    auto gate = l2_bindings::gate(root);
    auto ffn = l2_bindings::ffn(root);
    const auto done =
        l0_swa::deploy_output_ffn(graph, {input->value, wo->value, mixed->value, gate->value, ffn->value}, attention);
#if DSV41_COMBINE
    auto combine = l2_bindings::combine(root);
    graph.call(combine->value, ffn::deploy_combine, done);
#else
    (void)done;
#endif
}
