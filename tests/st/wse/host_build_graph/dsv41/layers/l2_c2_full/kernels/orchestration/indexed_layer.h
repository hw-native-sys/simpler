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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../../operators/q/kernels/orchestration/deploy.h"
#include "scan_attention.h"
#include "../../../../operators/weights/kernels/orchestration/deploy.h"
#include "../../../l0_swa/kernels/orchestration/deploy.h"

namespace dsv41::indexed_layer {
struct Outputs {
    orchestration::Tasks cache, selection, activations;
};

template <class DeployCache>
inline Outputs deploy_indexed(
    orchestration::Composition &graph, const ChipTaskArgs &root, DeployCache deploy_cache,
    const orchestration::Tasks &incoming = {}, [[maybe_unused]] bool use_engram = true
) {
    using namespace dsv41;
    using orchestration::joined;
    namespace b = indexed_bindings;
    auto ready = incoming;
#if DSV41_ENGRAM
    if (use_engram) {
        const auto engram_args = b::engram(root);
        ready = engram::deploy(graph, *engram_args, incoming);
    }
#endif
    const auto front_args = b::front(root);
    const auto front = mla_prolog::bind_front(*front_args);
    const auto norm = hc_qa::deploy_phase(graph, *front.hc, true, ready);
    const auto delivered = mla_prolog::deploy_hidden(graph, *front.hidden, norm);
    const auto kv = window_qkv::deploy_phase(graph, *front.qkv, false, delivered);
    const auto updated = window_cache::deploy_phase(graph, *front.cache, false, kv);

    const auto stored = deploy_cache(graph, root, norm);
    const auto w = b::idx_weights(root);
    const auto weights_ready = graph.call(*w, weights::submit, norm);

    // K1 reads local CUBE_A/CUBE_AS from K201 and does not consume the gathered Hidden.
    const auto projected = hc_qa::deploy_phase(graph, *front.hc, false, norm);
    const auto normalized = graph.call(*front.qa, qa_norm::deploy, projected);
    const auto qr = mla_prolog::deploy_delivery(graph, *front.qr, 226, normalized);
    const auto query = window_qkv::deploy_phase(graph, *front.qkv, true, qr);
    const auto qb_args = b::idx_qblock(root);
    const auto qb = q::deploy(graph, *qb_args, qr);
    const auto visible =
        mla_prolog::deploy_delivery(graph, *front.query, 216, joined(query, joined(qb, weights_ready)));
    const auto window = window_cache::deploy_phase(graph, *front.cache, true, updated);
    const auto post_args = b::idx_postblock(root);
    const auto post = q::deploy(graph, *post_args, joined(visible, joined(qb, weights_ready)));
    const auto scan = b::scan(root);
    const auto selected = retrieval::deploy(graph, *scan, joined(stored, post), true);
    const auto attention = b::attention(root);
    const auto attended = sparse_attn::deploy(graph, *attention, joined(selected, joined(visible, window)));
    return {stored, selected, l0_swa::deploy_output_ffn(graph, root, attended)};
}

template <class DeployCache>
inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root, DeployCache deploy_cache,
    const orchestration::Tasks &incoming = {}, [[maybe_unused]] bool use_engram = true
) {
    return deploy_indexed(graph, root, deploy_cache, incoming, use_engram).activations;
}
}  // namespace dsv41::indexed_layer
