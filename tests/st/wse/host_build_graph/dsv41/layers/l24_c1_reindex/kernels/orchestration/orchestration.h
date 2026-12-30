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
#include "layout.h"
#include "../../../../operators/mla_prolog/kernels/orchestration/orchestration.h"
#include "../../../../operators/indexer_qw/kernels/orchestration/orchestration.h"
#include "../../../../operators/retrieval/kernels/orchestration/orchestration.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"

namespace dsv41::c1_reindex {

// ── Business Types ────────────────────

struct Fields {
    mla_prolog::MlaInputs front;
    indexer_qw::IndexInputs index;
    retrieval::ScanInputs scan;
    sparse_attn::FaInputs fa;
    ffn::TailInputs tail;
};

struct Outputs {
    c1::Tasks selection, experts;
};

// ── Business Orchestration ────────────

inline Outputs
orchestrate(const c1::Groups &graph, Fields &fields, const c1::Tasks &ready, const c1::Tasks &published) {
    using c1::joined;
    auto &[front, index, scan, fa, tail] = fields;
    const auto norm = mla_prolog::orchestrate_norm(graph, front, ready);
    const auto hidden = mla_prolog::orchestrate_hidden(graph, front, norm);
    const auto kv = mla_prolog::orchestrate_kv(graph, front, hidden);
    const auto updated = mla_prolog::orchestrate_update(graph, front, kv);

    index.norm = front.norm;
    const auto weights = indexer_qw::orchestrate_weights(graph, index, norm);

    const auto projected = mla_prolog::orchestrate_projection(graph, front, norm);
    const auto qa = mla_prolog::orchestrate_qa(graph, front, projected);
    const auto qr = mla_prolog::orchestrate_qr(graph, front, qa);
    const auto q = mla_prolog::orchestrate_q(graph, front, qr);
    index.qr = front.qr;
    const auto qb = indexer_qw::orchestrate_qb(graph, index, qr);
    const auto visible = mla_prolog::orchestrate_gather(graph, front, joined(q, joined(qb, weights)));
    const auto window = mla_prolog::orchestrate_window(graph, front, updated);
    const auto post = indexer_qw::orchestrate_post(graph, index, qb, weights, visible);

    // K138 waits for the cache and Post while FA also needs Gather and the private window.
    scan.scan_q = index.scan_q;
    scan.scan_w = index.scan_w;
    const auto selected = retrieval::orchestrate(graph, scan, published, post);
    fa.headers = scan.headers;
    const auto inputs = joined(selected, joined(visible, window));
    fa.compact = front.compact;
    fa.window = front.window;
    const auto attended = sparse_attn::orchestrate(graph, fa, inputs);
    const auto experts =
        ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result, attended);
    return {selected, experts};
}

// ── Field Decoding ────────────────────

template <class Row>
inline void bind_graph(Fields &f, const Row &row) {
    mla_prolog::bind_graph(f.front, row);
    f.index.query_cores = f.front.query_cores;
    indexer_qw::bind_graph(f.index, row);
    retrieval::bind_graph(f.scan, row);
    sparse_attn::bind_graph(f.fa, row);
    ffn::bind_graph(f.tail, row);
}

}  // namespace dsv41::c1_reindex
