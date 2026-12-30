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
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.h"
#include "../../../../operators/indexer_qw/kernels/orchestration/orchestration.h"
#include "../../../../operators/retrieval/kernels/orchestration/orchestration.h"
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

// ── Business Orchestration ────────────

inline void orchestrate(const c1::Groups &graph, Fields &fields) {
    auto &[front, index, scan, fa, tail] = fields;
    index.qr = mla_prolog::bind_qr(front, index.query_cores);
    fa.compact = mla_prolog::bind_compact(front, sparse_attn::compact_cores(fa));
    mla_prolog::orchestrate_norm(graph, front);
    mla_prolog::orchestrate_hidden(graph, front);
    mla_prolog::orchestrate_kv(graph, front);
    mla_prolog::orchestrate_update(graph, front);

    index.norm = front.norm;
    const auto weights = indexer_qw::orchestrate_weights(graph, index);

    mla_prolog::orchestrate_projection(graph, front);
    mla_prolog::orchestrate_qa(graph, front);
    mla_prolog::orchestrate_qr(graph, front);
    const auto q = mla_prolog::orchestrate_q(graph, front);
    const auto qb = indexer_qw::orchestrate_qb(graph, index);
    const auto visible = mla_prolog::orchestrate_gather(graph, front, {q, qb, weights});
    indexer_qw::orchestrate_post(graph, index, visible);

    // K138 waits for the cache and Post while FA also needs Gather and the private window.
    scan.scan_q = index.scan_q;
    scan.scan_w = index.scan_w;
    retrieval::orchestrate(graph, scan);
    fa.headers = scan.headers;
    fa.window = front.window;
    sparse_attn::orchestrate(graph, fa, visible);
    ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result);
}

// ── Field Decoding ────────────────────

inline void bind_history(Fields &f, const c1::History &history) {
    f.scan.split_k = history.split_k;
    f.scan.split_s = history.split_s;
    f.scan.split_pages = history.split_pages;
    f.scan.candidate = history.candidate;
    f.fa.pool = history.pool;
    f.fa.pages[1] = history.pages(f.fa.start);
}

inline const auto &selection(const Fields &f) { return f.scan.headers; }

template <class Row>
inline void bind_graph(Fields &f, const Row &row, const Residual *previous, ffn::Activation &output) {
    mla_prolog::bind_graph(f.front, row, previous);
    f.index.query_cores = f.front.query_cores;
    indexer_qw::bind_graph(f.index, row);
    retrieval::bind_graph(f.scan, row);
    sparse_attn::bind_graph(f.fa, row);
    ffn::bind_graph(f.tail, row, output);
}

}  // namespace dsv41::c1_reindex
