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
#include "../../../../operators/c1_compressor/kernels/orchestration/orchestration.h"
#include "../../../../operators/indexer_qw/kernels/orchestration/orchestration.h"
#include "../../../../operators/retrieval/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"

namespace dsv41::c1_full {

// ── Business Types ────────────────────

struct Fields {
    mla_prolog::MlaInputs front;
    c1_compressor::C1Inputs cache;
    indexer_qw::IndexInputs index;
    retrieval::ScanInputs scan;
    sparse_attn::FaInputs fa;
    ffn::TailInputs tail;
};

// ── Business Orchestration ────────────

inline void orchestrate(const c1::Groups &graph, Fields &fields) {
    auto &[front, cache, index, scan, fa, tail] = fields;
    index.qr = mla_prolog::bind_qr(front, index.query_cores);
    fa.compact = mla_prolog::bind_compact(front, sparse_attn::compact_cores(fa));
    mla_prolog::orchestrate_norm(graph, front);
    mla_prolog::orchestrate_hidden(graph, front);
    mla_prolog::orchestrate_kv(graph, front);
    mla_prolog::orchestrate_update(graph, front);

    // Compression and K publish both cache views. W starts independently at Norm.
    cache.norm = front.norm;
    c1_compressor::orchestrate(graph, cache);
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
    scan.split_k = cache.split_k;
    scan.split_s = cache.split_s;
    scan.split_pages = cache.split_pages;
    scan.borrow_pages = true;
    fa.pool = cache.pool;
    fa.pages[1] = cache.main_pages[6].slice(0, 0, 4 * ((fa.start + 128) / 128));
    scan.scan_q = index.scan_q;
    scan.scan_w = index.scan_w;
    retrieval::orchestrate(graph, scan);
    fa.headers = scan.headers;
    fa.window = front.window;
    sparse_attn::orchestrate(graph, fa, visible);
    ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result);
}

// ── Field Decoding ────────────────────

inline void bind_pool(Fields &f, const Tensor &pool) { f.cache.pool = pool; }

inline c1::History history(const Fields &f) {
    const auto &cache = f.cache;
    return {cache.pool, cache.main_pages[6], cache.split_k, cache.split_s, cache.split_pages, f.scan.candidate};
}

inline const auto &selection(const Fields &f) { return f.scan.headers; }

template <class Row>
inline void bind_graph(Fields &f, const Row &row, const Residual *previous, ffn::Activation &output) {
    mla_prolog::bind_graph(f.front, row, previous);
    c1_compressor::bind_graph(f.cache, row);
    f.index.query_cores = f.front.query_cores;
    indexer_qw::bind_graph(f.index, row);
    if (f.cache.transform == 2) f.cache.ht = f.index.ht[0];
    retrieval::bind_graph(f.scan, row);
    sparse_attn::bind_graph(f.fa, row);
    ffn::bind_graph(f.tail, row, output);
}

}  // namespace dsv41::c1_full
