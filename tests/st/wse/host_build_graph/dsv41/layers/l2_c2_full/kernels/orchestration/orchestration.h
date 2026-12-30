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
#include <functional>
#include <vector>
#include <algorithm>
#include "../../../../operators/mla_prolog/kernels/orchestration/orchestration.h"
#include "../../../../operators/c2_compressor/kernels/orchestration/orchestration.h"
#include "../../../../operators/indexer_qw/kernels/orchestration/orchestration.h"
#include "../../../../operators/retrieval/kernels/orchestration/orchestration.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"
#include "../../../../operators/engram/kernels/orchestration/orchestration.h"

namespace dsv41::l2_c2_full {

// ── Business Types ────────────────────

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
using Tasks = std::vector<TaskId>;

struct Fields {
    mla_prolog::MlaInputs front;
    c2_compressor::C2Inputs cache;
    indexer_qw::IndexInputs index;
    retrieval::ScanInputs scan;
    sparse_attn::FaInputs fa;
    ffn::TailInputs tail;
    engram::Fields lookup;
};

// ── Business Orchestration ────────────

// The parent supplies activation and pool views and schedules Combine after local experts.
template <class Row>
inline void bind_graph(Fields &f, const Row &row) {
    mla_prolog::bind_graph(f.front, row);
    c2_compressor::bind_graph(f.cache, row);
    indexer_qw::bind_graph(f.index, row);
    retrieval::bind_graph(f.scan, row);
    if (row.engram) engram::bind_graph(f.lookup, row);
    sparse_attn::bind_graph(f.fa, row);
    f.tail.experts.keep = true;
    ffn::bind_graph(f.tail, row);
}

// The caller supplies the optional Engram predecessors. The returned tasks terminate at local experts.
inline Tasks orchestrate_full(const Groups &graph, Fields &fields, const Tasks &ready) {
    auto joined = [](Tasks left, const Tasks &right) {
        left.insert(left.end(), right.begin(), right.end());
        std::sort(left.begin(), left.end());
        left.erase(std::unique(left.begin(), left.end()), left.end());
        return left;
    };
    auto &[front, cache, index, scan, fa, tail, lookup] = fields;

    // The private window and the cache and index branches share MLA normalization.
    const auto norm = mla_prolog::orchestrate_norm(graph, front, ready);
    const auto hidden = mla_prolog::orchestrate_hidden(graph, front, norm);
    const auto kv = mla_prolog::orchestrate_kv(graph, front, hidden);
    const auto updated = mla_prolog::orchestrate_update(graph, front, kv);

    cache.norm = front.norm;
    const auto compressed = c2_compressor::orchestrate_compress(graph, cache, norm);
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
    const auto key = c2_compressor::orchestrate_key(graph, cache, compressed);

    // K138 consumes the split key pages after key publication and the post-index query after gather.
    scan.split_k = cache.split_k;
    scan.split_s = cache.split_s;
    scan.split_pages = cache.split_pages;
    scan.scan_q = index.scan_q;
    scan.scan_w = index.scan_w;
    const auto selected = retrieval::orchestrate(graph, scan, key, post);

    // K134 reads the updated pool and Scan headers after selection, query gather and window replication.
    fa.compact = front.compact;
    fa.window = front.window;
    fa.pool = cache.pool;
    fa.headers = scan.headers;
    const auto attended = sparse_attn::orchestrate(graph, fa, joined(selected, joined(visible, window)));

    // K26 waits on FA and reads its result with MLA rotation. HC still reads the residual and coefficients.
    return ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result, attended);
}

}  // namespace dsv41::l2_c2_full
