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
#include "../../../attention.h"
#include "../../../../operators/c2_compressor/kernels/orchestration/orchestration.h"
#include "../../../index_scan.h"
#include "../../../../operators/retrieval/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"
#include "../../../../operators/engram/kernels/orchestration/orchestration.h"

namespace dsv41::l2_c2_full {

// ── Business Types ────────────────────

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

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
inline void bind_pool(Fields &f, const Tensor &pool) { f.cache.pool = pool; }

inline const auto &selection(const Fields &f) { return f.scan.headers; }

template <class Row>
inline void bind_graph(
    Fields &f, const Row &row, const Residual *previous, ffn::Activation &output, const layers::ScanTargets &targets
) {
    mla_prolog::bind_graph(f.front, row, previous);
    // No history precedes the first C2 append. The layer lends K and Scan the same fresh split pages.
    if (row.start != 1) throw std::invalid_argument("resident C2 requires the initial append");
    std::array<Tensor, 8> local;
    for (unsigned core = 0; core < 8; ++core) {
        const auto storage = row.workspace("cache", core);
        constexpr unsigned codes = 128 * 64, split = codes + 128 * 4, bytes = 2 * split;
        if (storage.dtype != DataType::UINT8 || !storage.is_contiguous || storage.nbytes() <= bytes)
            throw std::invalid_argument("short C2 page budget");
        f.cache.split_k[core] = storage.slice(0, 0, codes);
        f.cache.split_s[core] = storage.slice(0, codes, split);
        f.cache.combined_k[core] = storage.slice(0, split, bytes);
        std::memset(reinterpret_cast<void *>(storage.buffer.addr + storage.start_offset), 0xa5, bytes);
        local[core] = storage.slice(0, bytes, storage.nbytes());
    }
    c2_compressor::bind_graph(f.cache, row, local);
    layers::bind_index_scan(f.index, row);
    retrieval::bind_graph(f.scan, row, targets);
    if (row.engram) {
        engram::bind_graph(f.lookup, row);
        mla_prolog::bind_engram(f.front, f.lookup.x, f.lookup.y);
    }
    layers::bind_attention(f.fa, row);
    ffn::bind_graph(f.tail, row, output);
}

inline void orchestrate_full(const Groups &graph, Fields &fields, bool use_engram) {
    if (use_engram) engram::orchestrate(graph, fields.lookup);
    auto &[front, cache, index, scan, fa, tail, lookup] = fields;
    index.qr = mla_prolog::bind_qr(front, index.query_cores);
    fa.compact = mla_prolog::bind_compact(front, sparse_attn::compact_cores(fa));

    // The private window and the cache and index branches share MLA normalization.
    mla_prolog::orchestrate_norm(graph, front);
    mla_prolog::orchestrate_hidden(graph, front);
    mla_prolog::orchestrate_kv(graph, front);
    mla_prolog::orchestrate_update(graph, front);

    cache.norm = front.norm;
    c2_compressor::orchestrate(graph, cache);
    index.norm = front.norm;
    const auto weights = indexer_qw::orchestrate_weights(graph, index);

    mla_prolog::orchestrate_projection(graph, front);
    mla_prolog::orchestrate_qa(graph, front);
    mla_prolog::orchestrate_qr(graph, front);
    const auto q = mla_prolog::orchestrate_q(graph, front);
    const auto qb = indexer_qw::orchestrate_qb(graph, index);
    const auto visible = mla_prolog::orchestrate_gather(graph, front, {q, qb, weights});
    indexer_qw::orchestrate_post(graph, index, visible);

    // K138 consumes the split key pages after key publication and the post-index query after gather.
    scan.split_k = cache.split_k;
    scan.split_s = cache.split_s;
    scan.split_pages = cache.split_pages;
    scan.scan_q = index.scan_q;
    scan.scan_w = index.scan_w;
    retrieval::orchestrate(graph, scan);

    // K134 reads the updated pool and Scan headers after selection, query gather and window replication.
    fa.window = front.window;
    fa.pool = cache.pool;
    fa.headers = scan.headers;
    sparse_attn::orchestrate(graph, fa, visible);

    // K26 waits on FA and reads its result with MLA rotation. HC still reads the residual and coefficients.
    ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result);
}

}  // namespace dsv41::l2_c2_full
