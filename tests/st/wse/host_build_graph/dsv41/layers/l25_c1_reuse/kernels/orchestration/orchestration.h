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
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"

namespace dsv41::c1_reuse {

// ── Business Types ────────────────────

struct Fields {
    mla_prolog::MlaInputs front;
    sparse_attn::FaInputs fa;
    ffn::TailInputs tail;
};

// ── Business Orchestration ────────────

inline void orchestrate(const c1::Groups &graph, Fields &fields) {
    auto &[front, fa, tail] = fields;
    fa.compact = mla_prolog::bind_compact(front, sparse_attn::compact_cores(fa));
    // The private window may progress while the predecessor publishes the selection.
    const auto visible = mla_prolog::orchestrate(graph, front);
    fa.window = front.window;
    sparse_attn::orchestrate(graph, fa, visible);
    ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result);
}

// ── Field Decoding ────────────────────

inline void bind_history(Fields &f, const c1::History &history, const std::array<Tensor, 80> &selection) {
    f.fa.pool = history.pool;
    f.fa.pages[1] = history.pages(f.fa.start);
    f.fa.headers = selection;
}

template <class Row>
inline void validate_selection(const Fields &f, const Row &source) {
    for (unsigned b = 0; b < f.fa.headers.size(); ++b) {
        const auto core = f.fa.cores[sparse_attn::owner(b)];
        const auto expected = source("C1.fa", core);
        const auto &header = f.fa.headers[b];
        if (header.buffer.addr != expected.buffer.addr || header.start_offset != expected.start_offset ||
            header.dtype != DataType::UINT8 || header.nbytes() != 2052)
            throw std::invalid_argument("L25 requires the L24 selection on each FA receiver");
    }
}

template <class Row>
inline void bind_graph(Fields &f, const Row &row, const Residual *previous, ffn::Activation &output) {
    mla_prolog::bind_graph(f.front, row, previous);
    sparse_attn::bind_graph(f.fa, row);
    ffn::bind_graph(f.tail, row, output);
}

}  // namespace dsv41::c1_reuse
