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

inline c1::Tasks
orchestrate(const c1::Groups &graph, Fields &fields, const c1::Tasks &ready, const c1::Tasks &published) {
    auto &[front, fa, tail] = fields;
    // The private window may progress while the predecessor publishes the selection.
    const auto visible = mla_prolog::orchestrate(graph, front, ready);
    const auto inputs = c1::joined(visible, published);
    fa.compact = front.compact;
    fa.window = front.window;
    const auto attended = sparse_attn::orchestrate(graph, fa, inputs);
    const auto experts =
        ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result, attended);
    return experts;
}

// ── Field Decoding ────────────────────

template <class Row>
inline void bind_graph(Fields &f, const Row &row) {
    mla_prolog::bind_graph(f.front, row);
    sparse_attn::bind_graph(f.fa, row);
    ffn::bind_graph(f.tail, row);
}

}  // namespace dsv41::c1_reuse
