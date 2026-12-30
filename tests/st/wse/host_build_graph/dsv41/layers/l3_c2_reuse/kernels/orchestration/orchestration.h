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
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"

namespace dsv41::c2_reuse {

// ── Business Types ────────────────────

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
using Tasks = std::vector<TaskId>;

struct Fields {
    mla_prolog::MlaInputs front;
    sparse_attn::FaInputs fa;
    ffn::TailInputs tail;
};

// ── Business Orchestration ────────────

// The parent supplies activation and pool views and schedules Combine after local experts.
template <class Row>
inline void bind_graph(Fields &f, const Row &row) {
    mla_prolog::bind_graph(f.front, row);
    sparse_attn::bind_graph(f.fa, row);
    f.tail.experts.keep = true;
    ffn::bind_graph(f.tail, row);
}

// The pool is read-only. Resident headers and pages stay in the producer's batch through the reader wait.
inline Tasks orchestrate_reuse(const Groups &graph, Fields &fields, const Tensor &pool, const Tasks &incoming = {}) {
    auto &[front, fa, tail] = fields;

    // K134 joins this layer's query and private window with the selection bound at entry.
    const auto ready = mla_prolog::orchestrate(graph, front, incoming);
    fa.compact = front.compact;
    fa.window = front.window;
    fa.pool = pool;
    const auto attended = sparse_attn::orchestrate(graph, fa, ready);

    // K26 waits on FA and reads its result with MLA rotation. HC still reads the residual and coefficients.
    return ffn::orchestrate_tail(graph, tail, front.rotation, front.residual, front.coeff, fa.result, attended);
}

}  // namespace dsv41::c2_reuse
