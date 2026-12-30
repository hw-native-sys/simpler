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
#include <functional>
#include <vector>
#include "layout.h"
#include "../../../../operators/mla_prolog/kernels/orchestration/orchestration.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"
#include "../../../../operators/engram/kernels/orchestration/orchestration.h"

namespace dsv41::l0_swa {

// ── Business Types ────────────────────

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
using Tasks = std::vector<TaskId>;

struct Fields {
    mla_prolog::MlaInputs front;
    sparse_attn::FaInputs fa;
    ffn::TailInputs tail;
    engram::Fields lookup;
};

// ── Business Orchestration ────────────

inline void validate_private_windows(const mla_prolog::MlaInputs &first, const mla_prolog::MlaInputs &second) {
    for (const auto &a : first.window)
        for (const auto &b : second.window) {
            const auto x = a.buffer.addr + a.start_offset;
            const auto y = b.buffer.addr + b.start_offset;
            if (x <= y ? y - x < a.nbytes() : x - y < b.nbytes())
                throw std::invalid_argument("SWA layers require private windows");
        }
}

inline Tasks orchestrate_input_window(const Groups &graph, Fields &fields, const Tasks &incoming, bool use_engram) {
    const auto ready = use_engram ? engram::orchestrate(graph, fields.lookup, incoming) : incoming;
    return mla_prolog::orchestrate(graph, fields.front, ready);
}

inline Tasks orchestrate(const Groups &graph, Fields &fields, const Tasks &incoming, bool use_engram) {
    const auto visible = orchestrate_input_window(graph, fields, incoming, use_engram);
    auto &front = fields.front;
    // K134 waits for both the gathered queries and this layer's newly replicated window.
    fields.fa.compact = front.compact;
    fields.fa.window = front.window;
    const auto attended = sparse_attn::orchestrate(graph, fields.fa, visible);
    return ffn::orchestrate_tail(
        graph, fields.tail, front.rotation, front.residual, front.coeff, fields.fa.result, attended
    );
}

// ── Field Decoding ────────────────────

template <class Row>
void bind_graph(Fields &fields, const Row &row) {
    mla_prolog::bind_graph(fields.front, row);
    sparse_attn::bind_graph(fields.fa, row);
    ffn::bind_graph(fields.tail, row);
    if (row.engram) engram::bind_graph(fields.lookup, row);
}
}  // namespace dsv41::l0_swa
