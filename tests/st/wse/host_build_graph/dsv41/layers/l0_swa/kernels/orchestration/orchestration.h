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
#include <vector>
#include "layout.h"
#include "../../../../operators/mla_prolog/kernels/orchestration/orchestration.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"
#include "../../../../operators/engram/kernels/orchestration/orchestration.h"

namespace dsv41::l0_swa {

// ── Business Types ────────────────────

struct Fields {
    mla_prolog::MlaInputs front;
    sparse_attn::FaInputs fa;
    ffn::TailInputs tail;
    engram::Fields lookup;
};

// ── Business Orchestration ────────────

inline void validate_private_windows(const Fields &first, const Fields &second) {
    for (const auto &a : first.front.window)
        for (const auto &b : second.front.window) {
            const auto x = a.buffer.addr + a.start_offset;
            const auto y = b.buffer.addr + b.start_offset;
            if (x <= y ? y - x < a.nbytes() : x - y < b.nbytes())
                throw std::invalid_argument("SWA layers require private windows");
        }
}

inline void orchestrate(Fields &fields, bool use_engram) {
    if (use_engram) engram::orchestrate(fields.lookup);
    auto &front = fields.front;
    fields.fa.compact = mla_prolog::bind_compact(front, sparse_attn::compact_cores(fields.fa));
    mla_prolog::orchestrate(front);
    // K134 waits for both the gathered queries and this layer's newly replicated window.
    fields.fa.window = front.window;
    sparse_attn::orchestrate(fields.fa);
    ffn::orchestrate_tail(fields.tail, front.rotation, front.residual, front.coeff, fields.fa.result);
}

// ── Field Decoding ────────────────────

template <class Row>
void bind_graph(Fields &fields, const Row &row, const Residual *previous, ffn::Activation &output) {
    mla_prolog::bind_graph(fields.front, row, previous);
    sparse_attn::bind_graph(fields.fa, row);
    ffn::bind_graph(fields.tail, row, output);
    if (row.engram) {
        engram::bind_graph(fields.lookup, row);
        mla_prolog::bind_engram(fields.front, fields.lookup.x, fields.lookup.y);
    }
}
}  // namespace dsv41::l0_swa
