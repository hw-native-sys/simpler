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

#include "../operators/sparse_attn/kernels/orchestration/orchestration.h"

namespace dsv41::layers {
// K26 plans physical reads from the sixteen K134 targets in token and half order.
template <class Row>
void bind_attention(sparse_attn::FaInputs &fa, const Row &row) {
    std::array<sparse_attn::Tensor, 80> scratch;
    for (unsigned b = 0; b < scratch.size(); ++b) {
        const auto core = fa.cores[sparse_attn::owner(b)];
        const auto budget = row.workspace("fa", core);
        if (b % 5) {
            scratch[b] = budget;
            continue;
        }
        constexpr unsigned bytes = sparse_attn::RESULT_BYTES;
        if (budget.nbytes() <= bytes) throw std::invalid_argument("insufficient Attention head budget");
        fa.result[b / 5] = budget.slice(0, 0, bytes);
        scratch[b] = budget.slice(0, bytes, budget.nbytes());
    }
    sparse_attn::bind_graph(fa, row, scratch);
}
}  // namespace dsv41::layers
