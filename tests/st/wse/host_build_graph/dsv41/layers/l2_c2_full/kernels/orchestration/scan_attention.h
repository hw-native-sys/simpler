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

#include "../../../../operators/retrieval/kernels/orchestration/deploy.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/deploy.h"

namespace dsv41::l2_c2_full {
inline orchestration::Tasks deploy_scan_attention(
    orchestration::Composition &graph, const ChipTaskArgs &root, const ChipTaskArgs &query,
    const orchestration::Tasks &inputs, const orchestration::Tasks &front_ready
) {
    auto scan = l2_bindings::scan(root);
    auto paged = l2_bindings::attention(root);
    if (paged->value.tensor_count() != sparse_attn::PagedTensors ||
        paged->value.scalar_count() != sparse_attn::PagedScalars)
        throw std::invalid_argument("incorrect L2 attention field table");
    orchestration::NativeArguments attention(20 * sparse_attn_layout::FIELDS);
    sparse_attn::bind_paged(attention, paged->value, 0, 0);
    graph.call(query, [](const ChipTaskArgs &delivery) {
        if (delivery.scalar_count() != 6 || delivery.scalar<unsigned>(1) != retrieval::LayerGroup)
            throw std::invalid_argument("invalid Query delivery group for Scan");
        std::vector<wse::GroupEndpoint> members;
        for (unsigned child = 0; child < 4; ++child)
            for (unsigned core = 0; core < retrieval::Blocks; ++core)
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({delivery.scalar<unsigned>(2 + child), core, pe});
        orchestration::define_group(retrieval::LayerGroup, members, true);
    });
    const auto selected = retrieval::deploy_layer(graph, scan->value, inputs);
    return sparse_attn::deploy(graph, attention.value, orchestration::joined(selected, front_ready));
}
}  // namespace dsv41::l2_c2_full
