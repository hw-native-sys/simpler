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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../../operators/retrieval/kernels/orchestration/deploy.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/deploy.h"

namespace dsv41::indexed_layer {
inline orchestration::Tasks deploy_scan_attention(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &stored,
    const orchestration::Tasks &post, const orchestration::Tasks &visible, const orchestration::Tasks &window
) {
    using orchestration::joined;
    namespace b = indexed_bindings;
    const auto scan = b::scan(root);
    const auto selected = retrieval::deploy(graph, *scan, joined(stored, post), true);
    const auto attention = b::attention(root);
    return sparse_attn::deploy(graph, *attention, joined(selected, joined(visible, window)));
}
}  // namespace dsv41::indexed_layer
