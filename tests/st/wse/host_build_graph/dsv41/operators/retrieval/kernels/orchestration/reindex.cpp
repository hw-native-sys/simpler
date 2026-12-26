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

#include "deploy.h"
#include "../../../sparse_attn/kernels/orchestration/deploy.h"

#include "bindings.h"

extern "C" OrchestrationConfig reindex_attention_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 120 + dsv41::sparse_attn::PagedTensors + dsv41::sparse_attn::PagedScalars};
}

extern "C" void reindex_attention(const ChipTaskArgs &args) {
    using namespace dsv41;
    orchestration::Composition graph;
    auto scan = native_bindings::scan(args);
    const auto selected = retrieval::deploy(graph, scan->value);
    sparse_attn::deploy_paged<false>(graph, args, 120, 0, selected);
}
