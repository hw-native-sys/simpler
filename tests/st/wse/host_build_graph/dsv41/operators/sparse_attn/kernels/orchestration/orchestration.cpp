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
extern "C" OrchestrationConfig bound_attention_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::sparse_attn::BoundArgs};
}
extern "C" void bound_attention(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    graph.call(args, dsv41::sparse_attn::deploy_bound<false>);
}

extern "C" OrchestrationConfig paged_attention_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::sparse_attn::PagedTensors + dsv41::sparse_attn::PagedScalars};
}
extern "C" void paged_attention(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    dsv41::sparse_attn::deploy_paged<false>(graph, args, 0, 0);
}
