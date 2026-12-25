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
#include "../../../orchestration/native_arguments.h"
#include "../../../compressor.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"
#include "../../../../operators/q/kernels/orchestration/deploy.h"
#include "../../../../operators/weights/kernels/orchestration/deploy.h"
#include "../../../../operators/retrieval/kernels/orchestration/deploy.h"
#include "deploy.h"
#include "bindings.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    orchestration::Composition graph;
    orchestration::Tasks ready;
    const auto pool = native_bindings::pool(root);
    if (pool->tensor_count()) {
        const auto compression = native_bindings::compressor(root);
        const auto rows = pool->scalar<unsigned>(0);
        if (rows != 4 && rows != 8) throw std::invalid_argument("invalid writeback compression format");
        const auto format = rows == 8 ? compressor::Format{60, 40, 8} : compressor::Format{61, 320, 4};
        const auto &home = pool->tensor(0).ref();
        ready = compressor::deploy(graph, *compression, format, home.buffer.addr + home.start_offset);
    }
    auto key = native_bindings::key(root), probe = native_bindings::probe(root);
    ready = k::deploy(graph, *key, ready, true);
    ready = compressor_writeback::deploy(graph, *probe, ready);
    auto following = native_bindings::next_key(root);
    if (following->tensor_count()) {
        auto next = native_bindings::next_probe(root);
        ready = k::deploy(graph, *following, ready, true);
        ready = compressor_writeback::deploy(graph, *next, ready);
    }
    auto scan = native_bindings::scan(root);
    if (scan->tensor_count()) {
        auto weights = native_bindings::idx_weights(root);
        const auto projected_w = graph.call(*weights, weights::submit);
        const auto qb = native_bindings::idx_qblock(root);
        const auto projected_q = q::deploy(graph, *qb, {});
        const auto post = native_bindings::idx_postblock(root);
        const auto projected = q::deploy(graph, *post, orchestration::joined(projected_q, projected_w));
        retrieval::deploy(graph, *scan, orchestration::joined(ready, projected));
    }
}
