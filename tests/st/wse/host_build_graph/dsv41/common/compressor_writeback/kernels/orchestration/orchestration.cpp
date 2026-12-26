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
#include "../../../../operators/c1_compressor/kernels/orchestration/deploy.h"
#include "../../../../operators/c2_compressor/kernels/orchestration/deploy.h"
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
    if (pool->value.tensor_count()) {
        const auto compression = native_bindings::compressor(root);
        const auto rows = pool->value.scalar<unsigned>(0);
        if (rows != 4 && rows != 8) throw std::invalid_argument("invalid writeback compression format");
        const auto &home = pool->value.tensor(0).ref();
        const uint64_t home_addr = home.buffer.addr + home.start_offset;
        ready = graph.call(compression->value, [&](const ChipTaskArgs &args) {
            if (rows == 8) c1_compressor::deploy(args, home_addr);
            else c2_compressor::deploy(args, home_addr);
        });
    }
    auto key = native_bindings::key(root), probe = native_bindings::probe(root);
    ready = k::deploy(graph, key->value, ready, true);
    ready = compressor_writeback::deploy(graph, probe->value, ready);
    auto following = native_bindings::next_key(root);
    if (following->value.tensor_count()) {
        auto next = native_bindings::next_probe(root);
        ready = k::deploy(graph, following->value, ready, true);
        ready = compressor_writeback::deploy(graph, next->value, ready);
    }
    auto scan = native_bindings::scan(root);
    if (scan->value.tensor_count()) {
        auto weights = native_bindings::idx_weights(root);
        const auto projected_w = graph.call(weights->value, weights::submit);
        const auto qb = native_bindings::idx_qblock(root);
        const auto projected_q = graph.call(qb->value, q::deploy);
        const auto post = native_bindings::idx_postblock(root);
        const auto projected = graph.call(post->value, q::deploy, orchestration::joined(projected_q, projected_w));
        graph.call(scan->value, retrieval::deploy<false>, orchestration::joined(ready, projected));
    }
}
