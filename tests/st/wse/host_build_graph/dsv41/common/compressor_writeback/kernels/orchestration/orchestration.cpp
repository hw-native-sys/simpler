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
#include "../../../indexer_qw.h"
#include "../../../../operators/c1_compressor/kernels/orchestration/deploy.h"
#include "../../../../operators/c2_compressor/kernels/orchestration/deploy.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"
#include "../../../../operators/retrieval/kernels/orchestration/deploy.h"
#include "deploy.h"
#include "bindings.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count()};
}

namespace {
dsv41::orchestration::Tasks update(
    dsv41::orchestration::Composition &graph, const ChipTaskArgs &key, const ChipTaskArgs &probe,
    dsv41::orchestration::Tasks incoming
) {
    if (key.tensor_count()) incoming = dsv41::k::deploy(graph, key, incoming);
    return dsv41::compressor_writeback::deploy(graph, probe, incoming);
}
}  // namespace

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    dsv41::orchestration::Tasks ready;
    auto compressor = cache_bindings::compressor(args);
    auto probe = cache_bindings::probe(args);
    if (compressor->value.tensor_count()) {
        if (probe->value.scalar<unsigned>(5) == 8) ready = dsv41::c1_compressor::deploy(graph, compressor->value);
        else ready = dsv41::c2_compressor::deploy(graph, compressor->value);
    }
    auto key = cache_bindings::key(args);
    ready = update(graph, key->value, probe->value, ready);
    auto next = cache_bindings::next_probe(args);
    if (next->value.scalar_count()) {
        auto following = cache_bindings::next_key(args);
        ready = update(graph, following->value, next->value, ready);
    }
    auto scan = cache_bindings::scan(args);
    if (scan->value.tensor_count()) {
        auto weights = cache_bindings::idx_weights(args);
        auto qb = cache_bindings::idx_qb(args);
        auto post = cache_bindings::idx_post(args);
        const auto projected = dsv41::index_qw::deploy(graph, weights->value, qb->value, post->value);
        dsv41::retrieval::deploy_layer(graph, scan->value, dsv41::orchestration::joined(ready, projected));
    }
}
