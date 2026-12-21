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
#include "../../../../common/indexer_runtime.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"
#include "../../../../operators/q/kernels/orchestration/deploy.h"
#include "../../../../operators/qa_norm/kernels/orchestration/deploy.h"
#include "../../../../operators/weights/kernels/orchestration/deploy.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::indexer::RootWindows};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    indexer::validate(root);
    orchestration::Composition graph;
    auto qa = index_bindings::qa(root);
    orchestration::Tasks ready;
    if (qa->value.tensor_count()) ready = graph.call(qa->value, qa_norm::deploy);
    auto input = index_bindings::qr(root);
    auto projected = index_bindings::qb(root);
    auto rope = index_bindings::rope(root);
    auto post = index_bindings::post(root);
    auto latent = index_bindings::latent(root);
    auto weight = index_bindings::weight(root);
    q::deploy(
        graph, q::Route{input->value, projected->value, rope->value, post->value, latent->value, weight->value}, ready
    );
    auto w = index_bindings::weights(root);
    weights::deploy(graph, w->value);
    auto x = index_bindings::deliver(root);
    const auto delivered = indexer_exchange::deploy(graph, x->value);
    auto key = index_bindings::key(root);
    if (key->value.tensor_count()) k::deploy(graph, key->value, delivered);
}
