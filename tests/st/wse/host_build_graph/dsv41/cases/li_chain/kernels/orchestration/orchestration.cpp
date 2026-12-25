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
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
#include "../../../../common/indexer_exchange.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"
#include "../../../../operators/q/kernels/orchestration/deploy.h"
#include "../../../../operators/qa_norm/kernels/orchestration/deploy.h"
#include "../../../../operators/weights/kernels/orchestration/deploy.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    orchestration::Composition graph;
    auto qa = native_bindings::qa(root), qr = native_bindings::qr(root), rope = native_bindings::rope(root);
    orchestration::Tasks ready;
    if (qa->tensor_count()) ready = graph.call(*qa, qa_norm::deploy);
    ready = indexer_exchange::deploy(graph, *qr, ready);
    auto qb = native_bindings::qblock(root);
    ready = q::deploy(graph, *qb, ready);
    ready = indexer_exchange::deploy(graph, *rope, ready);
    auto post = native_bindings::postblock(root);
    q::deploy(graph, *post, ready);
    auto w = native_bindings::weights(root);
    graph.call(*w, weights::submit);
    auto delivery = native_bindings::deliver(root), key = native_bindings::key(root);
    const auto delivered = indexer_exchange::deploy(graph, *delivery);
    if (key->tensor_count()) k::deploy(graph, *key, delivered, true);
}
