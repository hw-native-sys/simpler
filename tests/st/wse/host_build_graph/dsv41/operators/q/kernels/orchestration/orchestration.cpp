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
#include "../../../qa_norm/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
#include "../../../../common/indexer_exchange.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    orchestration::Composition graph;
    auto qa = native_bindings::qa(root);
    orchestration::Tasks ready;
    if (qa->value.tensor_count()) ready = graph.call(qa->value, qa_norm::deploy);
    auto exchange = [&](const ChipTaskArgs &args) {
        ready = indexer_exchange::deploy(graph, args, ready);
    };
    exchange(native_bindings::producer(root)->value);
    exchange(native_bindings::qr(root)->value);
    auto qblock = native_bindings::qblock(root);
    ready = graph.call(qblock->value, q::deploy, ready);
    exchange(native_bindings::rope(root)->value);
    auto postblock = native_bindings::postblock(root);
    ready = graph.call(postblock->value, q::deploy, ready);
    exchange(native_bindings::latent(root)->value);
    exchange(native_bindings::weight(root)->value);
}
