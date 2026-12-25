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
    if (qa->tensor_count()) ready = graph.call(*qa, qa_norm::deploy);
    auto exchange = [&](const orchestration::RootViewArguments &args) {
        ready = indexer_exchange::deploy(graph, args, ready);
    };
    exchange(*native_bindings::producer(root));
    exchange(*native_bindings::qr(root));
    auto qblock = native_bindings::qblock(root);
    ready = q::deploy(graph, *qblock, ready);
    exchange(*native_bindings::rope(root));
    auto postblock = native_bindings::postblock(root);
    ready = q::deploy(graph, *postblock, ready);
    exchange(*native_bindings::latent(root));
    exchange(*native_bindings::weight(root));
}
