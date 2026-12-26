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

#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
#include "../../../../common/indexer_exchange.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    orchestration::Composition graph;
    auto source = native_bindings::producer(root);
    auto ready = indexer_exchange::deploy(graph, source->value);
    auto deliver = native_bindings::deliver(root);
    ready = indexer_exchange::deploy(graph, deliver->value, ready);
    auto key = native_bindings::key(root);
    if (key->value.tensor_count()) ready = k::deploy(graph, key->value, ready, true);
    auto publish = native_bindings::publish(root);
    indexer_exchange::deploy(graph, publish->value, ready);
}
