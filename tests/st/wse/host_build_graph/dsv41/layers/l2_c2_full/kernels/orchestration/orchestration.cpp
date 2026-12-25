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
namespace l0_bindings = l2_bindings;
namespace indexed_bindings = l2_bindings;
#include "cache_producers.h"
#include "indexed_layer.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    dsv41::orchestration::Composition graph;
    dsv41::indexed_layer::deploy(graph, root, dsv41::l2_c2_full::deploy_cache);
}
