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
namespace l0_bindings = paged_bindings;
namespace indexed_bindings = paged_bindings;
#include "../../../l2_c2_full/kernels/orchestration/indexed_layer.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    dsv41::orchestration::Composition graph;
    dsv41::indexed_layer::deploy(graph, root, [](auto &, const auto &, const auto &) {
        return dsv41::orchestration::Tasks{};
    });
}
