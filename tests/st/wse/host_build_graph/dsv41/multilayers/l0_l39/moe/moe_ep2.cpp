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
#include "../kernels/orchestration/arguments.h"
#include "bindings.h"
#include "../../../layers/l0_swa/kernels/orchestration/output_chain.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::backbone::RootTensors};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.tensor_count() != backbone::RootTensors || root.scalar_count())
        throw std::invalid_argument("invalid EP2 MoE root");
    backbone::layer = 0;
    orchestration::Composition graph;
    const auto gate_args = backbone_bindings::gate(root);
    const auto ffn_args = backbone_bindings::ffn(root);
    const auto combine = backbone_bindings::combine(root);
    l0_swa::deploy_moe(graph, gate_args->value, ffn_args->value, &combine->value, {});
}
