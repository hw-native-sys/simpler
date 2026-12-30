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
#pragma once
#include "layer_features.h"
#include "output_chain.h"
#include "bindings.h"

namespace dsv41::l0_swa {

inline orchestration::Tasks
deploy_output_ffn(orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &attended) {
    namespace b = l0_bindings;
    const auto wo_input_args = b::wo_input(root);
    const auto wo = b::wo(root);
    const auto hc = b::hc_ffn(root);
    const auto gate_args = b::gate(root);
    const auto ffn_args = b::ffn(root);
    const auto mixed = deploy_output_chain(graph, wo_input_args->value, wo->value, hc->value, attended);
#if DSV41_COMBINE
    const auto combine = b::combine(root);
    return deploy_moe(graph, gate_args->value, ffn_args->value, &combine->value, mixed);
#else
    return deploy_moe(graph, gate_args->value, ffn_args->value, nullptr, mixed);
#endif
}

}  // namespace dsv41::l0_swa
