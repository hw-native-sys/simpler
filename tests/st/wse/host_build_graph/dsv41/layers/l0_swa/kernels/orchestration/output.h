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

#include "output_chain.h"
#include "bindings.h"
#include "layer_features.h"

namespace dsv41::l0_swa {
inline orchestration::Tasks deploy_output_ffn(
    orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &attention = {}
) {
    auto input = l0_bindings::wo_input(args);
    auto wo = l0_bindings::wo(args);
    auto hc = l0_bindings::hc_ffn(args);
    auto gate = l0_bindings::gate(args);
    auto ffn = l0_bindings::ffn(args);
    const auto done =
        deploy_output_ffn(graph, {input->value, wo->value, hc->value, gate->value, ffn->value}, attention);
#if DSV41_COMBINE
    auto combine = l0_bindings::combine(args);
    return graph.call(combine->value, ffn::deploy_combine, done);
#else
    return done;
#endif
}
}  // namespace dsv41::l0_swa
