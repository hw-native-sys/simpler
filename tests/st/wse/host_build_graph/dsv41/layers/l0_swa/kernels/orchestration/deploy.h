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
#if DSV41_ENGRAM
#include "../../../../operators/engram/kernels/orchestration/deploy.h"
#endif
#include "../../../../operators/mla_prolog/kernels/orchestration/bound.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
#if !DSV41_L0_FRONT_ONLY
#include "output.h"
#endif

namespace dsv41::l0_swa {
inline orchestration::Tasks deploy_input_window(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &incoming = {},
    [[maybe_unused]] bool use_engram = true
) {
    namespace b = l0_bindings;
    auto ready = incoming;
#if DSV41_ENGRAM
    if (use_engram) {
        const auto stage = b::engram(root);
        ready = engram::deploy(graph, *stage, incoming);
    }
#endif
    const auto front = b::front(root);
    return mla_prolog::deploy_bound(graph, *front, ready);
}
}  // namespace dsv41::l0_swa
