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
#include "../../../../operators/mla_prolog/kernels/orchestration/deploy.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/deploy.h"
#include "output.h"
#include "mla_bindings.h"
#include "sparse_bindings.h"

namespace dsv41::l0_swa {
inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &dependencies = {},
    [[maybe_unused]] bool use_engram = true
) {
    auto ready = dependencies;
#if DSV41_ENGRAM
    if (use_engram) {
        auto input = l0_bindings::engram(args);
        ready = graph.call(input->value, engram::deploy, dependencies);
    }
#endif
    auto front_args = l0_bindings::front(args);
    auto hc = mla_prolog::bindings::hc(front_args->value);
    auto qa = mla_prolog::bindings::qa(front_args->value);
    auto qkv = mla_prolog::bindings::qkv(front_args->value);
    auto cache = mla_prolog::bindings::cache(front_args->value);
    auto hidden = mla_prolog::bindings::hidden(front_args->value);
    auto qr = mla_prolog::bindings::qr(front_args->value);
    auto query = mla_prolog::bindings::query(front_args->value);
    const auto front = mla_prolog::deploy(
        graph, {hc->value, qa->value, qkv->value, cache->value, hidden->value, qr->value, query->value}, ready
    );
    auto attention_args = l0_bindings::swa(args);
    auto storage = sparse_attn::bindings::storage(attention_args->value);
    const auto attention = sparse_attn::deploy(graph, storage->value, front);
    return deploy_output_ffn(graph, args, attention);
}
}  // namespace dsv41::l0_swa
